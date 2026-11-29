"""Cortex AI Gateway benchmark: compare models on document extraction and an MCP tool task.

Every model call goes through the account's Cortex AI Gateway (SNOWFLAKE), and the tool task
calls the Context7 MCP server enabled in AI Gateway > MCP & Tools. Results land in
CORTEX_TRAINING_DEMO.PUBLIC.CT_GW_* tables; see CT_GW_MODEL_METRICS / CT_GW_TREND.

Config (table CT_GW_CONFIG):
  mcp_url       Context7 connection URL from AI Gateway > MCP & Tools > MCP Connections
  n_extraction  optional override of docs per model (default 50)
Auth: PAT in .ct_pat (CT_GATEWAY_PAT, 90 days). Scheduled every other day.
"""
import asyncio
import json
import re
import subprocess
import sys
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "openai", "anthropic", "mcp"], check=True)

import anthropic  # noqa: E402
from mcp import ClientSession  # noqa: E402
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client  # noqa: E402
from openai import OpenAI  # noqa: E402
from snowflake.snowpark.context import get_active_session  # noqa: E402

DB_SCHEMA = "CORTEX_TRAINING_DEMO.PUBLIC"
# Same account as DESCRIBE AI GATEWAY's base_url; hyphenated host matches the service's egress rule.
GATEWAY = "https://sfsenorthamerica-hol-mattmarzillo.snowflakecomputing.com/api/v2/aigateways/snowflake"
MODELS = {  # model -> gateway API
    "openai-gpt-5-nano": "chat_completions",
    "openai-gpt-5": "chat_completions",
    "claude-sonnet-4-6": "messages",
}
N_EXTRACTION = 50
MAX_TOOL_ROUNDS = 5
REQUEST_ID_HEADERS = ("x-snowflake-request-id", "x-request-id", "request-id")

session = get_active_session()
token = Path(".ct_pat").read_text().strip()
oai = OpenAI(api_key=token, base_url=f"{GATEWAY}/v1", timeout=180)
# The gateway expects a Bearer token, not the Anthropic SDK's default x-api-key header.
claude = anthropic.Anthropic(api_key="not-used", base_url=GATEWAY, timeout=180,
                             default_headers={"Authorization": f"Bearer {token}"})


def request_id(headers) -> str | None:
    for h in REQUEST_ID_HEADERS:
        if headers and headers.get(h):
            return headers.get(h)
    return None


def parse_json(text: str):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip())
    try:
        return json.loads(text)
    except ValueError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except ValueError:
                pass
    return None


def tool_schema(tool) -> dict:
    """mcp 2.x renamed inputSchema to input_schema; accept either."""
    return getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None) or {}


def tool_error(result) -> bool:
    return bool(getattr(result, "is_error", getattr(result, "isError", False)))


def run_async(coro):
    """asyncio.run fails inside a kernel that already has a running loop; use a fresh thread."""
    with ThreadPoolExecutor(max_workers=1) as ex:
        return ex.submit(asyncio.run, coro).result()


# --- A) Extraction ------------------------------------------------------------
def stream_completion(model: str, prompt: str) -> dict:
    """Stream one completion; returns text, TTFT, total latency, usage and request id."""
    start = time.perf_counter()
    ttft, text, usage, rid = None, [], (None, None), None
    if MODELS[model] == "chat_completions":
        raw = oai.chat.completions.with_raw_response.create(
            model=model, messages=[{"role": "user", "content": prompt}],
            max_completion_tokens=4000, stream=True, stream_options={"include_usage": True})
        rid = request_id(raw.headers)
        for chunk in raw.parse():
            if chunk.choices and chunk.choices[0].delta.content:
                ttft = ttft or time.perf_counter() - start
                text.append(chunk.choices[0].delta.content)
            if getattr(chunk, "usage", None):
                usage = (chunk.usage.prompt_tokens, chunk.usage.completion_tokens)
    else:
        with claude.messages.stream(model=model, max_tokens=2000,
                                    messages=[{"role": "user", "content": prompt}]) as s:
            rid = request_id(getattr(getattr(s, "response", None), "headers", None))
            for delta in s.text_stream:
                ttft = ttft or time.perf_counter() - start
                text.append(delta)
            final = s.get_final_message()
            usage = (final.usage.input_tokens, final.usage.output_tokens)
            rid = rid or getattr(final, "id", None)
    return {"text": "".join(text), "ttft": ttft, "total": time.perf_counter() - start,
            "usage": usage, "request_id": rid}


def run_extraction(run_id: str, model: str, docs) -> list[dict]:
    rows = []
    for d in docs:
        row = {"run_id": run_id, "model": model, "api": MODELS[model], "doc_id": d["DOC_ID"],
               "true_severity": d["SEVERITY"], "true_doc_type": d["DOC_TYPE"]}
        try:
            out = stream_completion(model, d["PROMPT"])
            pred = parse_json(out["text"])
            pred_sev = str((pred or {}).get("severity", "")).lower()
            pred_type = str((pred or {}).get("doc_type", "")).lower().replace("_", " ")
            row.update(pred=pred if pred is not None else {"raw": out["text"][:2000]},
                       valid_json=pred is not None,
                       severity_match=pred_sev == d["SEVERITY"],
                       doc_type_match=pred_type == d["DOC_TYPE"],
                       ttft_s=out["ttft"], total_s=out["total"],
                       input_tokens=out["usage"][0], output_tokens=out["usage"][1],
                       request_ids=[out["request_id"]] if out["request_id"] else [], error=None)
        except Exception as e:  # noqa: BLE001 - record and keep going
            row.update(pred=None, valid_json=False, severity_match=False, doc_type_match=False,
                       ttft_s=None, total_s=None, input_tokens=None, output_tokens=None,
                       request_ids=[], error=str(e)[:1000])
        rows.append(row)
    return rows


# --- B) MCP tool task via AI Gateway Tools ------------------------------------
async def run_tool_task(run_id: str, model: str, questions, mcp_url: str) -> list[dict]:
    rows = []
    http = create_mcp_http_client(headers={"Authorization": f"Bearer {token}"})
    async with streamable_http_client(mcp_url, http_client=http) as streams:
        read, write = streams[0], streams[1]
        async with ClientSession(read, write) as mcp:
            await mcp.initialize()
            tools = (await mcp.list_tools()).tools
            oai_tools = [{"type": "function", "function": {
                "name": t.name, "description": t.description or "", "parameters": tool_schema(t)}}
                for t in tools]
            claude_tools = [{"name": t.name, "description": t.description or "",
                             "input_schema": tool_schema(t)} for t in tools]

            for q in questions:
                row = {"run_id": run_id, "model": model, "api": MODELS[model],
                       "question_id": q["QUESTION_ID"], "question": q["QUESTION"],
                       "expected_library_id": q["EXPECTED_LIBRARY_ID"],
                       "expected_keyword": q["EXPECTED_KEYWORD"]}
                calls, rids, model_s, tool_s, tok_in, tok_out = [], [], 0.0, 0.0, 0, 0
                valid_args, final, err = True, "", None
                start = time.perf_counter()
                try:
                    if MODELS[model] == "chat_completions":
                        msgs = [{"role": "user", "content": q["QUESTION"]}]
                        for _ in range(MAX_TOOL_ROUNDS):
                            t0 = time.perf_counter()
                            raw = oai.chat.completions.with_raw_response.create(
                                model=model, messages=msgs, tools=oai_tools, max_completion_tokens=4000)
                            model_s += time.perf_counter() - t0
                            rids.append(request_id(raw.headers))
                            resp = raw.parse()
                            tok_in += resp.usage.prompt_tokens or 0
                            tok_out += resp.usage.completion_tokens or 0
                            msg = resp.choices[0].message
                            if not msg.tool_calls:
                                final = msg.content or ""
                                break
                            msgs.append(msg.model_dump(exclude_none=True))
                            for tc in msg.tool_calls:
                                try:
                                    args = json.loads(tc.function.arguments or "{}")
                                except ValueError:
                                    args, valid_args = {}, False
                                t0 = time.perf_counter()
                                res = await mcp.call_tool(tc.function.name, args)
                                tool_s += time.perf_counter() - t0
                                text = "\n".join(getattr(c, "text", "") for c in res.content)[:8000]
                                valid_args &= not tool_error(res)
                                calls.append({"name": tc.function.name, "args": args})
                                msgs.append({"role": "tool", "tool_call_id": tc.id, "content": text})
                    else:
                        msgs = [{"role": "user", "content": q["QUESTION"]}]
                        for _ in range(MAX_TOOL_ROUNDS):
                            t0 = time.perf_counter()
                            raw = claude.messages.with_raw_response.create(
                                model=model, max_tokens=2000, messages=msgs, tools=claude_tools)
                            model_s += time.perf_counter() - t0
                            resp = raw.parse()
                            rids.append(request_id(raw.headers) or resp.id)
                            tok_in += resp.usage.input_tokens
                            tok_out += resp.usage.output_tokens
                            uses = [b for b in resp.content if b.type == "tool_use"]
                            if not uses:
                                final = "".join(b.text for b in resp.content if b.type == "text")
                                break
                            msgs.append({"role": "assistant", "content": [b.model_dump() for b in resp.content]})
                            results = []
                            for u in uses:
                                t0 = time.perf_counter()
                                res = await mcp.call_tool(u.name, u.input or {})
                                tool_s += time.perf_counter() - t0
                                text = "\n".join(getattr(c, "text", "") for c in res.content)[:8000]
                                valid_args &= not tool_error(res)
                                calls.append({"name": u.name, "args": u.input})
                                results.append({"type": "tool_result", "tool_use_id": u.id, "content": text})
                            msgs.append({"role": "user", "content": results})
                except Exception as e:  # noqa: BLE001 - record and keep going
                    err = str(e)[:1000]
                expected = q["EXPECTED_LIBRARY_ID"].lower()
                id_match = any(expected in json.dumps(c["args"]).lower() for c in calls
                               if "resolve" not in c["name"].lower())
                row.update(n_tool_calls=len(calls), tools_called=[c["name"] for c in calls],
                           valid_args=valid_args and bool(calls), library_id_match=id_match,
                           answer_has_keyword=q["EXPECTED_KEYWORD"].lower() in final.lower(),
                           final_answer=final[:4000], model_s=model_s, tool_s=tool_s,
                           total_s=time.perf_counter() - start, input_tokens=tok_in,
                           output_tokens=tok_out, request_ids=[r for r in rids if r], error=err)
                rows.append(row)
    return rows


# --- Persistence --------------------------------------------------------------
JSON_COLS = {"pred", "request_ids", "tools_called"}


def insert_rows(table: str, rows: list[dict]):
    if not rows:
        return
    cols = list(rows[0].keys())
    select = ", ".join(f"PARSE_JSON(${i + 1})" if c in JSON_COLS else f"${i + 1}" for i, c in enumerate(cols))
    values = ", ".join("(" + ", ".join("?" for _ in cols) + ")" for _ in rows)
    params = [json.dumps(r[c]) if c in JSON_COLS else r[c] for r in rows for c in cols]
    session.sql(f"INSERT INTO {DB_SCHEMA}.{table} ({', '.join(cols)}) SELECT {select} FROM VALUES {values}",
                params=params).collect()


# --- Main ---------------------------------------------------------------------
run_id = str(uuid.uuid4())
cfg = {r["KEY"]: r["VALUE"] for r in session.sql(f"SELECT key, value FROM {DB_SCHEMA}.CT_GW_CONFIG").collect()}
mcp_url = cfg.get("mcp_url")
n_extraction = int(cfg.get("n_extraction") or N_EXTRACTION)
session.sql(f"""INSERT INTO {DB_SCHEMA}.CT_GW_RUNS (run_id, started_at, models, n_extraction, n_tool, mcp_url, status)
                SELECT ?, CURRENT_TIMESTAMP(), PARSE_JSON(?), ?, ?, ?, 'RUNNING'""",
            params=[run_id, json.dumps(list(MODELS)), n_extraction, 0, mcp_url]).collect()
print("run:", run_id, "docs/model:", n_extraction)

status, error = "SUCCEEDED", None
try:
    docs = session.sql(f"""
        SELECT doc_id, severity, doc_type, prompt FROM {DB_SCHEMA}.SFT_TRAINING_DATA
        WHERE split = 'holdout' AND completion IS NOT NULL ORDER BY doc_id LIMIT {n_extraction}""").collect()
    with ThreadPoolExecutor(max_workers=len(MODELS)) as pool:
        for rows in pool.map(lambda m: run_extraction(run_id, m, docs), MODELS):
            insert_rows("CT_GW_RESULTS", rows)
            ok = [r for r in rows if not r["error"]]
            print(f"extraction {rows[0]['model']}: {len(ok)}/{len(rows)} ok, "
                  f"severity_acc={sum(r['severity_match'] for r in rows) / len(rows):.2f}")

    if mcp_url:
        questions = session.sql(f"SELECT * FROM {DB_SCHEMA}.CT_GW_TOOL_QUESTIONS ORDER BY question_id").collect()
        session.sql(f"UPDATE {DB_SCHEMA}.CT_GW_RUNS SET n_tool = ? WHERE run_id = ?",
                    params=[len(questions), run_id]).collect()
        for model in MODELS:
            rows = run_async(run_tool_task(run_id, model, questions, mcp_url))
            insert_rows("CT_GW_TOOL_RESULTS", rows)
            print(f"tool {model}: called_tool={sum(r['n_tool_calls'] > 0 for r in rows)}/{len(rows)}, "
                  f"answer_acc={sum(r['answer_has_keyword'] for r in rows) / len(rows):.2f}")
    else:
        print("tool task skipped: set CT_GW_CONFIG key 'mcp_url' to the Context7 connection URL")
except Exception as e:  # noqa: BLE001
    status, error = "FAILED", traceback.format_exc()[-2000:]
    raise
finally:
    session.sql(f"UPDATE {DB_SCHEMA}.CT_GW_RUNS SET finished_at = CURRENT_TIMESTAMP(), status = ?, error = ? "
                "WHERE run_id = ?", params=[status, error, run_id]).collect()
    print("status:", status)
