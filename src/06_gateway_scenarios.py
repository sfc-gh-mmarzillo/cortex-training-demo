
"""Cortex AI Gateway scenario suite: varied traffic so the Observability tab has something to show.
Each scenario sends its own User-Agent ("ct-scenarios/<name>"), which the gateway records on every
span as http.request.header.user-agent, so traces can be filtered per scenario.

Categories:
  task       single-shot prompts across many models (summarize, JSON, code, classify, long context)
  stream     streaming responses
  multi_turn 3-4 turn conversations
  function   LLM function calling against local Python tools (single, chained, parallel)
  mcp        direct MCP tools/list + tools/call on Context7 and Microsoft Work IQ
  agent      LLM chooses MCP tools from one or both servers (multi-round loop)
  edge       expected failures: unknown model, token cap, bad MCP args, forced tool use

Results land in CT_GW_SCENARIO_RESULTS; trace queries are in setup/03_gateway_scenarios.sql.
Auth: PAT file from config.toml.
"""
import asyncio
import json
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "openai", "anthropic", "mcp"], check=True)

import anthropic  # noqa: E402
from mcp import ClientSession  # noqa: E402
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client  # noqa: E402
from openai import OpenAI  # noqa: E402

sys.path.insert(0, str(Path.cwd() / "src"))
from common import DB_SCHEMA, GATEWAY, insert_rows, load_pat, session  # noqa: E402

MCP_SERVERS = {  # AI Gateway > MCP & Tools > MCP Connections
    "context7": f"{GATEWAY}/v1/mcp/gateway/v2/profile/default/context7/mcp",
    "workiq": f"{GATEWAY}/v1/mcp/gateway/v2/profile/default/microsoft-work-iq/mcp",
}
CLAUDE = {"claude-sonnet-4-6", "claude-haiku-4-5", "claude-sonnet-4-5"}
MAX_TOOL_ROUNDS = 5
REQUEST_ID_HEADERS = ("x-snowflake-request-id", "x-request-id", "request-id")

s = session()
token = load_pat()
run_id = str(uuid.uuid4())

s.sql("""CREATE TABLE IF NOT EXISTS CT_GW_SCENARIO_RESULTS (
    run_id STRING, scenario STRING, category STRING, model STRING, api STRING, user_agent STRING,
    n_llm_calls INT, n_tool_calls INT, tools_called ARRAY, finish_reasons ARRAY,
    input_tokens INT, output_tokens INT, cache_read_tokens INT, latency_s FLOAT,
    request_ids ARRAY, expected_error BOOLEAN, error STRING, output STRING,
    created_at TIMESTAMP_LTZ DEFAULT CURRENT_TIMESTAMP())""").collect()

docs = [r["PROMPT"] for r in s.sql(
    "SELECT prompt FROM SFT_TRAINING_DATA WHERE split = 'holdout' ORDER BY doc_id LIMIT 8").collect()]


def request_id(headers):
    return next((headers.get(h) for h in REQUEST_ID_HEADERS if headers and headers.get(h)), None)


class Trace:
    """Per-scenario clients (tagged User-Agent) plus counters for the result row."""

    def __init__(self, name):
        self.ua = f"ct-scenarios/{name}"
        hdr = {"User-Agent": self.ua}
        self.oai = OpenAI(api_key=token, base_url=f"{GATEWAY}/v1", timeout=180, max_retries=0,
                          default_headers=hdr)
        self.claude = anthropic.Anthropic(api_key="not-used", base_url=GATEWAY, timeout=180, max_retries=0,
                                          default_headers={**hdr, "Authorization": f"Bearer {token}"})
        self.llm_calls, self.tools, self.finish, self.rids = 0, [], [], []
        self.tin = self.tout = self.cache = 0

    # --- one LLM round, normalized across both APIs ---------------------------
    def chat(self, model, messages, tools=None, system=None, **kw):
        """Returns (text, tool_calls[(id, name, args)], assistant_message_for_history)."""
        self.llm_calls += 1
        if model in CLAUDE:
            args = {"model": model, "max_tokens": kw.pop("max_tokens", 1500), "messages": messages, **kw}
            if system:
                args["system"] = system
            if tools:
                args["tools"] = [{"name": t["name"], "description": t["description"],
                                  "input_schema": t["schema"]} for t in tools]
            raw = self.claude.messages.with_raw_response.create(**args)
            r = raw.parse()
            self.rids.append(request_id(raw.headers) or r.id)
            self.tin += r.usage.input_tokens
            self.tout += r.usage.output_tokens
            self.cache += getattr(r.usage, "cache_read_input_tokens", 0) or 0
            self.finish.append(r.stop_reason)
            text = "".join(b.text for b in r.content if b.type == "text")
            calls = [(b.id, b.name, b.input or {}) for b in r.content if b.type == "tool_use"]
            return text, calls, {"role": "assistant", "content": [b.model_dump() for b in r.content]}
        msgs = ([{"role": "system", "content": system}] if system else []) + messages
        args = {"model": model, "messages": msgs, "max_completion_tokens": kw.pop("max_tokens", 4000), **kw}
        if tools:
            args["tools"] = [{"type": "function", "function": {
                "name": t["name"], "description": t["description"], "parameters": t["schema"]}} for t in tools]
        raw = self.oai.chat.completions.with_raw_response.create(**args)
        r = raw.parse()
        self.rids.append(request_id(raw.headers))
        self.tin += r.usage.prompt_tokens or 0
        self.tout += r.usage.completion_tokens or 0
        self.finish.append(r.choices[0].finish_reason)
        m = r.choices[0].message
        calls = [(tc.id, tc.function.name, json.loads(tc.function.arguments or "{}")) for tc in m.tool_calls or []]
        return m.content or "", calls, m.model_dump(exclude_none=True)

    @staticmethod
    def tool_results(model, results):
        """results: [(call_id, text)] -> history messages in the right API shape."""
        if model in CLAUDE:
            return [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": i, "content": t}
                                                 for i, t in results]}]
        return [{"role": "tool", "tool_call_id": i, "content": t} for i, t in results]

    async def agent(self, model, prompt, tools, execute, system=None, **kw):
        """Loop until the model stops calling tools. execute(name, args) -> str (may be async)."""
        msgs, text = [{"role": "user", "content": prompt}], ""
        for _ in range(MAX_TOOL_ROUNDS):
            text, calls, assistant = self.chat(model, msgs, tools=tools, system=system, **kw)
            if not calls:
                break
            msgs.append(assistant)
            results = []
            for cid, name, args in calls:
                self.tools.append(name)
                out = execute(name, args)
                results.append((cid, await out if asyncio.iscoroutine(out) else out))
            msgs += self.tool_results(model, results)
        return text


# --- Local function-calling tools ---------------------------------------------
ORDERS = {"A-1001": ("shipped", "2026-11-30"), "A-1002": ("processing", "2026-12-04"),
          "A-1003": ("delayed", "2026-12-10")}
FX = {"USD": 1.0, "EUR": 0.92, "GBP": 0.79, "JPY": 151.3}
LOCAL_TOOLS = [
    {"name": "get_order_status", "description": "Look up shipping status and ETA for an order id.",
     "schema": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}},
    {"name": "convert_currency", "description": "Convert an amount between USD, EUR, GBP, JPY.",
     "schema": {"type": "object", "properties": {"amount": {"type": "number"}, "src": {"type": "string"},
                                                 "dst": {"type": "string"}}, "required": ["amount", "src", "dst"]}},
    {"name": "calculator", "description": "Evaluate +, -, *, / on two numbers.",
     "schema": {"type": "object", "properties": {"a": {"type": "number"}, "op": {"type": "string",
                "enum": ["+", "-", "*", "/"]}, "b": {"type": "number"}}, "required": ["a", "op", "b"]}},
]


def run_local_tool(name, a):
    if name == "get_order_status":
        st, eta = ORDERS.get(a.get("order_id", ""), ("not_found", None))
        return json.dumps({"order_id": a.get("order_id"), "status": st, "eta": eta})
    if name == "convert_currency":
        v = a["amount"] / FX[a["src"].upper()] * FX[a["dst"].upper()]
        return json.dumps({"amount": round(v, 2), "currency": a["dst"].upper()})
    if name == "calculator":
        x, y = float(a["a"]), float(a["b"])
        return str({"+": x + y, "-": x - y, "*": x * y, "/": x / y if y else "div by zero"}[a["op"]])
    return f"unknown tool {name}"


# --- MCP helpers --------------------------------------------------------------
def schema_of(tool):
    return getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None) or {"type": "object"}


async def open_mcp(stack, server):
    http = create_mcp_http_client(headers={"Authorization": f"Bearer {token}",
                                           "User-Agent": "ct-scenarios/mcp"})
    streams = await stack.enter_async_context(streamable_http_client(MCP_SERVERS[server], http_client=http))
    mcp = await stack.enter_async_context(ClientSession(streams[0], streams[1]))
    await mcp.initialize()
    return mcp, (await mcp.list_tools()).tools


async def mcp_toolset(stack, servers):
    """LLM tool defs prefixed by server ('context7__query-docs') + an executor."""
    defs, route = [], {}
    for srv in servers:
        mcp, tools = await open_mcp(stack, srv)
        for t in tools:
            name = f"{srv}__{t.name}"[:64]
            defs.append({"name": name, "description": (t.description or "")[:1000], "schema": schema_of(t)})
            route[name] = (mcp, t.name)

    async def execute(name, args):
        mcp, real = route[name]
        res = await mcp.call_tool(real, args)
        return "\n".join(getattr(c, "text", "") for c in res.content)[:6000] or "(empty)"
    return defs, execute


def text_of(res):
    return "\n".join(getattr(c, "text", "") for c in res.content)


def fill_args(tool, value):
    """Fill required string args of an MCP tool with a value (for direct calls without an LLM)."""
    sch = schema_of(tool)
    return {k: value for k in sch.get("required", []) if sch.get("properties", {}).get(k, {}).get("type") == "string"}


# --- Scenarios ----------------------------------------------------------------
# Each is async fn(t: Trace) -> output text. (name, category, model, fn, expected_error)
SCENARIOS = []


def scenario(name, category, model, expected_error=False):
    def wrap(fn):
        SCENARIOS.append((name, category, model, fn, expected_error))
        return fn
    return wrap


@scenario("summarize_llama", "task", "llama3.1-8b")
async def _(t):
    return t.chat("llama3.1-8b", [{"role": "user", "content": "Summarize in 2 bullet points:\n" + docs[0]}])[0]


@scenario("json_extract_mistral", "task", "mistral-large2")
async def _(t):
    return t.chat("mistral-large2", [{"role": "user", "content": docs[1]}],
                  system="Reply with strict JSON only.", temperature=0)[0]


@scenario("codegen_gpt5_mini", "task", "openai-gpt-5-mini")
async def _(t):
    return t.chat("openai-gpt-5-mini", [{"role": "user", "content":
                  "Write a Snowflake SQL query that returns the top 5 customers by 30-day revenue "
                  "from ORDERS(customer_id, amount, order_ts), using QUALIFY."}])[0]


@scenario("classify_batch_haiku", "task", "claude-haiku-4-5")
async def _(t):
    out = []
    for d in docs[2:6]:
        out.append(t.chat("claude-haiku-4-5", [{"role": "user", "content":
                   "Classify severity as low|medium|high|critical. One word.\n\n" + d[:3000]}], max_tokens=10)[0])
    return " | ".join(out)


@scenario("long_context_cached_sonnet", "task", "claude-sonnet-4-6")
async def _(t):
    corpus = "\n\n---\n\n".join(docs)
    system = [{"type": "text", "text": "You are an incident analyst. Corpus:\n" + corpus,
               "cache_control": {"type": "ephemeral"}}]
    a = t.chat("claude-sonnet-4-6", [{"role": "user", "content": "Which document is most severe and why?"}],
               system=system, max_tokens=400)[0]
    b = t.chat("claude-sonnet-4-6", [{"role": "user", "content": "List every organization mentioned."}],
               system=system, max_tokens=400)[0]  # second call should read from the prompt cache
    return a + "\n\n" + b


@scenario("stream_gpt5_nano", "stream", "openai-gpt-5-nano")
async def _(t):
    t.llm_calls += 1
    raw = t.oai.chat.completions.with_raw_response.create(
        model="openai-gpt-5-nano", stream=True, stream_options={"include_usage": True},
        messages=[{"role": "user", "content": "Explain vector embeddings to a 10 year old in 5 sentences."}])
    t.rids.append(request_id(raw.headers))
    parts = []
    for ch in raw.parse():
        if ch.choices and ch.choices[0].delta.content:
            parts.append(ch.choices[0].delta.content)
        if ch.choices and ch.choices[0].finish_reason:
            t.finish.append(ch.choices[0].finish_reason)
        if getattr(ch, "usage", None):
            t.tin += ch.usage.prompt_tokens or 0
            t.tout += ch.usage.completion_tokens or 0
    return "".join(parts)


@scenario("stream_claude_sonnet", "stream", "claude-sonnet-4-6")
async def _(t):
    t.llm_calls += 1
    with t.claude.messages.stream(model="claude-sonnet-4-6", max_tokens=500, messages=[
            {"role": "user", "content": "Write a haiku sequence (3 haikus) about data pipelines."}]) as st:
        text = "".join(st.text_stream)
        f = st.get_final_message()
    t.rids.append(f.id)
    t.tin += f.usage.input_tokens
    t.tout += f.usage.output_tokens
    t.finish.append(f.stop_reason)
    return text


async def multi_turn(t, model, turns):
    msgs, last = [], ""
    for u in turns:
        msgs.append({"role": "user", "content": u})
        last, _, _ = t.chat(model, msgs, max_tokens=600)
        msgs.append({"role": "assistant", "content": last or "(no content)"})
    return last


@scenario("multi_turn_gpt5", "multi_turn", "openai-gpt-5")
async def _(t):
    return await multi_turn(t, "openai-gpt-5", [
        "I'm designing a churn model for a SaaS company. What features should I start with?",
        "Which of those can be computed in SQL from an events table?",
        "Write the SQL for the top 3.",
        "Now how would I monitor drift on them?"])


@scenario("multi_turn_sonnet", "multi_turn", "claude-sonnet-4-6")
async def _(t):
    return await multi_turn(t, "claude-sonnet-4-6", [
        "Draft a 3-sentence customer apology for a delayed shipment.",
        "Make it more formal.",
        "Now translate it to Spanish."])


@scenario("fn_single_gpt5_mini", "function", "openai-gpt-5-mini")
async def _(t):
    return await t.agent("openai-gpt-5-mini", "What's the status of order A-1002?", LOCAL_TOOLS, run_local_tool)


@scenario("fn_chained_haiku", "function", "claude-haiku-4-5")
async def _(t):
    return await t.agent("claude-haiku-4-5", "Order A-1003 cost 249.99 USD. Is it delayed, and what is the "
                         "price in EUR and JPY? Then compute the EUR price times 3.", LOCAL_TOOLS, run_local_tool)


@scenario("fn_parallel_gpt5", "function", "openai-gpt-5")
async def _(t):
    return await t.agent("openai-gpt-5", "Check all three orders A-1001, A-1002 and A-1003 at once and tell "
                         "me which will arrive last.", LOCAL_TOOLS, run_local_tool)


@scenario("mcp_direct_context7", "mcp", None)
async def _(t):
    out = []
    async with AsyncExitStack() as stack:
        mcp, _tools = await open_mcp(stack, "context7")
        for lib, q in [("snowflake snowpark python", "create a session"), ("pandas", "merge dataframes"),
                       ("langchain", "tool calling agent"), ("dbt", "incremental models")]:
            r = await mcp.call_tool("resolve-library-id", {"libraryName": lib, "query": q})
            t.tools.append("resolve-library-id")
            lib_id = next((w for w in text_of(r).split() if w.startswith("/") and w.count("/") >= 2), None)
            if lib_id:
                d = await mcp.call_tool("query-docs", {"libraryId": lib_id.strip("`,'\""), "query": q})
                t.tools.append("query-docs")
                out.append(f"{lib}: {lib_id} -> {len(text_of(d))} chars")
    return "\n".join(out)


@scenario("mcp_direct_workiq", "mcp", None)
async def _(t):
    out = []
    async with AsyncExitStack() as stack:
        mcp, tools = await open_mcp(stack, "workiq")
        out.append("tools: " + ", ".join(x.name for x in tools))
        for tool in tools[:4]:
            r = await mcp.call_tool(tool.name, fill_args(tool, "AI Gateway"))
            t.tools.append(tool.name)
            out.append(f"{tool.name}: {'error' if getattr(r, 'isError', False) else 'ok'} {text_of(r)[:200]}")
    return "\n".join(out)


@scenario("agent_context7_gpt5_mini", "agent", "openai-gpt-5-mini")
async def _(t):
    async with AsyncExitStack() as stack:
        defs, ex = await mcp_toolset(stack, ["context7"])
        return await t.agent("openai-gpt-5-mini", "Using the library docs, show how to stream responses with "
                             "the OpenAI Python SDK.", defs, ex)


@scenario("agent_context7_sonnet", "agent", "claude-sonnet-4-6")
async def _(t):
    async with AsyncExitStack() as stack:
        defs, ex = await mcp_toolset(stack, ["context7"])
        return await t.agent("claude-sonnet-4-6", "Compare how FastAPI and Flask define a route, citing the "
                             "library docs for both.", defs, ex, max_tokens=2000)


@scenario("agent_multi_server_sonnet", "agent", "claude-sonnet-4-6")
async def _(t):
    async with AsyncExitStack() as stack:
        defs, ex = await mcp_toolset(stack, ["context7", "workiq"])
        return await t.agent("claude-sonnet-4-6", "Find any of my recent work documents about Snowflake, then "
                             "use library docs to explain the Snowpark Session API they would need.",
                             defs, ex, max_tokens=2000)


@scenario("edge_unknown_model", "edge", "not-a-real-model", expected_error=True)
async def _(t):
    return t.chat("not-a-real-model", [{"role": "user", "content": "hi"}])[0]


@scenario("edge_token_cap_llama", "edge", "llama3.1-8b")
async def _(t):  # finish_reason = length
    return t.chat("llama3.1-8b", [{"role": "user", "content": "Write a 2000 word essay on databases."}],
                  max_tokens=20)[0]


@scenario("edge_bad_mcp_args", "edge", None, expected_error=True)
async def _(t):
    async with AsyncExitStack() as stack:
        mcp, _tools = await open_mcp(stack, "context7")
        t.tools.append("query-docs")
        r = await mcp.call_tool("query-docs", {"libraryId": "/does/not-exist", "query": "x"})
        return text_of(r)[:500]


@scenario("edge_forced_tool_nano", "edge", "openai-gpt-5-nano")
async def _(t):  # tool_choice=required on a question that doesn't need a tool
    return await t.agent("openai-gpt-5-nano", "What is 2+2?", LOCAL_TOOLS, run_local_tool,
                         tool_choice="required")


# --- Runner -------------------------------------------------------------------
def run_one(spec):
    name, category, model, fn, expected = spec
    t, t0, out, err = Trace(name), time.perf_counter(), "", None
    try:
        out = asyncio.run(fn(t))
    except Exception as e:  # noqa: BLE001 - record and keep going
        err = f"{type(e).__name__}: {e}"[:1000]
    api = None if model is None else ("messages" if model in CLAUDE else "chat_completions")
    row = {"run_id": run_id, "scenario": name, "category": category, "model": model, "api": api,
           "user_agent": t.ua, "n_llm_calls": t.llm_calls, "n_tool_calls": len(t.tools),
           "tools_called": t.tools, "finish_reasons": [f for f in t.finish if f],
           "input_tokens": t.tin, "output_tokens": t.tout, "cache_read_tokens": t.cache,
           "latency_s": time.perf_counter() - t0, "request_ids": [r for r in t.rids if r],
           "expected_error": expected, "error": err, "output": (out or "")[:4000]}
    flag = "ok " if not err else ("exp" if expected else "ERR")
    print(f"  [{flag}] {name:28s} llm={t.llm_calls} tools={len(t.tools):2d} "
          f"tok={t.tin}/{t.tout} {row['latency_s']:.1f}s {(err or '')[:90]}")
    return row


print(f"run {run_id}: {len(SCENARIOS)} scenarios")
# asyncio.run per scenario in worker threads (the kernel already has a running loop).
with ThreadPoolExecutor(max_workers=4) as pool:
    rows = list(pool.map(run_one, SCENARIOS))
insert_rows(s, "CT_GW_SCENARIO_RESULTS", rows,
            json_cols={"tools_called", "finish_reasons", "request_ids"})
bad = [r["scenario"] for r in rows if r["error"] and not r["expected_error"]]
print(f"done: {len(rows) - len(bad)}/{len(rows)} as expected; unexpected errors: {bad or 'none'}")
print("traces can lag a few minutes; see setup/03_gateway_scenarios.sql")
