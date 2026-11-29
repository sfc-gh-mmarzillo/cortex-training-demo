"""Step 3: benchmark the fine-tuned model against its base model and frontier models.

Contestants, all given the same holdout documents and the same prompt:
  * tuned   Qwen3-0.6B + our checkpoint   (Cortex Training model deployment, 1 GPU)
  * base    Qwen3-0.6B, untrained          (Cortex Training model deployment, 1 GPU)
  * frontier models through Cortex AI Gateway (config: benchmark.gateway_models)

Writes CT_BENCH_RUNS / CT_BENCH_RESULTS. Deployments are always dropped at the end,
so no GPU is left billing. Scoring and cost math live in src/04_report.sql.
"""
import json
import sys
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "src"))
from common import CFG, GATEWAY, insert_rows, load_pat, parse_json, pip_install, session, training_client  # noqa: E402

pip_install("openai", "anthropic")
import anthropic  # noqa: E402
from openai import OpenAI  # noqa: E402

B = CFG["benchmark"]
BASE_MODEL = CFG["training"]["base_model"]
CONCURRENCY = B["concurrency"]
REQUEST_ID_HEADERS = ("x-snowflake-request-id", "x-request-id", "request-id")

s = session()
pat = load_pat()
ct = training_client()

s.sql("""CREATE TABLE IF NOT EXISTS CT_BENCH_RUNS (
    run_id STRING, started_at TIMESTAMP_LTZ, finished_at TIMESTAMP_LTZ, n_docs INT,
    checkpoint_id STRING, deployments VARIANT, status STRING, error STRING)""").collect()
s.sql("""CREATE TABLE IF NOT EXISTS CT_BENCH_RESULTS (
    run_id STRING, contestant STRING, model STRING, path STRING, doc_id INT,
    true_severity STRING, true_doc_type STRING, reference VARIANT, pred VARIANT, valid_json BOOLEAN,
    latency_s FLOAT, input_tokens INT, output_tokens INT, request_id STRING, error STRING,
    created_at TIMESTAMP_LTZ DEFAULT CURRENT_TIMESTAMP())""").collect()

ckpt = s.sql("SELECT job_id, checkpoint_id FROM CT_CHECKPOINTS ORDER BY created_at DESC LIMIT 1").collect()
if not ckpt:
    raise RuntimeError("No checkpoint in CT_CHECKPOINTS; run src/02_train.py first.")
JOB_ID, CHECKPOINT_ID = ckpt[0]["JOB_ID"], ckpt[0]["CHECKPOINT_ID"]
docs = s.sql("""SELECT doc_id, severity, doc_type, prompt, completion FROM SFT_TRAINING_DATA
                WHERE split = 'holdout' AND completion IS NOT NULL ORDER BY doc_id""").collect()
run_id = str(uuid.uuid4())
print(f"run {run_id}: {len(docs)} holdout docs, checkpoint {CHECKPOINT_ID}")
insert_rows(s, "CT_BENCH_RUNS", [{"run_id": run_id, "started_at": None, "finished_at": None,
                                  "n_docs": len(docs), "checkpoint_id": CHECKPOINT_ID, "deployments": {},
                                  "status": "RUNNING", "error": None}], json_cols={"deployments"})
s.sql("UPDATE CT_BENCH_RUNS SET started_at = CURRENT_TIMESTAMP() WHERE run_id = ?", params=[run_id]).collect()


def request_id(headers):
    return next((headers.get(h) for h in REQUEST_ID_HEADERS if headers and headers.get(h)), None)


def base_row(contestant, model, path, d):
    return {"run_id": run_id, "contestant": contestant, "model": model, "path": path, "doc_id": d["DOC_ID"],
            "true_severity": d["SEVERITY"], "true_doc_type": d["DOC_TYPE"],
            "reference": json.loads(d["COMPLETION"])}


def score(contestant, model, path, call):
    """Run `call(doc) -> (text, in_tok, out_tok, request_id)` over all docs, CONCURRENCY at a time."""
    def one(d):
        row = base_row(contestant, model, path, d)
        t0 = time.perf_counter()
        try:
            text, tin, tout, rid = call(d)
            pred = parse_json(text)
            row.update(pred=pred if pred is not None else {"raw": (text or "")[:2000]}, valid_json=pred is not None,
                       latency_s=time.perf_counter() - t0, input_tokens=tin, output_tokens=tout,
                       request_id=rid, error=None)
        except Exception as e:  # noqa: BLE001 - record and keep going
            row.update(pred=None, valid_json=False, latency_s=time.perf_counter() - t0, input_tokens=None,
                       output_tokens=None, request_id=None, error=str(e)[:1000])
        return row

    t0 = time.perf_counter()
    with ThreadPoolExecutor(CONCURRENCY) as pool:
        rows = list(pool.map(one, docs))
    wall = time.perf_counter() - t0
    insert_rows(s, "CT_BENCH_RESULTS", rows, json_cols={"reference", "pred"})
    ok = sum(r["valid_json"] for r in rows)
    sev = sum(str((r["pred"] or {}).get("severity", "")).lower() == r["true_severity"] for r in rows)
    print(f"  {contestant:18s} valid_json {ok}/{len(rows)}  severity {sev}/{len(rows)}  wall {wall:.0f}s")
    errors = [r["error"] for r in rows if r["error"]]
    if len(errors) == len(rows):
        raise RuntimeError(f"every request to {contestant} failed, e.g.: {errors[0]}")
    return wall


# --- Deployed open-weights models (tuned + base) ------------------------------
def deployment_caller(base_url, deployment_id, no_think=False):
    llm = OpenAI(base_url=base_url, api_key=pat, timeout=180, max_retries=2,
                 default_headers={"X-Snowflake-Authorization-Token-Type": "PROGRAMMATIC_ACCESS_TOKEN"})
    # The deployment endpoint rejects chat_template_kwargs, so the untuned base model gets
    # Qwen3's documented "/no_think" soft switch instead; the tuned model was trained without
    # thinking and gets the exact training prompt.
    suffix = " /no_think" if no_think else ""

    def call(d):
        r = llm.chat.completions.create(
            model=deployment_id, messages=[{"role": "user", "content": d["PROMPT"] + suffix}],
            max_completion_tokens=600, temperature=0, frequency_penalty=0.5)
        u = r.usage
        return r.choices[0].message.content, getattr(u, "prompt_tokens", None), getattr(u, "completion_tokens", None), None
    return call


def deploy(source):
    spec = {"deployment": {"class": "EVALUATION", "min_replicas": 1, "gpus_per_replica": 1, "gpu_type": "H200"},
            "source": source, "inference": {"max_seq_len": 4096}}
    dep_id = ct.create_model_deployment(spec)["deployment"]
    return dep_id, time.time()


deployments = {}
status, error = "SUCCEEDED", None
try:
    print("deploying tuned + base models (several minutes)...")
    for name, source in (("tuned", {"type": "checkpoint", "job_id": JOB_ID, "checkpoint_id": CHECKPOINT_ID}),
                         ("base", {"type": "base_model", "model": BASE_MODEL})):
        dep_id, created = deploy(source)
        deployments[name] = {"deployment_id": dep_id, "created_ts": created}
    for name, dep in deployments.items():
        ready = ct.wait_for_model_deployment(dep["deployment_id"])
        dep.update(base_url=ready["base_url"], ready_ts=time.time())
        print(f"  {name} ready after {dep['ready_ts'] - dep['created_ts']:.0f}s")

    print("scoring deployed models:")
    for name in ("tuned", "base"):
        dep = deployments[name]
        dep["scoring_wall_s"] = score(f"qwen3-0.6b-{name}", BASE_MODEL, "cortex_training_deployment",
                                      deployment_caller(dep["base_url"], dep["deployment_id"], no_think=(name == "base")))
except Exception:  # noqa: BLE001
    status, error = "FAILED", traceback.format_exc()[-2000:]
    s.sql("UPDATE CT_BENCH_RUNS SET finished_at = CURRENT_TIMESTAMP(), status = ?, error = ? WHERE run_id = ?",
          params=[status, error, run_id]).collect()
    raise
finally:
    for name, dep in deployments.items():  # always release GPUs
        try:
            ct.drop_model_deployment(dep["deployment_id"])
        except Exception as e:  # noqa: BLE001
            print(f"WARNING: could not drop {dep['deployment_id']}: {e} -- run src/99_cleanup.py")
        dep["dropped_ts"] = time.time()
        dep["gpu_held_s"] = dep["dropped_ts"] - dep["created_ts"]
    print("deployments dropped")

# --- Frontier models through Cortex AI Gateway --------------------------------
oai = OpenAI(api_key=pat, base_url=f"{GATEWAY}/v1", timeout=300, max_retries=2)
claude = anthropic.Anthropic(api_key="not-used", base_url=GATEWAY, timeout=300, max_retries=2,
                             default_headers={"Authorization": f"Bearer {pat}"})


def gateway_caller(model, api):
    def call(d):
        if api == "chat_completions":
            raw = oai.chat.completions.with_raw_response.create(
                model=model, messages=[{"role": "user", "content": d["PROMPT"]}], max_completion_tokens=4000)
            r = raw.parse()
            return r.choices[0].message.content, r.usage.prompt_tokens, r.usage.completion_tokens, request_id(raw.headers)
        raw = claude.messages.with_raw_response.create(
            model=model, max_tokens=1500, messages=[{"role": "user", "content": d["PROMPT"]}])
        r = raw.parse()
        text = "".join(b.text for b in r.content if b.type == "text")
        return text, r.usage.input_tokens, r.usage.output_tokens, request_id(raw.headers) or r.id
    return call


try:
    print("scoring gateway models:")
    for model, api in B["gateway_models"].items():
        score(model, model, "ai_gateway", gateway_caller(model, api))
except Exception:  # noqa: BLE001
    status, error = "FAILED", traceback.format_exc()[-2000:]
    raise
finally:
    s.sql("UPDATE CT_BENCH_RUNS SET finished_at = CURRENT_TIMESTAMP(), status = ?, error = ?, "
          "deployments = PARSE_JSON(?) WHERE run_id = ?",
          params=[status, error, json.dumps(deployments), run_id]).collect()
    print("status:", status, "| next: run src/04_report.sql")
