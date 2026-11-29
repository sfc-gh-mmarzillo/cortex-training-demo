"""Latency benchmark: fine-tuned Qwen3-0.6B deployment vs. Snowflake-hosted AI_COMPLETE models.

Measures, on the same holdout prompts:
  - deployment (direct OpenAI client): time-to-first-token (TTFT), total latency, output tokens/sec
  - EXTRACT_DOC_SUMMARY UDF (SQL path, includes UDF + network overhead)
  - AI_COMPLETE llama3.1-8b and llama3.3-70b (SQL path)
Results are written to CORTEX_TRAINING_DEMO.PUBLIC.CT_LATENCY_RESULTS.
"""
import statistics
import subprocess
import sys
import time
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "openai"], check=True)

from openai import OpenAI  # noqa: E402
from snowflake.snowpark.context import get_active_session  # noqa: E402

N = 10
DB_SCHEMA = "CORTEX_TRAINING_DEMO.PUBLIC"
session = get_active_session()
session.sql("ALTER SESSION SET USE_CACHED_RESULT = FALSE").collect()

dep = session.sql(f"SELECT deployment_id, base_url FROM {DB_SCHEMA}.CT_DEPLOYMENTS "
                  "ORDER BY created_at DESC LIMIT 1").collect()[0]
rows = session.sql(f"""SELECT doc_id, prompt FROM {DB_SCHEMA}.SFT_TRAINING_DATA
                       WHERE split = 'holdout' ORDER BY doc_id LIMIT {N}""").collect()

llm = OpenAI(base_url=dep["BASE_URL"], api_key=Path(".ct_pat").read_text().strip(),
             default_headers={"X-Snowflake-Authorization-Token-Type": "PROGRAMMATIC_ACCESS_TOKEN"})

results = []  # (path, doc_id, ttft_s, total_s, out_tokens)

for r in rows:
    start = time.perf_counter()
    ttft, n_chunks, usage = None, 0, None
    stream = llm.chat.completions.create(
        model=dep["DEPLOYMENT_ID"], messages=[{"role": "user", "content": r["PROMPT"]}],
        max_completion_tokens=400, temperature=0, frequency_penalty=0.5, stream=True,
        stream_options={"include_usage": True},
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            ttft = ttft or time.perf_counter() - start
            n_chunks += 1
        if getattr(chunk, "usage", None):
            usage = chunk.usage
    total = time.perf_counter() - start
    out_tokens = usage.completion_tokens if usage else n_chunks
    results.append(("tuned-0.6b deployment (direct)", r["DOC_ID"], ttft, total, out_tokens))

SQL_PATHS = {
    "tuned-0.6b UDF (SQL)": f"SELECT {DB_SCHEMA}.EXTRACT_DOC_SUMMARY(d.doc_text) "
                            f"FROM {DB_SCHEMA}.RAW_DOCUMENTS d WHERE doc_id = ?",
    "AI_COMPLETE llama3.1-8b": f"SELECT AI_COMPLETE('llama3.1-8b', prompt) "
                               f"FROM {DB_SCHEMA}.SFT_TRAINING_DATA WHERE doc_id = ?",
    "AI_COMPLETE llama3.3-70b": f"SELECT AI_COMPLETE('llama3.3-70b', prompt) "
                                f"FROM {DB_SCHEMA}.SFT_TRAINING_DATA WHERE doc_id = ?",
}
for name, sql in SQL_PATHS.items():
    for r in rows:
        start = time.perf_counter()
        out = session.sql(sql, params=[r["DOC_ID"]]).collect()[0][0]
        total = time.perf_counter() - start
        results.append((name, r["DOC_ID"], None, total, len(str(out)) // 4))  # ~4 chars/token

df = session.create_dataframe(results, schema=["PATH", "DOC_ID", "TTFT_S", "TOTAL_S", "OUT_TOKENS"])
df.write.mode("overwrite").save_as_table(f"{DB_SCHEMA}.CT_LATENCY_RESULTS")

print(f"{'path':34s} {'p50 s':>7s} {'p90 s':>7s} {'mean s':>7s} {'TTFT p50':>9s} {'tok/s':>7s}")
for name in dict.fromkeys(p for p, *_ in results):
    rs = [x for x in results if x[0] == name]
    totals = sorted(x[3] for x in rs)
    ttfts = [x[2] for x in rs if x[2] is not None]
    tps = statistics.mean(x[4] / x[3] for x in rs)
    p90 = totals[min(len(totals) - 1, int(0.9 * len(totals)))]
    print(f"{name:34s} {statistics.median(totals):7.2f} {p90:7.2f} {statistics.mean(totals):7.2f} "
          f"{(statistics.median(ttfts) if ttfts else float('nan')):9.2f} {tps:7.1f}")
