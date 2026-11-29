"""Use the Cortex Training fine-tuned model (Qwen3-0.6B) from Python:
  A) Call the model deployment directly with the OpenAI client (streaming + batch).
  B) Use Snowpark to call the EXTRACT_DOC_SUMMARY UDF together with Snowflake AI functions.
"""
import json
import subprocess
import sys
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "openai"], check=True)

from openai import OpenAI  # noqa: E402
from snowflake.snowpark.context import get_active_session  # noqa: E402
from snowflake.snowpark.functions import call_function, col, lit, lower  # noqa: E402

session = get_active_session()
DB_SCHEMA = "CORTEX_TRAINING_DEMO.PUBLIC"
INSTRUCTION = ("Extract a JSON summary of the following document with keys: doc_type, industry, "
               "severity (low|medium|high|critical), people (list), organizations (list), "
               "products (list), summary (one sentence).\n\nDocument:\n")

deployment = session.sql(
    f"SELECT deployment_id, base_url FROM {DB_SCHEMA}.CT_DEPLOYMENTS ORDER BY created_at DESC LIMIT 1"
).collect()[0]
pat = Path(".ct_pat").read_text().strip()

# --- A) OpenAI-compatible client -> fine-tuned deployment -----------------------
llm = OpenAI(
    base_url=deployment["BASE_URL"],
    api_key=pat,
    default_headers={"X-Snowflake-Authorization-Token-Type": "PROGRAMMATIC_ACCESS_TOKEN"},
)

new_doc = """Subject: URGENT - cold chain failure at Dock 7
From: Priya Okonkwo (QA Lead, NorthPeak Logistics)
To: Mateo Lindqvist
Reefer unit RX-4410 on trailer TR-88213 lost power for ~3 hours overnight. Temp logger shows
peak 14C for a load of Velacor insulin pens bound for St. Brigid Medical. We have quarantined the
pallets and opened deviation DEV-2291. Need a decision on disposal vs. stability review by 10am."""

print("=== A1) Streaming prediction from the fine-tuned model ===")
stream = llm.chat.completions.create(
    model=deployment["DEPLOYMENT_ID"],
    messages=[{"role": "user", "content": INSTRUCTION + new_doc}],
    max_completion_tokens=400,
    temperature=0,
    frequency_penalty=0.5,
    stream=True,
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
print()

print("\n=== A2) Batch predictions for a few holdout docs ===")
docs = session.sql(f"""
    SELECT s.doc_id, s.severity, d.doc_text
    FROM {DB_SCHEMA}.SFT_TRAINING_DATA s JOIN {DB_SCHEMA}.RAW_DOCUMENTS d USING (doc_id)
    WHERE s.split = 'holdout' ORDER BY doc_id LIMIT 3""").collect()
for r in docs:
    out = llm.chat.completions.create(
        model=deployment["DEPLOYMENT_ID"],
        messages=[{"role": "user", "content": INSTRUCTION + r["DOC_TEXT"]}],
        max_completion_tokens=400, temperature=0, frequency_penalty=0.5,
    ).choices[0].message.content
    try:
        pred_sev = json.loads(out).get("severity")
    except ValueError:
        pred_sev = "<unparsed>"
    print(f"doc {r['DOC_ID']}: true={r['SEVERITY']} predicted={pred_sev}")

# --- B) Snowpark: UDF + AI functions on DataFrames ------------------------------
print("\n=== B1) Snowpark: fine-tuned UDF on a DataFrame ===")
docs_df = session.table(f"{DB_SCHEMA}.RAW_DOCUMENTS").filter(col("DOC_ID").in_([5, 20, 81]))
scored = docs_df.with_column("PRED", call_function(f"{DB_SCHEMA}.EXTRACT_DOC_SUMMARY", col("DOC_TEXT")))
scored.select("DOC_ID", col("PRED")["severity"].alias("SEVERITY"),
              col("PRED")["summary"].alias("SUMMARY")).show()

print("=== B2) Accuracy from CT_PREDICTIONS (tuned vs base llama3.1-8b) ===")
session.sql(f"""
    SELECT COUNT(*) AS n,
        ROUND(AVG(IFF(LOWER(tuned_pred:severity::STRING) = true_severity, 1, 0)), 3) AS tuned_severity_acc,
        ROUND(AVG(IFF(LOWER(base_pred:severity::STRING)  = true_severity, 1, 0)), 3) AS base_severity_acc,
        ROUND(AVG(IFF(REPLACE(LOWER(tuned_pred:doc_type::STRING), '_', ' ') = doc_type, 1, 0)), 3) AS tuned_doc_type_acc,
        ROUND(AVG(IFF(REPLACE(LOWER(base_pred:doc_type::STRING),  '_', ' ') = doc_type, 1, 0)), 3) AS base_doc_type_acc
    FROM {DB_SCHEMA}.CT_PREDICTIONS""").show()

print("=== B3) AI_CLASSIFY + AI_SENTIMENT on the model's summaries ===")
preds = session.table(f"{DB_SCHEMA}.CT_PREDICTIONS").filter(col("TUNED_PRED")["summary"].is_not_null())
summary = col("TUNED_PRED")["summary"].cast("string")
preds.select(
    "DOC_ID",
    lower(col("TUNED_PRED")["severity"].cast("string")).alias("SEVERITY"),
    call_function("AI_CLASSIFY", summary,
                  lit(["Engineering", "Customer Success", "Compliance", "Field Operations"])
                  )["labels"][0].cast("string").alias("ROUTE_TO"),
    call_function("AI_SENTIMENT", summary)["categories"][0]["sentiment"].cast("string").alias("SENTIMENT"),
).sort("DOC_ID").show(10)

print("=== B4) AI_AGG roll-up of critical issues ===")
print(session.sql(f"""
    SELECT AI_AGG(tuned_pred:summary::STRING,
                  'In 3 bullets, what are the most urgent issues and who should act?') AS rollup
    FROM {DB_SCHEMA}.CT_PREDICTIONS
    WHERE LOWER(tuned_pred:severity::STRING) = 'critical'""").collect()[0]["ROLLUP"])
