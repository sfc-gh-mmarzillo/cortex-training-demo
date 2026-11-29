-- =============================================================================
-- 04_report.sql: score the benchmark run and build the tables used in the README.
-- Run after src/03_benchmark.py. Re-runnable.
--
-- Gateway credits come from ACCOUNT_USAGE.AI_GATEWAY_USAGE_HISTORY, which can lag
-- by up to a few hours; re-run step 3 of this file later for final cost numbers.
-- =============================================================================
USE SCHEMA CORTEX_TRAINING_DEMO.DEMO_RUN;

-- 1) Normalized scoring. Every model is scored with the same rules. Free-text
--    doc_type labels are mapped onto the 8 canonical types before comparison.
CREATE OR REPLACE VIEW CT_BENCH_SCORED AS
WITH latest AS (
  SELECT run_id FROM CT_BENCH_RUNS WHERE status = 'SUCCEEDED' QUALIFY ROW_NUMBER() OVER (ORDER BY started_at DESC) = 1
)
SELECT r.*,
  LOWER(TRIM(r.pred:severity::STRING)) = r.true_severity AS severity_match,
  CASE
    WHEN LOWER(r.pred:doc_type::STRING) ILIKE ANY ('%ticket%', '%support%') THEN 'customer support ticket'
    WHEN LOWER(r.pred:doc_type::STRING) ILIKE ANY ('%incident%', '%outage%') THEN 'IT incident report'
    WHEN LOWER(r.pred:doc_type::STRING) ILIKE ANY ('%email%', '%e-mail%', '%thread%', '%memo%') THEN 'internal email thread'
    WHEN LOWER(r.pred:doc_type::STRING) ILIKE ANY ('%field%', '%service note%', '%service report%') THEN 'field service note'
    WHEN LOWER(r.pred:doc_type::STRING) ILIKE '%review%' THEN 'product review'
    WHEN LOWER(r.pred:doc_type::STRING) ILIKE ANY ('%audit%', '%compliance%', '%finding%') THEN 'compliance audit finding'
    WHEN LOWER(r.pred:doc_type::STRING) ILIKE ANY ('%sales%', '%call%', '%transcript%') THEN 'sales call transcript'
    WHEN LOWER(r.pred:doc_type::STRING) ILIKE ANY ('%bug%', '%defect%', '%issue report%') THEN 'bug report'
  END AS pred_doc_type_norm,
  pred_doc_type_norm = r.true_doc_type AS doc_type_match,
  ARRAYS_OVERLAP(
    TRANSFORM(r.pred:people::ARRAY, x VARIANT -> LOWER(x::STRING)::VARIANT),
    TRANSFORM(r.reference:people::ARRAY, x VARIANT -> LOWER(x::STRING)::VARIANT)) AS people_overlap
FROM CT_BENCH_RESULTS r JOIN latest USING (run_id);

-- 2) LLM judge: grade each summary 1-5 against the reference answer key.
--    The judge model (llama3.3-70b) is not one of the contestants.
CREATE OR REPLACE TABLE CT_BENCH_JUDGE AS
SELECT run_id, contestant, doc_id,
  AI_COMPLETE(
    model => 'llama3.3-70b',
    prompt => 'You grade document summaries. Compare the CANDIDATE summary to the REFERENCE summary for the same '
           || 'document. Score 5 = same key facts, 3 = partially correct or missing key facts, 1 = wrong or empty.\n\n'
           || 'REFERENCE: ' || COALESCE(reference:summary::STRING, '') || '\n\nCANDIDATE: '
           || COALESCE(pred:summary::STRING, '(none)'),
    response_format => {'type':'json','schema':{'type':'object','properties':{'score':{'type':'integer'}},'required':['score']}}
  ):score::INT AS judge_score
FROM CT_BENCH_SCORED;

-- 3) Cost. Gateway models: actual credits per request. Deployed models: GPU time.
--    "steady_state" = GPU-seconds while scoring at the configured concurrency on 1 GPU.
--    "incl_startup" = GPU-seconds from deployment create to drop (includes model load).
CREATE OR REPLACE VIEW CT_BENCH_COST AS
WITH runs AS (
  SELECT run_id, n_docs, deployments FROM CT_BENCH_RUNS
  WHERE status = 'SUCCEEDED' QUALIFY ROW_NUMBER() OVER (ORDER BY started_at DESC) = 1
),
gw AS (
  SELECT s.contestant, SUM(u.credits) AS credits, COUNT(u.request_id) AS billed, COUNT(*) AS calls
  FROM CT_BENCH_SCORED s
  LEFT JOIN SNOWFLAKE.ACCOUNT_USAGE.AI_GATEWAY_USAGE_HISTORY u ON u.request_id = s.request_id
  WHERE s.path = 'ai_gateway' GROUP BY 1
),
dep AS (
  SELECT 'qwen3-0.6b-' || d.key AS contestant,
    d.value:scoring_wall_s::FLOAT AS scoring_s, d.value:gpu_held_s::FLOAT AS held_s
  FROM runs, LATERAL FLATTEN(runs.deployments) d
)
SELECT gw.contestant, 1000 * gw.credits / NULLIF(gw.billed, 0) AS credits_per_1k_docs,
       NULL::FLOAT AS credits_per_1k_docs_incl_startup, gw.billed || '/' || gw.calls AS billing_coverage
FROM gw
UNION ALL
SELECT dep.contestant,
       1000 * (dep.scoring_s / 3600 * 4.80) / runs.n_docs,
       1000 * (dep.held_s / 3600 * 4.80) / runs.n_docs,
       'gpu-seconds'
FROM dep, runs;

-- 4) Headline table (README "Results").
CREATE OR REPLACE VIEW CT_BENCH_SUMMARY AS
SELECT s.contestant, ANY_VALUE(s.path) AS path, COUNT(*) AS n,
  ROUND(AVG(IFF(s.valid_json, 1, 0)) * 100, 1) AS valid_json_pct,
  ROUND(AVG(IFF(s.severity_match, 1, 0)) * 100, 1) AS severity_acc_pct,
  ROUND(AVG(IFF(s.doc_type_match, 1, 0)) * 100, 1) AS doc_type_acc_pct,
  ROUND(AVG(IFF(s.people_overlap, 1, 0)) * 100, 1) AS people_found_pct,
  ROUND(AVG(j.judge_score), 2) AS judge_score_1_5,
  ROUND(MEDIAN(s.latency_s), 2) AS latency_p50_s,
  ROUND(PERCENTILE_CONT(0.9) WITHIN GROUP (ORDER BY s.latency_s), 2) AS latency_p90_s,
  ROUND(ANY_VALUE(c.credits_per_1k_docs), 4) AS credits_per_1k_docs,
  ROUND(ANY_VALUE(c.credits_per_1k_docs_incl_startup), 4) AS credits_per_1k_docs_incl_startup,
  ANY_VALUE(c.billing_coverage) AS billing_coverage
FROM CT_BENCH_SCORED s
LEFT JOIN CT_BENCH_JUDGE j ON j.run_id = s.run_id AND j.contestant = s.contestant AND j.doc_id = s.doc_id
LEFT JOIN CT_BENCH_COST c ON c.contestant = s.contestant
GROUP BY s.contestant;

SELECT * FROM CT_BENCH_SUMMARY ORDER BY severity_acc_pct DESC;

-- 5) Training curve (README "Training").
SELECT job_id, base_model, steps, ROUND(loss_curve[0]::FLOAT, 3) AS first_loss, ROUND(final_loss, 3) AS final_loss,
       ROUND(train_seconds / 60, 1) AS train_minutes
FROM CT_CHECKPOINTS ORDER BY created_at DESC LIMIT 1;

-- 6) What the demo itself cost (AI_TRAINING = GPUs; AI_FUNCTIONS/AI_INFERENCE = AI_COMPLETE + gateway).
SELECT service_type, ROUND(SUM(credits_used), 3) AS credits
FROM SNOWFLAKE.ACCOUNT_USAGE.METERING_HISTORY
WHERE start_time >= (SELECT MIN(created_at) FROM CT_CHECKPOINTS) - INTERVAL '2 hours'
  AND service_type IN ('AI_TRAINING', 'AI_FUNCTIONS', 'AI_INFERENCE')
GROUP BY 1 ORDER BY 1;
