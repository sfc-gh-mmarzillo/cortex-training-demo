-- =============================================================================
-- 02_gateway_monitor.sql: tables + views for the recurring AI Gateway monitor
-- (src/05_gateway_monitor.py). Optional: only needed if you schedule that job.
-- =============================================================================
USE SCHEMA CORTEX_TRAINING_DEMO.DEMO_RUN;

CREATE TABLE IF NOT EXISTS CT_GW_CONFIG (key STRING, value STRING, updated_at TIMESTAMP_LTZ DEFAULT CURRENT_TIMESTAMP());
CREATE TABLE IF NOT EXISTS CT_GW_RUNS (
  run_id STRING, started_at TIMESTAMP_LTZ, finished_at TIMESTAMP_LTZ, models ARRAY,
  n_extraction INT, n_tool INT, mcp_url STRING, status STRING, error STRING);
CREATE TABLE IF NOT EXISTS CT_GW_RESULTS (
  run_id STRING, model STRING, api STRING, doc_id INT, true_severity STRING, true_doc_type STRING,
  pred VARIANT, valid_json BOOLEAN, severity_match BOOLEAN, doc_type_match BOOLEAN,
  ttft_s FLOAT, total_s FLOAT, input_tokens INT, output_tokens INT, error STRING,
  created_at TIMESTAMP_LTZ DEFAULT CURRENT_TIMESTAMP(), request_ids ARRAY);
CREATE TABLE IF NOT EXISTS CT_GW_TOOL_RESULTS (
  run_id STRING, model STRING, api STRING, question_id INT, question STRING,
  expected_library_id STRING, expected_keyword STRING, n_tool_calls INT, tools_called ARRAY,
  valid_args BOOLEAN, library_id_match BOOLEAN, answer_has_keyword BOOLEAN, final_answer STRING,
  model_s FLOAT, tool_s FLOAT, total_s FLOAT, input_tokens INT, output_tokens INT, error STRING,
  created_at TIMESTAMP_LTZ DEFAULT CURRENT_TIMESTAMP(), request_ids ARRAY);
CREATE TABLE IF NOT EXISTS CT_GW_TOOL_QUESTIONS (
  question_id INT, library STRING, question STRING, expected_library_id STRING, expected_keyword STRING);

-- Questions answered with the Context7 MCP server (AI Gateway > MCP & Tools).
INSERT OVERWRITE INTO CT_GW_TOOL_QUESTIONS VALUES
 (1,'snowflake snowpark python','Using the library docs, which builder method creates a Snowpark Session from connection parameters?','snowpark-python','configs'),
 (2,'pandas','Using the library docs, which pandas function reads a CSV file into a DataFrame?','pandas','read_csv'),
 (3,'fastapi','Using the library docs, which FastAPI class do you instantiate to create an app?','fastapi','FastAPI'),
 (4,'requests','Using the library docs, which argument of requests.get sets a timeout?','requests','timeout'),
 (5,'pydantic','Using the library docs, which base class do you subclass to define a Pydantic model?','pydantic','BaseModel'),
 (6,'next.js','Using the library docs, which Next.js function fetches data at build time in the pages router?','next','getStaticProps'),
 (7,'react','Using the library docs, which React hook adds state to a function component?','react','useState'),
 (8,'numpy','Using the library docs, which NumPy function creates an array of zeros?','numpy','zeros'),
 (9,'streamlit','Using the library docs, which Streamlit function caches data-returning functions?','streamlit','cache_data'),
 (10,'sqlalchemy','Using the library docs, which SQLAlchemy function creates an Engine from a URL?','sqlalchemy','create_engine');

-- Paste the Context7 connection URL from AI Gateway > MCP & Tools > MCP Connections:
-- INSERT INTO CT_GW_CONFIG (key, value) VALUES ('mcp_url', 'https://<host>/api/v2/aigateways/snowflake/v1/mcp/gateway/v2/profile/default/context7/mcp');

CREATE OR REPLACE VIEW CT_GW_MODEL_METRICS AS
WITH req_cost AS (
  SELECT request_id, credits FROM SNOWFLAKE.ACCOUNT_USAGE.AI_GATEWAY_USAGE_HISTORY
  WHERE start_time >= DATEADD(day, -120, CURRENT_DATE())
),
ext AS (
  SELECT r.run_id, r.model, ANY_VALUE(r.api) api, COUNT(*) n_docs,
    ROUND(AVG(IFF(r.valid_json, 1, 0)), 3) valid_json_rate,
    ROUND(AVG(IFF(r.severity_match, 1, 0)), 3) severity_acc,
    ROUND(AVG(IFF(r.doc_type_match, 1, 0)), 3) doc_type_acc,
    ROUND(MEDIAN(r.total_s), 3) latency_p50_s,
    ROUND(PERCENTILE_CONT(0.9) WITHIN GROUP (ORDER BY r.total_s), 3) latency_p90_s,
    ROUND(MEDIAN(r.ttft_s), 3) ttft_p50_s,
    ROUND(AVG(r.output_tokens / NULLIF(r.total_s, 0)), 1) output_tok_per_s,
    COUNT_IF(r.error IS NOT NULL) extraction_errors
  FROM CT_GW_RESULTS r GROUP BY 1, 2
),
ext_cost AS (
  SELECT r.run_id, r.model, SUM(c.credits) credits
  FROM CT_GW_RESULTS r, LATERAL FLATTEN(r.request_ids) f
  JOIN req_cost c ON c.request_id = f.value::STRING GROUP BY 1, 2
),
tool AS (
  SELECT run_id, model, COUNT(*) n_questions,
    ROUND(AVG(IFF(n_tool_calls > 0, 1, 0)), 3) tool_call_rate,
    ROUND(AVG(n_tool_calls), 2) avg_tool_calls,
    ROUND(AVG(IFF(valid_args, 1, 0)), 3) valid_args_rate,
    ROUND(AVG(IFF(library_id_match, 1, 0)), 3) library_id_acc,
    ROUND(AVG(IFF(answer_has_keyword, 1, 0)), 3) answer_acc,
    ROUND(MEDIAN(total_s), 3) tool_task_p50_s,
    ROUND(MEDIAN(tool_s), 3) mcp_time_p50_s,
    COUNT_IF(error IS NOT NULL) tool_errors
  FROM CT_GW_TOOL_RESULTS GROUP BY 1, 2
),
tool_cost AS (
  SELECT r.run_id, r.model, SUM(c.credits) credits
  FROM CT_GW_TOOL_RESULTS r, LATERAL FLATTEN(r.request_ids) f
  JOIN req_cost c ON c.request_id = f.value::STRING GROUP BY 1, 2
)
SELECT run.started_at, e.*,
  ROUND(ec.credits, 6) extraction_credits,
  ROUND(1000 * ec.credits / NULLIF(e.n_docs, 0), 4) credits_per_1k_docs,
  t.n_questions, t.tool_call_rate, t.avg_tool_calls, t.valid_args_rate, t.library_id_acc, t.answer_acc,
  t.tool_task_p50_s, t.mcp_time_p50_s, t.tool_errors, ROUND(tc.credits, 6) tool_credits
FROM ext e
JOIN CT_GW_RUNS run ON run.run_id = e.run_id
LEFT JOIN ext_cost ec ON ec.run_id = e.run_id AND ec.model = e.model
LEFT JOIN tool t ON t.run_id = e.run_id AND t.model = e.model
LEFT JOIN tool_cost tc ON tc.run_id = e.run_id AND tc.model = e.model;

CREATE OR REPLACE VIEW CT_GW_TREND AS
SELECT DATE_TRUNC('day', started_at) run_date, model,
  severity_acc, doc_type_acc, valid_json_rate, latency_p50_s, latency_p90_s, ttft_p50_s,
  credits_per_1k_docs, tool_call_rate, library_id_acc, answer_acc, tool_task_p50_s,
  severity_acc - LAG(severity_acc) OVER (PARTITION BY model ORDER BY started_at) severity_acc_delta,
  latency_p50_s - LAG(latency_p50_s) OVER (PARTITION BY model ORDER BY started_at) latency_p50_delta_s
FROM CT_GW_MODEL_METRICS;
