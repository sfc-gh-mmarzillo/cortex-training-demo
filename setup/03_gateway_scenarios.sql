-- =============================================================================
-- 03_gateway_scenarios.sql: observability queries for src/06_gateway_scenarios.py
-- Every scenario tags its requests with User-Agent "ct-scenarios/<name>".
-- =============================================================================
USE SCHEMA CORTEX_TRAINING_DEMO.DEMO_RUN;

-- Flattened span view over the gateway trace table.
CREATE OR REPLACE VIEW CT_GW_SPANS AS
SELECT trace:"trace_id"::STRING                                   trace_id,
       trace:"span_id"::STRING                                    span_id,
       record:"name"::STRING                                      span_name,
       record_attributes:"gen_ai.operation.name"::STRING          operation,      -- chat | execute_tool
       record_attributes:"gen_ai.request.model"::STRING           model,
       record_attributes:"gen_ai.provider.name"::STRING           provider,
       record_attributes:"openai.api.type"::STRING                api_type,
       record_attributes:"gen_ai.tool.name"::STRING               tool_name,
       record_attributes:"snow.mcp.server.id"::STRING             mcp_server,
       record_attributes:"mcp.method.name"::STRING                mcp_method,
       COALESCE(record_attributes:"http.request.header.user-agent"::STRING,
                record_attributes:"snow.ai_gateway.client"::STRING) client,
       REGEXP_SUBSTR(record_attributes:"http.request.header.user-agent"::STRING,
                     'ct-scenarios/([a-z0-9_]+)', 1, 1, 'e')      scenario,
       record_attributes:"gen_ai.request.max_tokens"::INT         max_tokens,
       record_attributes:"gen_ai.response.finish_reasons"         finish_reasons,
       record_attributes:"gen_ai.usage.input_tokens"::INT         input_tokens,
       record_attributes:"gen_ai.usage.output_tokens"::INT        output_tokens,
       record_attributes:"gen_ai.usage.cache_read.input_tokens"::INT cache_read_tokens,
       record_attributes:"http.status_code"::INT                  http_status,
       record_attributes:"error.type"::STRING                     error_type,
       record:"status":"code"::STRING                             status,
       resource_attributes:"snow.user.name"::STRING               username,
       start_timestamp,
       timestamp                                                  end_timestamp,
       DATEDIFF('ms', start_timestamp, timestamp)                 duration_ms
FROM TABLE(AGENT_TRACE_TABLE('SNOWFLAKE'));

-- 1. Traffic mix in the last day: LLM calls vs tool calls, per model / MCP server
SELECT operation, COALESCE(model, mcp_server) target, COUNT(*) spans,
       COUNT_IF(status = 'STATUS_CODE_ERROR') errors,
       MEDIAN(duration_ms) p50_ms, PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY duration_ms) p95_ms
FROM CT_GW_SPANS WHERE start_timestamp > DATEADD(day, -1, CURRENT_TIMESTAMP())
GROUP BY ALL ORDER BY spans DESC;

-- 2. Tool-call scorecard per MCP server + tool
SELECT mcp_server, tool_name, COUNT(*) calls, COUNT_IF(error_type IS NOT NULL) errors,
       ROUND(100 * errors / calls, 1) error_pct, ANY_VALUE(error_type) sample_error,
       MEDIAN(duration_ms) p50_ms, MAX(duration_ms) max_ms, MAX(start_timestamp) last_call
FROM CT_GW_SPANS WHERE operation = 'execute_tool'
GROUP BY ALL ORDER BY calls DESC;

-- 3. Per-scenario rollup straight from traces
SELECT scenario, LISTAGG(DISTINCT model, ', ') models, COUNT(*) llm_spans,
       SUM(input_tokens) in_tok, SUM(output_tokens) out_tok, SUM(cache_read_tokens) cached_tok,
       ARRAY_UNIQUE_AGG(finish_reasons[0]::STRING) finish_reasons,
       COUNT_IF(status = 'STATUS_CODE_ERROR') errors, SUM(duration_ms) total_ms
FROM CT_GW_SPANS WHERE scenario IS NOT NULL
GROUP BY ALL ORDER BY scenario;

-- 4. Finish-reason distribution (tool_calls / tool_use vs stop vs length)
SELECT model, f.value::STRING finish_reason, COUNT(*) n
FROM CT_GW_SPANS, LATERAL FLATTEN(finish_reasons) f
WHERE start_timestamp > DATEADD(day, -1, CURRENT_TIMESTAMP())
GROUP BY ALL ORDER BY model, n DESC;

-- 5. Errors with cause
SELECT COALESCE(model, mcp_server || ':' || tool_name) target, scenario, error_type, http_status, COUNT(*) n
FROM CT_GW_SPANS WHERE status = 'STATUS_CODE_ERROR' OR error_type IS NOT NULL
GROUP BY ALL ORDER BY n DESC;

-- 6. Prompt-cache effectiveness (long_context_cached_sonnet)
SELECT model, start_timestamp, input_tokens, cache_read_tokens,
       ROUND(100 * cache_read_tokens / NULLIF(input_tokens + cache_read_tokens, 0), 1) cache_hit_pct
FROM CT_GW_SPANS WHERE cache_read_tokens > 0 ORDER BY start_timestamp DESC LIMIT 20;

-- 7. Client breakdown (SDKs, agents, scenario tags)
SELECT SPLIT_PART(client, ' ', 1) client, operation, COUNT(*) spans, COUNT(DISTINCT username) users
FROM CT_GW_SPANS GROUP BY ALL ORDER BY spans DESC;

-- 8. Hourly timeline by operation (paste into a Snowsight chart)
SELECT DATE_TRUNC('hour', start_timestamp) hr, operation, COUNT(*) spans, SUM(output_tokens) out_tok
FROM CT_GW_SPANS WHERE start_timestamp > DATEADD(day, -7, CURRENT_TIMESTAMP())
GROUP BY ALL ORDER BY hr;

-- 9. Client-side results joined to gateway credits
WITH c AS (SELECT request_id, credits FROM SNOWFLAKE.ACCOUNT_USAGE.AI_GATEWAY_USAGE_HISTORY
           WHERE start_time > DATEADD(day, -7, CURRENT_DATE()))
SELECT r.run_id, r.scenario, r.category, r.model, r.n_llm_calls, r.n_tool_calls, r.tools_called,
       r.finish_reasons, r.input_tokens, r.output_tokens, r.cache_read_tokens,
       ROUND(r.latency_s, 2) latency_s, ROUND(SUM(c.credits), 6) credits, r.expected_error, r.error
FROM CT_GW_SCENARIO_RESULTS r, LATERAL FLATTEN(r.request_ids, OUTER => TRUE) f
LEFT JOIN c ON c.request_id = f.value::STRING
WHERE r.run_id = (SELECT run_id FROM CT_GW_SCENARIO_RESULTS ORDER BY created_at DESC LIMIT 1)
GROUP BY ALL ORDER BY r.category, r.scenario;
