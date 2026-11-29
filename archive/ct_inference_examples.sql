-- =============================================================================
-- Using the Cortex Training fine-tuned model (Qwen3-0.6B) from SQL
-- alongside Snowflake AI functions.
--
-- The fine-tuned model is served by a Cortex Training model deployment and is
-- exposed to SQL through the UDF CORTEX_TRAINING_DEMO.PUBLIC.EXTRACT_DOC_SUMMARY.
-- (AI_COMPLETE('<name>') only accepts Snowflake-hosted / Cortex FINETUNE models.)
-- =============================================================================
USE SCHEMA CORTEX_TRAINING_DEMO.PUBLIC;

-- 1) Single document -> structured JSON with the fine-tuned model
SELECT doc_id, EXTRACT_DOC_SUMMARY(doc_text) AS prediction
FROM RAW_DOCUMENTS
WHERE doc_id = 5;

-- 2) Batch-score the holdout set into a predictions table:
--    fine-tuned model vs. base llama3.1-8b (AI_COMPLETE, structured output)
CREATE OR REPLACE TABLE CT_PREDICTIONS AS
SELECT
    s.doc_id,
    s.doc_type,
    s.industry,
    s.severity                                  AS true_severity,
    PARSE_JSON(s.completion)                    AS reference,
    EXTRACT_DOC_SUMMARY(d.doc_text)             AS tuned_pred,
    AI_COMPLETE(
        model => 'llama3.1-8b',
        prompt => s.prompt,
        response_format => {'type':'json','schema':{'type':'object','properties':{
            'doc_type':{'type':'string'},'industry':{'type':'string'},'severity':{'type':'string'},
            'people':{'type':'array','items':{'type':'string'}},
            'organizations':{'type':'array','items':{'type':'string'}},
            'products':{'type':'array','items':{'type':'string'}},
            'summary':{'type':'string'}},
            'required':['doc_type','industry','severity','people','organizations','products','summary']}}
    )                                           AS base_pred,
    d.doc_text
FROM SFT_TRAINING_DATA s
JOIN RAW_DOCUMENTS d USING (doc_id)
WHERE s.split = 'holdout' AND s.completion IS NOT NULL;

-- 3) Accuracy: tuned vs. base on severity and doc_type
SELECT
    COUNT(*)                                                                                  AS n,
    ROUND(AVG(IFF(LOWER(tuned_pred:severity::STRING) = true_severity, 1, 0)), 3)              AS tuned_severity_acc,
    ROUND(AVG(IFF(LOWER(base_pred:severity::STRING)  = true_severity, 1, 0)), 3)              AS base_severity_acc,
    ROUND(AVG(IFF(REPLACE(LOWER(tuned_pred:doc_type::STRING), '_', ' ') = doc_type, 1, 0)), 3) AS tuned_doc_type_acc,
    ROUND(AVG(IFF(REPLACE(LOWER(base_pred:doc_type::STRING),  '_', ' ') = doc_type, 1, 0)), 3) AS base_doc_type_acc,
    ROUND(AVG(IFF(tuned_pred:summary IS NOT NULL, 1, 0)), 3)                                  AS tuned_valid_json_rate
FROM CT_PREDICTIONS;

-- 4) AI_SIMILARITY: how close is each model's summary to the reference summary?
SELECT
    ROUND(AVG(AI_SIMILARITY(tuned_pred:summary::STRING, reference:summary::STRING)), 3) AS tuned_summary_similarity,
    ROUND(AVG(AI_SIMILARITY(base_pred:summary::STRING,  reference:summary::STRING)), 3) AS base_summary_similarity
FROM CT_PREDICTIONS
WHERE tuned_pred:summary IS NOT NULL;

-- 5) AI_COMPLETE as an LLM judge: score the fine-tuned extraction 1-5 against the source doc
SELECT
    doc_id,
    true_severity,
    tuned_pred:severity::STRING AS tuned_severity,
    AI_COMPLETE(
        model => 'llama3.3-70b',
        prompt => 'Score 1-5 how accurately this JSON extraction captures the document '
               || '(entities, severity, summary). Document:\n' || doc_text
               || '\n\nExtraction:\n' || tuned_pred::STRING,
        response_format => {'type':'json','schema':{'type':'object','properties':{
            'score':{'type':'integer'},'reason':{'type':'string'}},'required':['score','reason']}}
    ) AS judge
FROM CT_PREDICTIONS
ORDER BY doc_id
LIMIT 10;

-- 6) AI_FILTER over the model's output: which predicted-critical items involve customer safety?
SELECT doc_id, tuned_pred:organizations AS orgs, tuned_pred:summary::STRING AS summary
FROM CT_PREDICTIONS
WHERE LOWER(tuned_pred:severity::STRING) IN ('high', 'critical')
  AND AI_FILTER(PROMPT('Does this issue involve a risk to customer or patient safety? {0}',
                       tuned_pred:summary::STRING));

-- 7) AI_AGG: executive roll-up of the fine-tuned model's summaries by industry
SELECT
    LOWER(tuned_pred:industry::STRING) AS industry,
    COUNT(*)                           AS docs,
    AI_AGG(tuned_pred:summary::STRING,
           'Summarize the top recurring issues and recommended actions in 3 bullets.') AS rollup
FROM CT_PREDICTIONS
WHERE tuned_pred:summary IS NOT NULL
GROUP BY 1
ORDER BY docs DESC
LIMIT 5;

-- 8) AI_CLASSIFY on the extracted summary to route to a team
SELECT
    doc_id,
    tuned_pred:summary::STRING AS summary,
    AI_CLASSIFY(tuned_pred:summary::STRING,
                ['Engineering', 'Customer Success', 'Compliance', 'Field Operations']):labels[0]::STRING AS route_to
FROM CT_PREDICTIONS
WHERE tuned_pred:summary IS NOT NULL
ORDER BY doc_id
LIMIT 10;
