-- =============================================================================
-- 01_generate_data.sql: synthetic "large unstructured documents" for the demo.
--
-- 1. RAW_DOCUMENTS: 2,000 messy, realistic enterprise documents (support tickets,
--    incident reports, email threads, bug reports...) written by AI_COMPLETE.
-- 2. SFT_TRAINING_DATA: each document paired with a reference JSON extraction
--    (an "answer key" produced by a larger model with structured output),
--    split 95% train / 5% holdout. The holdout set is never trained on.
--
-- Cost: ~4,000 AI_COMPLETE calls (a few AI Credits). Runtime: ~10-20 minutes.
-- =============================================================================
USE SCHEMA CORTEX_TRAINING_DEMO.DEMO_RUN;

CREATE OR REPLACE TABLE RAW_DOCUMENTS AS
WITH seeds AS (
  SELECT SEQ4() AS doc_id,
    ARRAY_CONSTRUCT('customer support ticket','IT incident report','internal email thread','field service note',
                    'product review','compliance audit finding','sales call transcript','bug report')[UNIFORM(0,7,RANDOM())]::STRING AS doc_type,
    ARRAY_CONSTRUCT('banking','healthcare','retail','telecom','manufacturing','SaaS software','logistics',
                    'insurance','energy','education')[UNIFORM(0,9,RANDOM())]::STRING AS industry,
    ARRAY_CONSTRUCT('low','medium','high','critical')[UNIFORM(0,3,RANDOM())]::STRING AS severity
  FROM TABLE(GENERATOR(ROWCOUNT => 2000)))
SELECT doc_id, doc_type, industry, severity,
  AI_COMPLETE('llama3.1-8b',
    'Write a realistic, messy ' || doc_type || ' from the ' || industry || ' industry, 250-400 words, about an issue of '
    || severity || ' severity. Use diverse, uncommon person names, company names, product names, dates and IDs. '
    || 'Output only the document text, no preamble. Variation seed: ' || doc_id || '-' || UNIFORM(1, 1000000, RANDOM())) AS doc_text
FROM seeds;

-- The task the model is trained on: document -> JSON summary with a fixed schema.
CREATE OR REPLACE TABLE SFT_TRAINING_DATA AS
SELECT doc_id, doc_type, industry, severity,
  'Extract a JSON summary of the following document with keys: doc_type, industry, severity (low|medium|high|critical), '
  || 'people (list), organizations (list), products (list), summary (one sentence).\n\nDocument:\n' || doc_text AS prompt,
  TO_JSON(AI_COMPLETE(
    model => 'llama3.3-70b',
    prompt => 'Extract a JSON summary of this document. Document type: ' || doc_type || '. Industry: ' || industry
              || '. Severity: ' || severity || '.\n\n' || doc_text,
    response_format => {'type':'json','schema':{'type':'object','properties':{
      'doc_type':{'type':'string'},'industry':{'type':'string'},'severity':{'type':'string'},
      'people':{'type':'array','items':{'type':'string'}},'organizations':{'type':'array','items':{'type':'string'}},
      'products':{'type':'array','items':{'type':'string'}},'summary':{'type':'string'}},
      'required':['doc_type','industry','severity','people','organizations','products','summary']}}
  )) AS completion,
  IFF(UNIFORM(0, 99, RANDOM()) < 5, 'holdout', 'train') AS split
FROM RAW_DOCUMENTS
WHERE doc_text IS NOT NULL;

-- Sanity check: expect ~1,900 train / ~100 holdout and very few NULL completions.
SELECT split, COUNT(*) AS n, COUNT_IF(completion IS NULL) AS null_completions,
       ROUND(AVG(LENGTH(prompt))) AS avg_prompt_chars
FROM SFT_TRAINING_DATA GROUP BY split;
