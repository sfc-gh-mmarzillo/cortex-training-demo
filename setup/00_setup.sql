-- =============================================================================
-- 00_setup.sql: one-time setup for the Cortex Training demo.
-- Run as ACCOUNTADMIN (or a role with CREATE DATABASE, CREATE INTEGRATION and
-- CREATE NETWORK RULE). Edit the three values at the top of the block first.
-- =============================================================================
EXECUTE IMMEDIATE $$
BEGIN
  LET demo_db      STRING := 'CORTEX_TRAINING_DEMO';
  LET demo_schema  STRING := 'DEMO_RUN';
  -- Your account host with hyphens (same value as config.toml). Needed for egress to the
  -- Cortex Training, model deployment and AI Gateway REST endpoints.
  LET account_host STRING := 'myorg-myaccount.snowflakecomputing.com';

  EXECUTE IMMEDIATE 'CREATE DATABASE IF NOT EXISTS ' || :demo_db;
  EXECUTE IMMEDIATE 'CREATE SCHEMA IF NOT EXISTS ' || :demo_db || '.' || :demo_schema;

  -- Egress for the Workspace notebook service that runs src/*.py:
  -- PyPI + GitHub (client install), Hugging Face (Qwen tokenizer), and your account host.
  EXECUTE IMMEDIATE 'CREATE NETWORK RULE IF NOT EXISTS ' || :demo_db || '.' || :demo_schema
    || '.CT_DEMO_EGRESS_RULE MODE = EGRESS TYPE = HOST_PORT VALUE_LIST = ('
    || '''pypi.org'', ''files.pythonhosted.org'', ''github.com'', ''codeload.github.com'', ''*.githubusercontent.com'', '
    || '''huggingface.co'', ''*.huggingface.co'', ''*.hf.co'', ''*.xethub.hf.co'', ''*.cdn.hf.co'', '
    || '''' || :account_host || ''')';

  EXECUTE IMMEDIATE 'CREATE EXTERNAL ACCESS INTEGRATION IF NOT EXISTS CT_DEMO_EAI ALLOWED_NETWORK_RULES = ('
    || :demo_db || '.' || :demo_schema || '.CT_DEMO_EGRESS_RULE) ENABLED = TRUE';
  RETURN 'setup complete: ' || :demo_db || '.' || :demo_schema;
END;
$$;

-- AI Gateway USAGE is granted to PUBLIC by default. If your admin revoked it:
-- GRANT USAGE ON AI GATEWAY SNOWFLAKE TO ROLE <your_role>;

-- Next steps (Snowsight):
--  1. Create a PAT: Settings > Authentication > Programmatic access tokens
--     (or ALTER USER <you> ADD PROGRAMMATIC ACCESS TOKEN demo_pat DAYS_TO_EXPIRY = 30)
--     and save the secret to a file named .ct_pat in the workspace root.
--  2. Attach CT_DEMO_EAI to the Workspace notebook service that runs src/*.py
--     (service settings > External access integrations).
--  3. Run setup/01_generate_data.sql.
