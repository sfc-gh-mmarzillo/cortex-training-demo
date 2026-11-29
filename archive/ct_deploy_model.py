"""Deploy the fine-tuned Cortex Training checkpoint to an OpenAI-compatible endpoint
and record it in CORTEX_TRAINING_DEMO.PUBLIC.CT_DEPLOYMENTS.

The deployment holds a GPU (and bills) until dropped:
    client.drop_model_deployment(DEPLOYMENT_ID)
"""
import subprocess
import sys
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "git+https://github.com/snowflakedb/cortex-training.git"], check=True)

from cortex_training import CortexTrainingClient  # noqa: E402
from snowflake.snowpark.context import get_active_session  # noqa: E402

JOB_ID = "e331375a-6025-484d-be84-6c9e1c191103"

client = CortexTrainingClient.from_pat(
    host="sfsenorthamerica-hol-mattmarzillo.snowflakecomputing.com",
    pat=Path(".ct_pat").read_text().strip(),
    database="CORTEX_TRAINING_DEMO", schema="PUBLIC", endpoint="cortex-training",
)
checkpoint_id = max(client.list_checkpoints(JOB_ID), key=lambda c: c["created_at"])["checkpoint_id"]

spec = {
    "deployment": {"class": "EVALUATION", "min_replicas": 1, "gpus_per_replica": 1, "gpu_type": "H200"},
    "source": {"type": "checkpoint", "job_id": JOB_ID, "checkpoint_id": checkpoint_id},
    "inference": {"max_seq_len": 4096},
}
deployment_id = client.create_model_deployment(spec)["deployment"]
print("deployment:", deployment_id)
ready = client.wait_for_model_deployment(deployment_id)
base_url = ready["base_url"]
print("base_url:", base_url)

session = get_active_session()
session.sql("""CREATE TABLE IF NOT EXISTS CORTEX_TRAINING_DEMO.PUBLIC.CT_DEPLOYMENTS (
    deployment_id STRING, base_url STRING, job_id STRING, checkpoint_id STRING,
    created_at TIMESTAMP_LTZ DEFAULT CURRENT_TIMESTAMP())""").collect()
session.sql(
    "INSERT INTO CORTEX_TRAINING_DEMO.PUBLIC.CT_DEPLOYMENTS (deployment_id, base_url, job_id, checkpoint_id) "
    "VALUES (?, ?, ?, ?)", params=[deployment_id, base_url, JOB_ID, checkpoint_id]).collect()
