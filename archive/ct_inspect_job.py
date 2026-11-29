"""Inspect a Cortex Training job and evaluate its latest checkpoint on holdout docs."""
import subprocess
import sys
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "git+https://github.com/snowflakedb/cortex-training.git", "transformers"], check=True)

from cortex_training import CortexTrainingClient, SubJobConfig  # noqa: E402
from snowflake.snowpark.context import get_active_session  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

JOB_ID = "e331375a-6025-484d-be84-6c9e1c191103"
MODEL = "Qwen/Qwen3-0.6B"
MAX_SEQ_LEN = 2048

client = CortexTrainingClient.from_pat(
    host="sfsenorthamerica-hol-mattmarzillo.snowflakecomputing.com",
    pat=Path(".ct_pat").read_text().strip(),
    database="CORTEX_TRAINING_DEMO", schema="PUBLIC", endpoint="cortex-training",
)
job = client.get_job(JOB_ID)
print("status:", job["status"], job.get("reason"))
checkpoint_id = max(client.list_checkpoints(JOB_ID), key=lambda c: c["created_at"])["checkpoint_id"]
print("checkpoint:", checkpoint_id)

holdout = get_active_session().sql("""
    SELECT prompt, completion FROM CORTEX_TRAINING_DEMO.PUBLIC.SFT_TRAINING_DATA
    WHERE split = 'holdout' AND completion IS NOT NULL ORDER BY doc_id LIMIT 3
""").collect()

tokenizer = AutoTokenizer.from_pretrained(MODEL)
prompts = [tokenizer.apply_chat_template(
    [{"role": "user", "content": r["PROMPT"]}],
    tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in holdout]

sampling_job_id = client.create_job(sub_jobs=[SubJobConfig.sampling_job(
    model_name=MODEL, max_seq_len=MAX_SEQ_LEN, n_gpus=1,
    source_checkpoint_info={"checkpoint_id": checkpoint_id, "source_job_id": JOB_ID},
)])
print("sampling job:", sampling_job_id)
try:
    client.wait_for_job(sampling_job_id)
    result = client.poll_request(sampling_job_id, client.generate(
        sampling_job_id, prompts=prompts,
        sampling_params={"max_tokens": 400, "temperature": 0.0},
    ))
    print("generate result:", result)
    for r in holdout:
        print("\nEXPECTED:", r["COMPLETION"][:400])
finally:
    client.cancel_job(sampling_job_id)  # release sampling GPUs
