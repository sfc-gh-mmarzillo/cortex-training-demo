"""Cortex Training SFT demo: fine-tune Qwen/Qwen3-0.6B to extract JSON summaries
from synthetic unstructured documents in CORTEX_TRAINING_DEMO.PUBLIC.SFT_TRAINING_DATA.

Requires: Cortex Training enabled on the account, a service with CT_DEMO_EAI attached,
and a PAT in env var CT_PAT or in a file named .ct_pat next to this script.
"""
import os
import random
import subprocess
import sys
from pathlib import Path

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q",
     "git+https://github.com/snowflakedb/cortex-training.git", "transformers"],
    check=True,
)

from cortex_training import (  # noqa: E402
    CortexTrainingClient,
    SubJobConfig,
    build_forward_backward_kwargs,
    serialize_forward_backward_args,
)
from snowflake.snowpark.context import get_active_session  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

HOST = "sfsenorthamerica-hol-mattmarzillo.snowflakecomputing.com"
DATABASE, SCHEMA = "CORTEX_TRAINING_DEMO", "PUBLIC"
MODEL = "Qwen/Qwen3-0.6B"
MAX_SEQ_LEN = 2048
MAX_STEPS = 200  # keeps the demo short and cheap; raise for a real run
LR = 1e-5


def load_pat() -> str:
    pat = os.environ.get("CT_PAT")
    if not pat:
        pat_file = Path(__file__).with_name(".ct_pat") if "__file__" in globals() else Path(".ct_pat")
        pat = pat_file.read_text().strip() if pat_file.exists() else None
    if not pat:
        raise RuntimeError("No PAT found: set CT_PAT or create .ct_pat")
    return pat


# --- Data ---------------------------------------------------------------------
session = get_active_session()
rows = session.sql(f"""
    SELECT prompt, completion, split
    FROM {DATABASE}.{SCHEMA}.SFT_TRAINING_DATA
    WHERE completion IS NOT NULL
""").collect()
train = [(r["PROMPT"], r["COMPLETION"]) for r in rows if r["SPLIT"] == "train"]
holdout = [(r["PROMPT"], r["COMPLETION"]) for r in rows if r["SPLIT"] == "holdout"]
print(f"train={len(train)} holdout={len(holdout)}")

tokenizer = AutoTokenizer.from_pretrained(MODEL)


def chat_prompt(prompt: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def encode(prompt: str, completion: str):
    """Tokenize one example; loss is computed on completion tokens only."""
    p_ids = tokenizer(chat_prompt(prompt), add_special_tokens=False)["input_ids"]
    c_ids = tokenizer(completion + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    input_ids = (p_ids + c_ids)[:MAX_SEQ_LEN]
    labels = ([-100] * len(p_ids) + c_ids)[:MAX_SEQ_LEN]
    return {
        "input_ids": [input_ids],
        "labels": [labels],
        "position_ids": [list(range(len(input_ids)))],
    }


# --- Training -----------------------------------------------------------------
client = CortexTrainingClient.from_pat(
    host=HOST, pat=load_pat(), database=DATABASE, schema=SCHEMA, endpoint="cortex-training",
)

job_id = client.create_job(sub_jobs=[SubJobConfig.training_job(
    model_name=MODEL,
    optimizer={"type": "adamw", "lr": LR},
    max_seq_len=MAX_SEQ_LEN,
    train_batch_size=1,
    n_gpus=1,
    dtype="bfloat16",
    seed=42,
)])
print("training job:", job_id)
client.wait_for_job(job_id)

random.seed(42)
random.shuffle(train)
try:
    for step, (prompt, completion) in enumerate(train[:MAX_STEPS], start=1):
        kwargs = build_forward_backward_kwargs(encode(prompt, completion))
        fb = client.poll_request(job_id, client.forward_backward(
            job_id, serialize_forward_backward_args(kwargs=kwargs)))
        client.poll_request(job_id, client.step(job_id, learning_rate=LR))
        if step % 10 == 0 or step == 1:
            print(f"step {step:4d}  loss {fb['avg_loss']:.4f}")

    save_result = client.poll_request(job_id, client.save(job_id, checkpoint_type="weights-only"))
    # The save response doesn't always carry the ID; fall back to the newest listed checkpoint.
    checkpoint_id = (save_result or {}).get("checkpoint_id") or max(
        client.list_checkpoints(job_id), key=lambda c: c["created_at"])["checkpoint_id"]
    print("checkpoint:", checkpoint_id)
finally:
    client.cancel_job(job_id)  # release training GPUs

# --- Evaluate on holdout -----------------------------------------------------
sampling_job_id = client.create_job(sub_jobs=[SubJobConfig.sampling_job(
    model_name=MODEL,
    max_seq_len=MAX_SEQ_LEN,
    n_gpus=1,
    source_checkpoint_info={"checkpoint_id": checkpoint_id, "source_job_id": job_id},
)])
print("sampling job:", sampling_job_id)
try:
    client.wait_for_job(sampling_job_id)
    samples = holdout[:3]
    result = client.poll_request(sampling_job_id, client.generate(
        sampling_job_id,
        prompts=[chat_prompt(p) for p, _ in samples],
        sampling_params={"max_tokens": 400, "temperature": 0.0},
    ))
    print("generate result:", result)
    for _, expected in samples:
        print("EXPECTED:", expected[:300])
finally:
    client.cancel_job(sampling_job_id)  # release sampling GPUs
