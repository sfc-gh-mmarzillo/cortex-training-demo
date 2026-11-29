"""Step 2: fine-tune an open-weights model with Cortex Training (supervised fine-tuning).

The training loop runs here, in the Workspace (client side): load data, tokenize, batch.
Cortex Training runs the GPU work remotely (forward/backward passes, optimizer steps)
and stores checkpoints. Output: a weights-only checkpoint recorded in CT_CHECKPOINTS.
"""
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "src"))
from common import CFG, DB_SCHEMA, INSTRUCTION, insert_rows, pip_install, session, training_client  # noqa: E402

pip_install("transformers", "git+https://github.com/snowflakedb/cortex-training.git")
from cortex_training import SubJobConfig, build_forward_backward_kwargs, serialize_forward_backward_args  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

T = CFG["training"]
MODEL, MAX_SEQ_LEN, LR, MAX_STEPS = T["base_model"], T["max_seq_len"], T["learning_rate"], T["max_steps"]

s = session()
s.sql("""CREATE TABLE IF NOT EXISTS CT_CHECKPOINTS (
    job_id STRING, checkpoint_id STRING, base_model STRING, steps INT, final_loss FLOAT,
    loss_curve VARIANT, train_seconds FLOAT, created_at TIMESTAMP_LTZ DEFAULT CURRENT_TIMESTAMP())""").collect()

train = [(r["PROMPT"], r["COMPLETION"]) for r in s.sql(
    "SELECT prompt, completion FROM SFT_TRAINING_DATA WHERE split = 'train' AND completion IS NOT NULL").collect()]
print(f"training examples: {len(train)}; using {min(MAX_STEPS, len(train))} steps")
assert all(p.startswith(INSTRUCTION[:40]) for p, _ in train[:5]), "prompt format changed; keep it identical"

tok = AutoTokenizer.from_pretrained(MODEL)


def encode(prompt: str, completion: str) -> dict:
    """Tokenize one example; loss is computed on the completion tokens only."""
    chat = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    p_ids = tok(chat, add_special_tokens=False)["input_ids"]
    c_ids = tok(completion + tok.eos_token, add_special_tokens=False)["input_ids"]
    ids = (p_ids + c_ids)[:MAX_SEQ_LEN]
    labels = ([-100] * len(p_ids) + c_ids)[:MAX_SEQ_LEN]
    return {"input_ids": [ids], "labels": [labels], "position_ids": [list(range(len(ids)))]}


client = training_client()
job_id = client.create_job(sub_jobs=[SubJobConfig.training_job(
    model_name=MODEL, optimizer={"type": "adamw", "lr": LR}, max_seq_len=MAX_SEQ_LEN,
    train_batch_size=1, n_gpus=1, dtype="bfloat16", seed=42)])
print("training job:", job_id)

losses, start = [], time.perf_counter()
try:
    client.wait_for_job(job_id)
    random.seed(42)
    random.shuffle(train)
    for step, (prompt, completion) in enumerate(train[:MAX_STEPS], start=1):
        kwargs = build_forward_backward_kwargs(encode(prompt, completion))
        fb = client.poll_request(job_id, client.forward_backward(job_id, serialize_forward_backward_args(kwargs=kwargs)))
        client.poll_request(job_id, client.step(job_id, learning_rate=LR))
        losses.append(round(fb["avg_loss"], 4))
        if step == 1 or step % 20 == 0:
            print(f"step {step:4d}  loss {fb['avg_loss']:.4f}")

    saved = client.poll_request(job_id, client.save(job_id, checkpoint_type="weights-only")) or {}
    # The save response doesn't always carry the ID; fall back to the newest listed checkpoint.
    checkpoint_id = saved.get("checkpoint_id") or max(
        client.list_checkpoints(job_id), key=lambda c: c["created_at"])["checkpoint_id"]
    print("checkpoint:", checkpoint_id)
finally:
    client.cancel_job(job_id)  # always release the training GPU

final_loss = sum(losses[-20:]) / max(1, len(losses[-20:]))
insert_rows(s, "CT_CHECKPOINTS", [{
    "job_id": job_id, "checkpoint_id": checkpoint_id, "base_model": MODEL, "steps": len(losses),
    "final_loss": final_loss, "loss_curve": losses, "train_seconds": time.perf_counter() - start}],
    json_cols={"loss_curve"})
print(f"done: first loss {losses[0]:.3f} -> last-20 avg {final_loss:.3f}")
