"""Shared config, clients and helpers for the Cortex Training demo scripts.

Every src/NN_*.py script starts with:
    from common import *   (after putting src/ on sys.path)
Settings come from config.toml at the workspace root (copy config.example.toml).
"""
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path.cwd() if (Path.cwd() / "config.toml").exists() else Path(__file__).resolve().parent.parent
CFG = tomllib.loads((ROOT / "config.toml").read_text())
SF = CFG["snowflake"]
HOST = SF["host"]
DB_SCHEMA = f'{SF["database"]}.{SF["schema"]}'
GATEWAY = f"https://{HOST}/api/v2/aigateways/snowflake"

# Prompt used for every model, tuned or not, so results are comparable.
INSTRUCTION = ("Extract a JSON summary of the following document with keys: doc_type, industry, "
               "severity (low|medium|high|critical), people (list), organizations (list), "
               "products (list), summary (one sentence).\n\nDocument:\n")


def pip_install(*packages: str):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *packages], check=True)


def load_pat() -> str:
    path = ROOT / SF.get("pat_file", ".ct_pat")
    if not path.exists():
        raise RuntimeError(f"PAT file not found: {path}. Create a PAT and save it there (see README).")
    return path.read_text().strip()


def session():
    from snowflake.snowpark.context import get_active_session
    s = get_active_session()
    s.sql(f"USE SCHEMA {DB_SCHEMA}").collect()
    return s


def training_client():
    pip_install("git+https://github.com/snowflakedb/cortex-training.git")
    from cortex_training import CortexTrainingClient
    return CortexTrainingClient.from_pat(host=HOST, pat=load_pat(), database=SF["database"],
                                         schema=SF["schema"], endpoint="cortex-training")


def parse_json(text: str):
    """Parse model output as JSON, tolerating code fences and <think> blocks."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    for candidate in (text, (re.search(r"\{.*\}", text, re.S) or [None])[0]):
        if candidate:
            try:
                return json.loads(candidate)
            except ValueError:
                pass
    # Small models sometimes loop inside "summary" and hit the token cap:
    # keep its first sentence and close the object.
    m = re.search(r'^(.*"summary"\s*:\s*")(.*?[.!?])', text, re.S)
    if m:
        try:
            return json.loads(m.group(1) + m.group(2).replace('"', "'") + '"}')
        except ValueError:
            pass
    return None


def insert_rows(s, table: str, rows: list[dict], json_cols=()):
    """Bulk insert dicts with bind parameters; json_cols are stored as VARIANT."""
    if not rows:
        return
    cols = list(rows[0].keys())
    select = ", ".join(f"PARSE_JSON(${i + 1})" if c in json_cols else f"${i + 1}" for i, c in enumerate(cols))
    for start in range(0, len(rows), 200):
        chunk = rows[start:start + 200]
        values = ", ".join("(" + ", ".join("?" for _ in cols) + ")" for _ in chunk)
        params = [json.dumps(r[c]) if c in json_cols else r[c] for r in chunk for c in cols]
        s.sql(f"INSERT INTO {DB_SCHEMA}.{table} ({', '.join(cols)}) SELECT {select} FROM VALUES {values}",
              params=params).collect()
