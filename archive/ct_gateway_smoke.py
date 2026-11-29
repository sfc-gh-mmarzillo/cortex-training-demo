"""Smoke test: call each benchmark model through Cortex AI Gateway."""
import subprocess
import sys
import time
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "openai", "anthropic"], check=True)

import anthropic  # noqa: E402
from openai import OpenAI  # noqa: E402

# Same account as DESCRIBE AI GATEWAY's base_url; hyphenated host matches the egress rule.
GATEWAY = "https://sfsenorthamerica-hol-mattmarzillo.snowflakecomputing.com/api/v2/aigateways/snowflake"
token = Path(".ct_pat").read_text().strip()
PROMPT = "Reply with exactly: OK"

oai = OpenAI(api_key=token, base_url=f"{GATEWAY}/v1")
for model in ("openai-gpt-5", "openai-gpt-5-mini", "openai-gpt-5-nano", "openai-gpt-oss-120b",
              "mistral-large2", "deepseek-r1", "snowflake-arctic", "llama3.1-8b"):
    t = time.perf_counter()
    try:
        r = oai.chat.completions.create(model=model, messages=[{"role": "user", "content": PROMPT}])
        print(f"{model}: {r.choices[0].message.content!r} ({time.perf_counter() - t:.2f}s)")
    except Exception as e:  # noqa: BLE001
        print(f"{model}: ERROR {str(e)[:120]}")

# The gateway expects a Bearer token, not the SDK's default x-api-key header.
claude = anthropic.Anthropic(
    api_key="not-used", base_url=GATEWAY,
    default_headers={"Authorization": f"Bearer {token}"},
)
for model in ("claude-sonnet-4-6", "claude-haiku-4-5"):
    t = time.perf_counter()
    try:
        r = claude.messages.create(model=model, max_tokens=16,
                                   messages=[{"role": "user", "content": PROMPT}])
        print(f"{model}: {r.content[0].text!r} ({time.perf_counter() - t:.2f}s)")
    except Exception as e:  # noqa: BLE001
        print(f"{model}: ERROR {str(e)[:120]}")
