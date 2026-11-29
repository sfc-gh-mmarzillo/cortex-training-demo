"""Safety net: cancel every running Cortex Training job and drop every live model deployment
in the configured database/schema. Safe to run any time; nothing here deletes data."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "src"))
from common import DB_SCHEMA, training_client  # noqa: E402

ct = training_client()
released = 0
for status in ("pending", "running"):
    for job in ct.list_jobs(status=status):
        print(f"cancel job {job['job_id']} ({status})")
        ct.cancel_job(job["job_id"])
        released += 1

deps = ct.list_model_deployments()
for d in deps if isinstance(deps, list) else deps.get("deployments", []):
    if d.get("status") not in ("DROPPED", "DROPPING", "TERMINATED"):
        print(f"drop deployment {d['deployment']} ({d.get('status')})")
        ct.drop_model_deployment(d["deployment"])
        released += 1
print(f"{DB_SCHEMA}: released {released} GPU holder(s)")
