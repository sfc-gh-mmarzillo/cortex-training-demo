"""List and release everything holding Cortex Training GPUs in CORTEX_TRAINING_DEMO.PUBLIC."""
import subprocess
import sys
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "git+https://github.com/snowflakedb/cortex-training.git"], check=True)

from cortex_training import CortexTrainingClient  # noqa: E402

client = CortexTrainingClient.from_pat(
    host="sfsenorthamerica-hol-mattmarzillo.snowflakecomputing.com",
    pat=Path(".ct_pat").read_text().strip(),
    database="CORTEX_TRAINING_DEMO", schema="PUBLIC", endpoint="cortex-training",
)

for status in ("pending", "running"):
    for job in client.list_jobs(status=status):
        print(f"cancelling {status} job {job['job_id']} created {job['created_at']}",
              [s.get("model_name") for s in job.get("sub_jobs", [])])
        client.cancel_job(job["job_id"])

deployments = client.list_model_deployments()
print("deployments:", deployments)
for d in deployments if isinstance(deployments, list) else deployments.get("deployments", []):
    dep_id = d.get("deployment_id") or d.get("id") or d.get("deployment")
    status = d.get("status")
    if dep_id and status not in ("DROPPED", "TERMINATED", "DROPPING"):
        print(f"dropping deployment {dep_id} ({status})")
        client.drop_model_deployment(dep_id)
