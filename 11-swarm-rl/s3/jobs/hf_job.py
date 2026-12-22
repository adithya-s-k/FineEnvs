"""Submit an s3 run to HF Jobs, with this folder as source and a bucket for its outputs.

    python jobs/hf_job.py train --name s3-agg-team --mode team --bucket AdithyaSK/swarm-rl-runs            # prints the plan
    python jobs/hf_job.py train --name s3-agg-team --mode team --bucket AdithyaSK/swarm-rl-runs --submit
    python jobs/hf_job.py smoke --name s3-smoke --bucket AdithyaSK/swarm-rl-runs --submit                  # 2 small updates
    python jobs/hf_job.py eval  --name s3-agg-team-eval-50 --weights /outputs/s3-agg-team/weights/step-50 --step 50 \
        --bucket AdithyaSK/swarm-rl-runs --submit

Submitting a train Job again under the same --name resumes the run from its latest checkpoint in the bucket. The
bucket is mounted read-only at /outputs, so an eval Job can load another run's weight snapshots.
"""

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]  # 11-swarm-rl/s3
SKIP = {".venv", "runs", "__pycache__", ".pytest_cache"}
IMAGE = "huggingface/trl@sha256:8433cde7eaf3b289f3daffdaefcab6bb71499ca1ff59dc5d05abba7a71603a58"


def source_files():
    for path in PROJECT.rglob("*"):
        parts = path.relative_to(PROJECT).parts
        if path.is_file() and not any(p in SKIP for p in parts) and path.suffix in {".py", ".sh", ".txt", ".md"}:
            yield path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["train", "eval", "smoke"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--bucket", required=True, help="an existing owner/bucket")
    ap.add_argument("--flavor")
    ap.add_argument("--timeout")
    ap.add_argument("--mode", default="team", choices=["team", "individual", "sft"])
    ap.add_argument("--updates", type=int, default=200)
    ap.add_argument("--teams-per-update", type=int, default=256)
    ap.add_argument("--concurrent-teams", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-7)
    ap.add_argument("--snapshot-every", type=int, default=25)
    ap.add_argument("--trackio-space-id")
    ap.add_argument("--trackio-bucket")
    ap.add_argument("--weights")
    ap.add_argument("--step", type=int, default=0)
    ap.add_argument("--n", default="1,2,4,8,16")
    ap.add_argument("--episodes", type=int, default=192)
    ap.add_argument("--submit", action="store_true")
    a = ap.parse_args()
    namespace, _, bucket = a.bucket.partition("/")
    if not namespace or not bucket:
        ap.error("use owner/bucket for --bucket")
    if a.action == "eval":
        flavor, timeout = a.flavor or "h200", a.timeout or "6h"
        args = ["--weights", a.weights] if a.weights else []
        args += ["--step", str(a.step), "--n", a.n, "--episodes", str(a.episodes)]
    else:
        smoke = a.action == "smoke"
        flavor, timeout = a.flavor or "h200x4", a.timeout or ("2h" if smoke else "24h")
        args = ["--mode", a.mode, "--updates", str(2 if smoke else a.updates),
                "--teams-per-update", str(16 if smoke else a.teams_per_update),
                "--concurrent-teams", str(32 if smoke else a.concurrent_teams), "--lr", str(a.lr),
                "--save-steps", "1" if smoke else "10", "--snapshot-every", "1" if smoke else str(a.snapshot_every)]
        if a.trackio_space_id:
            args += ["--trackio-space-id", a.trackio_space_id]
        if a.trackio_bucket:
            args += ["--trackio-bucket", a.trackio_bucket]
    command = ["bash", "/s3-source/jobs/entrypoint.sh", "eval" if a.action == "eval" else "train", a.name, *args]
    spec = {"image": IMAGE, "command": command, "namespace": namespace, "flavor": flavor, "timeout": timeout,
            "name": a.name,
            "env": {"PYTHONUNBUFFERED": "1", "S3_OUTPUT_BUCKET": a.bucket}}
    files = sorted(source_files())
    print(json.dumps({**spec, "source_files": len(files)}, indent=2))
    if not a.submit:
        return
    from huggingface_hub import Volume, get_token, run_job, sync_job_volume

    token = os.environ.get("HF_TOKEN") or get_token()
    with tempfile.TemporaryDirectory() as tmp:
        for src in files:
            dst = Path(tmp) / src.relative_to(PROJECT)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        source = sync_job_volume(tmp, "/s3-source", namespace=namespace)
    job = run_job(**spec, volumes=[source, Volume(type="bucket", source=a.bucket, mount_path="/outputs",
                                                  read_only=True)], secrets={"HF_TOKEN": token})
    print(job.url)


if __name__ == "__main__":
    main()
