"""Launch the Wide SEC Harbor-swarm jobs on HF Jobs.

    parity         CPU: replay recorded Wide SEC episodes through the old and new paths (../parity.py)
    train-widesec  GPU: the old learner (widesec.train.train) with Harbor team rollouts (../train_swarm.py)

The code goes to the runs bucket (`code/harbor-swarm-<stamp>`) and is mounted read-only at /src:
- `widesec/`: this project, with `harbor/` inside. Code only: no bench files, no task data, no trajectories.
- `s3/`: the trainer `widesec.train.train` builds on.

OpenEnv is installed in the job from `OPENENV_SPEC`, which defaults to the openenv/OpenEnv#1829 branch.

    python harbor/jobs/launch.py parity --name parity-1 -- '/runs/widesec/<run>/**/traj-dev/**/*.json'
    python harbor/jobs/launch.py train-widesec --name widesec-swarm-team3 --submit -- --agents 3 --mode team \\
        --design team3 --prompt rule_tips2 --updates 40 --teams-per-update 32 --concurrent-teams 48 ...
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HARBOR = Path(__file__).resolve().parents[1]  # 11-swarm-rl/widesec/harbor
WIDESEC = HARBOR.parent  # 11-swarm-rl/widesec
S3 = WIDESEC.parent / "s3"  # 11-swarm-rl/s3
SKIP = {"__pycache__", "viz", ".pytest_cache", "bench", "runs", "tasks", "out", "tests"}
TRAIN_IMAGE = "huggingface/trl@sha256:8433cde7eaf3b289f3daffdaefcab6bb71499ca1ff59dc5d05abba7a71603a58"  # s3 runs


def _copy_code(src: Path, dst: Path, roots: tuple[str, ...]) -> None:
    for root in roots:
        for p in (src / root).rglob("*"):
            r = p.relative_to(src)
            if p.is_file() and not any(x in SKIP for x in r.parts) and p.suffix in (".py", ".sh"):
                (dst / r).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, dst / r)
                if p.suffix == ".sh":
                    (dst / r).chmod(0o755)


def bundle(tmp: Path) -> None:
    _copy_code(WIDESEC, tmp / "widesec", ("widesec", "openenv/widesec_openenv", "harbor"))
    _copy_code(S3, tmp / "s3", (".",))
    leaked = subprocess.run(["grep", "-rIlE", r"hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{20,}|dtn_[A-Za-z0-9]{20,}",
                             str(tmp)], capture_output=True, text=True).stdout.strip()
    if leaked:
        raise SystemExit(f"refusing to publish files that look like they hold a token: {leaked}")


def main() -> None:
    argv = sys.argv[1:]
    rest: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, rest = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["parity", "train-widesec"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--flavor", default="")
    ap.add_argument("--timeout", default="")
    ap.add_argument("--shards", type=int, default=8)
    ap.add_argument("--namespace", default="AdithyaSK")
    ap.add_argument("--bucket", default="AdithyaSK/swarm-rl-runs")
    ap.add_argument("--data-bucket", default="AdithyaSK/widesec-data")
    ap.add_argument("--submit", action="store_true")
    a = ap.parse_args(argv)
    from huggingface_hub import get_token

    token = os.environ.get("HF_TOKEN") or get_token()
    if not token:
        raise SystemExit("set HF_TOKEN or log in with `hf auth login`")
    code = f"code/harbor-swarm-{time.strftime('%Y%m%dT%H%M%S')}"
    env = {"PYTHONUNBUFFERED": "1", "OUT_BUCKET": a.bucket}
    if os.environ.get("OPENENV_SPEC"):
        env["OPENENV_SPEC"] = os.environ["OPENENV_SPEC"]
    if a.kind == "parity":
        spec = {"image": "python:3.12", "command": ["bash", "/src/widesec/harbor/jobs/parity.sh", a.name, *rest],
                "flavor": a.flavor or "cpu-upgrade", "timeout": a.timeout or "4h", "env": {**env, "SHARDS": str(a.shards)}}
    else:
        spec = {"image": TRAIN_IMAGE, "command": ["bash", "/src/widesec/harbor/jobs/train_widesec.sh", a.name, *rest],
                "flavor": a.flavor or "h200x2", "timeout": a.timeout or "8h", "env": env}
    spec["namespace"] = a.namespace
    print(json.dumps({**spec, "code": f"{a.bucket}/{code}", "outputs": f"{a.bucket}/harbor-swarm/{a.name}"}, indent=2))
    if not a.submit:
        return
    from huggingface_hub import Volume, run_job

    with tempfile.TemporaryDirectory() as tmp:
        bundle(Path(tmp))
        subprocess.run(["hf", "buckets", "sync", tmp, f"hf://buckets/{a.bucket}/{code}", "--format", "quiet"],
                       check=True, env={**os.environ, "HF_TOKEN": token})
    volumes = [Volume(type="bucket", source=a.bucket, mount_path="/src", read_only=True, path=code),
               Volume(type="bucket", source=a.data_bucket, mount_path="/data", read_only=True),
               Volume(type="bucket", source=a.bucket, mount_path="/runs", read_only=True)]
    job = run_job(**spec, volumes=volumes, secrets={"HF_TOKEN": token}, token=token)
    print(job.url)


if __name__ == "__main__":
    main()
