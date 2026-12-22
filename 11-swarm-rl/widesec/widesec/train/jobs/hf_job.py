"""Submit a Wide SEC swarm RL run to HF Jobs: this repo and the s3 trainer as source, the index and tasks from a
bucket, outputs synced to a bucket. Everything runs inside one Job (see run.py).

    python widesec/train/jobs/hf_job.py --name widesec-team2-easy-smoke                      # prints the plan
    python widesec/train/jobs/hf_job.py --name widesec-team2-easy-smoke --submit

Defaults: Qwen/Qwen3.5-4B, board team of 2, easy training tasks, h200x2 (vLLM on GPU 0, trainer on GPU 1), data
public bucket AdithyaSK/widesec-data (index + training tasks) at /data, the
benchmark from this repo's bench/v1 in the private source volume, outputs to AdithyaSK/swarm-rl-runs under widesec/<name>/.
"""

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

WIDESEC = Path(__file__).resolve().parents[3]  # 11-swarm-rl/widesec
S3 = WIDESEC.parent / "s3"
SKIP = {".venv", ".venv-train", "runs", "__pycache__", ".pytest_cache", "data", "bench", "node_modules", "app"}
SUFFIXES = {".py", ".sh", ".txt", ".md", ".yaml", ".toml"}
BENCH = "bench/v1/tasks.jsonl"  # never in the public data bucket
IMAGE = "huggingface/trl@sha256:8433cde7eaf3b289f3daffdaefcab6bb71499ca1ff59dc5d05abba7a71603a58"  # the s3 runs' image


def source_files(root: Path):
    for path in root.rglob("*"):
        parts = path.relative_to(root).parts
        if path.is_file() and not any(p in SKIP for p in parts) and path.suffix in SUFFIXES:
            yield path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--name", required=True)
    ap.add_argument("--namespace", default="AdithyaSK")
    ap.add_argument("--data-bucket", default="AdithyaSK/widesec-data")
    ap.add_argument("--out-bucket", default="AdithyaSK/swarm-rl-runs")
    ap.add_argument("--flavor", default="h200x2")
    ap.add_argument("--timeout", default="8h")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--agents", type=int, default=2)
    ap.add_argument("--mode", default="team", choices=["team", "individual", "sft"])
    ap.add_argument("--split", default="train_easy")
    ap.add_argument("--updates", type=int, default=30)
    ap.add_argument("--teams-per-update", type=int, default=32)
    ap.add_argument("--concurrent-teams", type=int, default=48)
    ap.add_argument("--context", type=int, default=28672)
    ap.add_argument("--max-tool-calls", type=int, default=40)
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--eval-designs", default="team2")
    ap.add_argument("--eval-tiers", default="easy")
    ap.add_argument("--eval-seeds", type=int, default=3)
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--public-code", default="", help="upload the code (never the benchmark: bench/ is skipped) to "
                                                     "the public output bucket, and mount the private benchmark files "
                                                     "from this already uploaded private source volume path")
    ap.add_argument("--reuse-source", default="", help="mount an already uploaded source volume (its path in the "
                                                      "jobs-artifacts bucket) instead of uploading one: private storage "
                                                      "is full")
    ap.add_argument("--entry", choices=["train", "build", "gate"], default="train",
                    help="build: the CPU data build (widesec/build/build_entry.sh); extra args go to taskgen")
    a, extra = ap.parse_known_args()  # anything else (--prompt, --collab-weight, --ablate, ...) goes to run.py
    args = extra if a.entry in ("build", "gate") else [*extra, "--model", a.model, "--agents", str(a.agents), "--mode", a.mode, "--split", a.split,
            "--updates", str(a.updates), "--teams-per-update", str(a.teams_per_update),
            "--concurrent-teams", str(a.concurrent_teams), "--context", str(a.context),
            "--max-tool-calls", str(a.max_tool_calls), "--lr", str(a.lr), "--eval-designs", a.eval_designs,
            "--eval-tiers", a.eval_tiers, "--eval-seeds", str(a.eval_seeds)]
    script = {"build": "widesec/build/build_entry.sh", "gate": "widesec/build/gate_entry.sh"}.get(
        a.entry, "widesec/train/jobs/entrypoint.sh")
    command = ["bash", f"/src/widesec/{script}", a.name, *args]
    spec = {"image": IMAGE, "command": command, "namespace": a.namespace, "flavor": a.flavor, "timeout": a.timeout,
            "env": {"PYTHONUNBUFFERED": "1", "OUT_BUCKET": a.out_bucket}}
    files = [("widesec", p, WIDESEC) for p in source_files(WIDESEC)] + [("s3", p, S3) for p in source_files(S3)]
    files.append(("widesec", WIDESEC / BENCH, WIDESEC))  # the benchmark (with gold) rides in the private source volume
    for extra_file in ("bench/lh/tasks.jsonl", "bench/lh/tasks.holdout.json", "bench/lh/seen_train_ids.json"):
        if (WIDESEC / extra_file).exists():  # long-horizon eval (gold) and the continued-training filters, also private
            files.append(("widesec", WIDESEC / extra_file, WIDESEC))
    print(json.dumps({**spec, "source_files": len(files), "data": f"{a.data_bucket} -> /data (read-only)",
                      "outputs": f"{a.out_bucket}/widesec/{a.name}/"}, indent=2))
    if not a.submit:
        return
    from huggingface_hub import Volume, get_token, run_job, sync_job_volume

    token = os.environ.get("HF_TOKEN") or get_token()
    private_bench = None
    if a.public_code:
        import subprocess
        import time as _time

        stamp = _time.strftime("%Y%m%dT%H%M%S")
        with tempfile.TemporaryDirectory() as tmp:
            for top, src, root in files:
                rel = src.relative_to(root)
                if rel.parts and rel.parts[0] == "bench":
                    continue  # gold answers never go to the public bucket
                dst = Path(tmp) / top / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
            leaked = subprocess.run(["grep", "-rIlE", r"hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{20,}", tmp],
                                    capture_output=True, text=True).stdout.strip()
            if leaked:
                raise SystemExit(f"refusing to publish files that look like they hold a token: {leaked}")
            subprocess.run(["hf", "buckets", "sync", tmp, f"hf://buckets/{a.out_bucket}/code/{stamp}", "--format", "quiet"],
                           check=True)
        source = Volume(type="bucket", source=a.out_bucket, mount_path="/src", read_only=True, path=f"code/{stamp}")
        private_bench = Volume(type="bucket", source=f"{a.namespace}/jobs-artifacts", mount_path="/srcpriv",
                               read_only=True, path=a.public_code)
        print(f"code published to {a.out_bucket}/code/{stamp}; benchmark from private {a.public_code}")
    elif a.reuse_source:
        source = Volume(type="bucket", source=f"{a.namespace}/jobs-artifacts", mount_path="/src", read_only=True,
                        path=a.reuse_source)
    else:
      with tempfile.TemporaryDirectory() as tmp:
        for top, src, root in files:
            dst = Path(tmp) / top / src.relative_to(root)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        source = sync_job_volume(tmp, "/src", namespace=a.namespace)
    volumes = [source, Volume(type="bucket", source=a.data_bucket, mount_path="/data", read_only=True)]
    if private_bench is not None:
        volumes.append(private_bench)
    if "--eval-ckpts" in extra or "--init-from" in extra or "--follow" in extra:  # earlier runs' checkpoints
        volumes.append(Volume(type="bucket", source=a.out_bucket, mount_path="/runs", read_only=True))
    job = run_job(**spec, volumes=volumes, secrets={"HF_TOKEN": token})
    print(job.url)


if __name__ == "__main__":
    main()
