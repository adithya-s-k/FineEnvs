"""Submit an external-benchmark eval plan as an HF Job under AdithyaSK (see run.py for the plan format).

    python -m widesec.ext.jobs.launch --name bcp-repro --plan plan.json            # prints the job spec
    python -m widesec.ext.jobs.launch --name bcp-repro --plan plan.json --submit

The code (never bench/) goes to the public runs bucket like widesec/train/jobs/hf_job.py --public-code; outputs go to
AdithyaSK/swarm-rl-runs/widesec-ext/<name>/ (what may leave the Job is decided by run.publish). Secrets: HF_TOKEN (HF_TOKEN_INFERENCE_JOBS from the
workspace .env) and the API keys the plan's models and judges need, read from that .env only.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

WIDESEC = Path(__file__).resolve().parents[3]
DOTENV = WIDESEC.parents[3] / ".env"  # the workspace .env (FineEnvs-workspace/.env)
IMAGE = "huggingface/trl@sha256:8433cde7eaf3b289f3daffdaefcab6bb71499ca1ff59dc5d05abba7a71603a58"
SKIP = {".venv", ".venv-train", "runs", "__pycache__", ".pytest_cache", "data", "bench", "node_modules", "app"}
SUFFIXES = {".py", ".sh", ".txt", ".md", ".yaml", ".toml", ".json"}


def dotenv(path: Path) -> dict:
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def keys_for(plan: dict) -> set[str]:
    from ..models import MODELS  # widesec.ext.models: the shared registry plus the ext variants

    need = set()  # evals are offline: a key ships only when a plan's model or judge needs one (WIDESEC_API_JUDGE=1)
    if os.environ.get("WIDESEC_API_JUDGE") == "1":
        need.add("OPENAI_API_KEY")
    for e in plan["evals"]:
        for m in e.get("models", []):
            name = m.partition("@")[0]
            spec = MODELS.get(name)
            if spec is not None and spec.api_key_env and spec.api_key_env != "HF_TOKEN":
                need.add(spec.api_key_env)
            if spec is not None and spec.provider == "anthropic":
                need.add(spec.api_key_env or "ANTHROPIC_API_KEY")
        for k in ("SERPER_API_KEY", "TAVILY_API_KEY", "JINA_API_KEY"):
            if e["bench"] in ("widesearch", "finsearchcomp"):
                need.add(k)
    return need


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--flavor", default="", help="default: cpu-upgrade, or h200xN for N policies")
    ap.add_argument("--timeout", default="8h")
    ap.add_argument("--namespace", default="AdithyaSK")
    ap.add_argument("--code-bucket", default="AdithyaSK/swarm-rl-runs")
    ap.add_argument("--private-bench", default="tmpihk310v1-f4a713fe",
                    help="private source volume (jobs-artifacts path) holding widesec/bench (v1, lh: gold answers)")
    ap.add_argument("--submit", action="store_true")
    a = ap.parse_args()
    plan = json.loads(Path(a.plan).read_text())
    n = sum((v.get("replicas", 1) if isinstance(v, dict) else 1) for v in (plan.get("policies") or {}).values()) \
        + (1 if any(e["bench"] in ("qampari", "trqa") for e in plan["evals"]) else 0)  # vLLM replicas + the tool GPU
    gpus = next(g for g in (1, 2, 4, 8) if g >= n) if n else 0  # flavors come in 1, 2, 4 or 8 GPUs
    flavor = a.flavor or ("cpu-upgrade" if n == 0 else ("h200" if gpus == 1 else f"h200x{gpus}"))
    env = dotenv(DOTENV)
    token = env.get("HF_TOKEN_INFERENCE_JOBS") or os.environ.get("HF_TOKEN")
    secrets = {"HF_TOKEN": token}
    for k in sorted(keys_for(plan)):
        if env.get(k):
            secrets[k] = env[k]
    stamp = time.strftime("%Y%m%dT%H%M%S")
    spec = {"image": IMAGE, "command": ["bash", "/src/widesec/widesec/ext/jobs/entry.sh", a.name, "/src/widesec/plan.json"],
            "namespace": a.namespace, "flavor": flavor, "timeout": a.timeout,
            "env": {"PYTHONUNBUFFERED": "1", "OUT_BUCKET": a.code_bucket}}
    print(json.dumps({**spec, "secrets": sorted(secrets), "code": f"{a.code_bucket}/code/ext-{stamp}",
                      "outputs": f"{a.code_bucket}/widesec-ext/{a.name}/ (public: scores; encrypted BrowseComp-Plus runs)"}, indent=2))
    if not a.submit:
        return
    from huggingface_hub import Volume, run_job

    os.environ["HF_TOKEN"] = token
    with tempfile.TemporaryDirectory() as tmp:
        for p in WIDESEC.rglob("*"):
            rel = p.relative_to(WIDESEC)
            if p.is_file() and p.suffix in SUFFIXES and not any(x in SKIP for x in rel.parts):
                dst = Path(tmp) / "widesec" / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, dst)
        shutil.copyfile(a.plan, Path(tmp) / "widesec" / "plan.json")
        leaked = subprocess.run(["grep", "-rIlE", r"hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{20,}", tmp],
                                capture_output=True, text=True).stdout.strip()
        if leaked:
            raise SystemExit(f"refusing to publish files that look like they hold a token: {leaked}")
        subprocess.run(["hf", "buckets", "sync", tmp, f"hf://buckets/{a.code_bucket}/code/ext-{stamp}", "--format", "quiet"],
                       check=True, env={**os.environ, "HF_TOKEN": token})
    volumes = [Volume(type="bucket", source=a.code_bucket, mount_path="/src", read_only=True, path=f"code/ext-{stamp}")]
    if any(e["bench"] == "widesec" for e in plan["evals"]):  # Wide SEC: index (public data bucket), private tasks
        volumes.append(Volume(type="bucket", source=f"{a.namespace}/widesec-data", mount_path="/data", read_only=True))
        volumes.append(Volume(type="bucket", source=f"{a.namespace}/jobs-artifacts", mount_path="/srcpriv",
                              read_only=True, path=a.private_bench))
    if any(str(v.get("path") if isinstance(v, dict) else v).startswith("/runs") for v in (plan.get("policies") or {}).values()):
        volumes.append(Volume(type="bucket", source=a.code_bucket, mount_path="/runs", read_only=True))
    job = run_job(**spec, volumes=volumes, secrets=secrets, token=token)
    print(job.url)


if __name__ == "__main__":
    main()
