#!/usr/bin/env bash
# Run from 11-swarm-rl/s3 in a Python 3.12 virtual environment.
# TRL is pinned to the main commit that carries the s3 example (huggingface/trl#8424) and its TeamTrainer hooks.
set -euo pipefail
TRL_COMMIT=8e31454ea3edeb34d0bd5eea9854d9d35642afae
python -m pip install -r requirements.txt
python -m pip install "trl @ git+https://github.com/huggingface/trl.git@${TRL_COMMIT}"
python - <<'PY'
from importlib.metadata import distribution
import json
versions = {}
for name in ("trl", "transformers", "vllm", "torch", "kernels", "trackio", "aiohttp"):
    d = distribution(name)
    source = json.loads(d.read_text("direct_url.json") or "{}")
    versions[name] = {"version": d.version, "commit": source.get("vcs_info", {}).get("commit_id")}
print(json.dumps(versions, indent=2))
PY
python -m pytest -q tests
