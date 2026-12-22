#!/usr/bin/env bash
# The training venv in the Job (same pins as scripts/install_train.sh on the cluster): s3's TRL commit (TeamTrainer
# hooks), vLLM 0.25.1, the Transformers commit and flash-linear-attention validated for Qwen3.5, Triton >= 3.7.1
# (older Triton gives wrong gradients on Hopper and TRL refuses it), and OpenEnv for the env server and client.
set -euo pipefail
uv pip install "vllm==0.25.1" \
  "transformers @ git+https://github.com/huggingface/transformers.git@d6c1e71bd717bf092f8293f0c3c9bd4a5ac5401a" \
  datasets accelerate "flash-linear-attention==0.6.0" "kernels>=0.17,<0.18" "trackio==0.45.0" \
  "huggingface_hub[cli]>=1.29.0" aiohttp httpx "numpy>=2.2,<2.4" pytest pyarrow "openenv>=0.7" "fastmcp>=3,<4" \
  uvicorn openai anthropic "websockets>=15,<16"
uv pip install "trl @ git+https://github.com/huggingface/trl.git@8e31454ea3edeb34d0bd5eea9854d9d35642afae"
uv pip install "triton>=3.7.1"
python - <<'PY'
from importlib.metadata import version
for n in ("trl", "transformers", "vllm", "torch", "triton", "openenv", "flash-linear-attention"):
    try:
        print(n, version(n))
    except Exception as e:  # noqa: BLE001
        print(n, "?", e)
PY
python -m pytest -q tests openenv/tests 2>&1 | tail -3
