#!/bin/bash
# The training venv on the cluster: s3's TRL commit (TeamTrainer hooks) and vLLM 0.25.1, with the Transformers
# commit and flash-linear-attention that FineProof validated for Qwen3.5, plus OpenEnv for the env client.
set -euo pipefail
source /fsx/$USER/projects/FineEnvs-workspace/env-gpu.sh
W=$WS/widesec
cd $W
uv venv --python 3.12 .venv-train
source .venv-train/bin/activate
uv pip install "vllm==0.25.1" \
  "transformers @ git+https://github.com/huggingface/transformers.git@d6c1e71bd717bf092f8293f0c3c9bd4a5ac5401a" \
  datasets accelerate "flash-linear-attention==0.6.0" "kernels>=0.17,<0.18" "trackio==0.45.0" \
  "huggingface_hub>=1.29.0" aiohttp httpx "numpy>=2.2,<2.4" pytest pyarrow "openenv>=0.7" "fastmcp>=3,<4" uvicorn \
  openai anthropic "websockets>=15,<16"
uv pip install "trl @ git+https://github.com/huggingface/trl.git@8e31454ea3edeb34d0bd5eea9854d9d35642afae"
python - <<'PY'
from importlib.metadata import version
for n in ("trl", "transformers", "vllm", "torch", "openenv", "fla" if False else "flash-linear-attention"):
    try:
        print(n, version(n))
    except Exception as e:
        print(n, "?", e)
PY
echo INSTALL_DONE
