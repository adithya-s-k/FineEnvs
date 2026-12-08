# Source on the cluster: paths and a uv command with the build dependencies.
source /fsx/$USER/projects/FineEnvs-workspace/env.sh
export W=/fsx/$USER/projects/FineEnvs-workspace/widesec
export D=$W/data
export PYTHONPATH=$W/code
PY="uv run --no-project --python 3.12 --with pyarrow --with pandas --with httpx --with numpy --with openai --with anthropic python"
