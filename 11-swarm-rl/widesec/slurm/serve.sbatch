#!/bin/bash
# vLLM servers for the cluster models: Qwen3.5-4B on GPU 0 (:8000) and Qwen3.5-2B on GPU 1 (:8001), thinking off per
# request. Writes the node name to $W/run/vllm_host so evals on other nodes can reach the servers.
#SBATCH -J widesec-vllm
#SBATCH -p hopper-prod
#SBATCH --gres=gpu:2
#SBATCH -c 24
#SBATCH --mem=200G
#SBATCH -t 24:00:00
#SBATCH -o /fsx/%u/projects/FineEnvs-workspace/widesec/logs/vllm-%j.log
source /fsx/$USER/projects/FineEnvs-workspace/env-gpu.sh
W=$WS/widesec
mkdir -p $W/run
hostname > $W/run/vllm_host
export PATH=$WS/.venv-vllm/bin:/usr/local/cuda-13.0/bin:$PATH CUDA_HOME=/usr/local/cuda-13.0
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ENGINE_READY_TIMEOUT_S=1800
serve() {  # gpu model port name
  CUDA_VISIBLE_DEVICES=$1 vllm serve $2 --served-model-name $2 --port $3 --host 0.0.0.0 \
    --max-model-len 40960 --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
    --enable-prefix-caching --gpu-memory-utilization 0.90 --limit-mm-per-prompt '{"image": 0, "video": 0}' \
    --api-server-count 2 > $W/logs/vllm-$4.log 2>&1 &
}
serve 0 Qwen/Qwen3.5-4B 8000 4b
serve 1 Qwen/Qwen3.5-2B 8001 2b
wait
