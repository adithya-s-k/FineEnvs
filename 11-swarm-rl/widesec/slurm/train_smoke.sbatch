#!/bin/bash
# Training smoke: OpenEnv server (CPU) + vLLM with NCCL weight transfer (GPU 0) + TRL trainer (GPU 1), Qwen3.5-2B,
# tiny teams and budgets, 2 updates. Proves the loop end to end; not a real run.
#SBATCH -J widesec-train-smoke
#SBATCH -p hopper-prod
#SBATCH --gres=gpu:2
#SBATCH -c 24
#SBATCH --mem=200G
#SBATCH -t 3:00:00
#SBATCH -o /fsx/%u/projects/FineEnvs-workspace/widesec/logs/train-smoke-%j.log
source /fsx/$USER/projects/FineEnvs-workspace/env-gpu.sh
W=$WS/widesec
D=$W/data
OUT=$W/runs/${RUN:-train-smoke}
mkdir -p $OUT
source $W/.venv-train/bin/activate
export PYTHONPATH=$W/code:$W/code/openenv:$W/s3
MODEL=${MODEL:-Qwen/Qwen3.5-2B}
# env server
WIDESEC_DB=$D/index/widesec.sqlite WIDESEC_TASKS_DIR=$D/tasks WIDESEC_TEAM_TIMEOUT_S=1800 MAX_CONCURRENT_ENVS=512 \
  python -m uvicorn widesec_openenv.server:app --host 127.0.0.1 --port 8100 --log-level warning > $OUT/env.log 2>&1 &
# vLLM with weight transfer
CUDA_VISIBLE_DEVICES=0 VLLM_SERVER_DEV_MODE=1 vllm serve $MODEL --host 127.0.0.1 --port 8200 --served-model-name $MODEL \
  --max-model-len ${MAXLEN:-32768} --max-num-seqs 256 --enable-prefix-caching --dtype bfloat16 --gpu-memory-utilization 0.85 --logprobs-mode processed_logprobs \
  --weight-transfer-config '{"backend":"nccl"}' --api-server-count 1 > $OUT/vllm.log 2>&1 &
for i in $(seq 1 180); do curl -sf http://127.0.0.1:8200/v1/models > /dev/null && curl -sf http://127.0.0.1:8100/health > /dev/null && break; sleep 10; done
echo "servers up"
CUDA_VISIBLE_DEVICES=1 python -m widesec.train.train --model $MODEL --env-url http://127.0.0.1:8100 \
  --vllm-url http://127.0.0.1:8200 --split ${SPLIT:-train} --tasks $D/tasks/${SPLIT:-train}.jsonl --agents ${AGENTS:-2} \
  --teams-per-update ${TEAMS:-8} --updates ${UPDATES:-2} --concurrent-teams ${TEAMS:-8} --max-tool-calls ${CALLS:-12} \
  --context ${CTX:-16384} --report-to none --output $OUT --save-steps 1000 2>&1 | tee $OUT/train.log
echo TRAIN_SMOKE_EXIT ${PIPESTATUS[0]}
