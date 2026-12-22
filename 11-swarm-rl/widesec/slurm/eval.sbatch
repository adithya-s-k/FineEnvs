#!/bin/bash
# Evals: MODELS, DESIGNS, SEEDS, TASKS, OUT, EPISODES (episodes in flight), TIERS (optional).
# Models served by our vLLM job get their URL from $W/run/vllm_host (4B on :8000, 2B on :8001).
#SBATCH -J widesec-eval
#SBATCH -p hopper-prod
#SBATCH -c 16
#SBATCH --mem=60G
#SBATCH -t 12:00:00
#SBATCH -o /fsx/%u/projects/FineEnvs-workspace/widesec/logs/eval-%j.log
source /fsx/$USER/projects/FineEnvs-workspace/widesec/code/scripts/cluster_env.sh
cd $W
TASKS=${TASKS:-$D/bench/v1/tasks.jsonl}
OUT=${OUT:-$W/runs/pilot}
H=$(cat $W/run/vllm_host 2>/dev/null)
for M in $MODELS; do
  EXTRA=""
  case $M in
    qwen3.5-4b) EXTRA="--base-url http://$H:8000/v1" ;;
    qwen3.5-2b) EXTRA="--base-url http://$H:8001/v1" ;;
  esac
  $PY -m widesec.evaluate --db $D/index/widesec.sqlite --tasks $TASKS --out $OUT/$M --models $M --designs $DESIGNS \
    --seeds ${SEEDS:-1} --episodes ${EPISODES:-12} --dotenv $WS/.env $EXTRA ${TIERS:+--tiers $TIERS} &
done
wait
for M in $MODELS; do $PY -c "from widesec.evaluate import summarize; from pathlib import Path; summarize(Path('$OUT/$M/results.jsonl'))"; done
echo EVAL_DONE
