#!/bin/bash
# HF Job entry for harbor/train_swarm.py: the OpenEnv-only trainer's learner, Harbor swarm rollouts.
# Mounts: /src (widesec/ with harbor/ inside, s3/), /data (Wide SEC index + training tasks). vLLM on GPU 0, the trainer
# on GPU 1, one HF Sandbox per team for the verifier. Args after the job name go to widesec.train.train's main().
set -euo pipefail
NAME=$1; shift
OUT=/workspace/out/$NAME
MODEL=${MODEL:-Qwen/Qwen3.5-4B}
mkdir -p "$OUT" /workspace/tasks /workspace/index
cp -r /src/widesec /workspace/widesec
cp -r /src/s3 /workspace/s3     # widesec.train.train finds the s3 trainer next to widesec/
cd /workspace/widesec/harbor
bash jobs/install.sh 2>&1 | tee "$OUT/install.log" | tail -15
export PATH="$PWD/.venv/bin:$PATH"

# fail fast: the adapter and the old learner import with this stack (before the index copy and vLLM)
PYTHONPATH=/workspace/s3 python -c "import train_swarm; print('train_swarm imports ok')"
t0=$(date +%s); cp /data/index/widesec.sqlite /workspace/index/; echo "index copied in $(( $(date +%s) - t0 ))s"
# the old run's split: tiers easy and medium of train.jsonl, in file order (widesec/train/jobs/run.py --train-tiers)
python - <<'PY'
import json
with open("/workspace/tasks/train_easy_medium.jsonl", "w") as f:
    for line in open("/data/tasks/train.jsonl"):
        if json.loads(line).get("tier") in ("easy", "medium"):
            f.write(line)
PY
PYTHONPATH=/workspace/widesec python make_tasks.py \
  --tasks /workspace/tasks/train_easy_medium.jsonl --out /workspace/tasks/harbor

dest="hf://buckets/${OUT_BUCKET}/harbor-swarm/$NAME"
sync_outputs() { hf buckets sync "$OUT" "$dest" --exclude "*.lock" --exclude "checkpoint-*/*" --format quiet; }
(while sleep "${SYNC_EVERY_SEC:-300}"; do sync_outputs || true; done) &
syncer=$!
trap 'sync_outputs || true; exit 143' TERM

CUDA_VISIBLE_DEVICES=0 VLLM_SERVER_DEV_MODE=1 vllm serve "$MODEL" --host 127.0.0.1 --port 8000 \
  --max-model-len 40960 --max-num-seqs 256 --enable-prefix-caching --dtype bfloat16 --gpu-memory-utilization 0.85 \
  --logprobs-mode processed_logprobs --weight-transfer-config '{"backend":"nccl"}' \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 > "$OUT/vllm.log" 2>&1 &
vllm_pid=$!
up() { python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/v1/models', timeout=5)" 2>/dev/null; }
for i in $(seq 1 180); do up && break; kill -0 $vllm_pid 2>/dev/null || break; sleep 5; done
up || { tail -40 "$OUT/vllm.log"; sync_outputs || true; exit 1; }
echo "vLLM up"

status=0
CUDA_VISIBLE_DEVICES=1 WIDESEC_DB=/workspace/index/widesec.sqlite \
  SWARM_TASKS=/workspace/tasks/harbor SWARM_SANDBOX=${SWARM_SANDBOX:-hf-sandbox} SWARM_SERVED_NAME="$MODEL" \
  python train_swarm.py --model "$MODEL" --env-url http://unused \
  --vllm-url http://127.0.0.1:8000 --split train_easy_medium --tasks /workspace/tasks/train_easy_medium.jsonl \
  --output "$OUT/train" --report-to none "$@" > "$OUT/train.log" 2>&1 &
train_pid=$!
# vLLM can hang after a weight sync (requests running, no tokens): fail the job instead of idling on GPUs
python jobs/vllm_watchdog.py --pid $train_pid --stall-min "${STALL_MIN:-10}" >> "$OUT/train.log" 2>&1 &
watchdog=$!
wait $train_pid || status=$?
kill $watchdog 2>/dev/null || true
grep -q "vLLM stalled" "$OUT/train.log" && { echo "stopped: vLLM stalled (see train.log)"; status=3; }
tail -30 "$OUT/train.log"
kill $vllm_pid $syncer 2>/dev/null || true
for attempt in 1 2 3; do sync_outputs && break; sleep 20; done
exit $status
