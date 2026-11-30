#!/usr/bin/env bash
# The released DesignWorld-35B-SFT recipe: full fine-tuning of Qwen/Qwen3.6-35B-A3B, full context (262k tokens, up to
# 200 screenshots kept), in two stages. A starting script: it records the settings of the released run; it was not
# re-run end to end from this file for the release.
#
#   stage 1   Qwen/Qwen3.6-35B-A3B -> 400 steps on a small sample (100 traces per editor), 1 node x 8 GPUs (FSDP2)
#   stage 2   stage 1's checkpoint-400 -> 1,012 steps on the rest of the data, 2 nodes x 8 GPUs (HSDP)
#   export    the last checkpoint (fp32) -> a bf16 Hugging Face folder (export_hf.py), as published
#
# Both stages: lr 1e-5, cosine, grad-accum 1 (one full-context window per GPU per step), image window 200,150,
# --windows-per-row 0 (every window of a trace), MLP tiles of 16384 tokens. The released run used B200 nodes (8 x 180 GB).
#
#   DATA=<local copy of perpetual-research/designworld-sft>  bash sft_full.sh stage1
#   DATA=... INIT=runs/stage1/checkpoint-400  NNODES=2 NODE_RANK=<0|1> MASTER_ADDR=<node 0> bash sft_full.sh stage2
#   bash sft_full.sh export runs/stage2/checkpoint-1012 runs/DesignWorld-35B-SFT
#
# DATA is the dataset downloaded to fast local disk (hf download perpetual-research/designworld-sft --repo-type dataset
# --local-dir $DATA): random reads of a network filesystem starve the GPUs. STAGE1_IDS / STAGE2_IDS name a training
# view inside DATA (a folder with train.jsonl / eval.jsonl of trace_id, config, shard, row) to train on exactly those
# traces; without one, a stage trains on every trace of every config (--mix all).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
STAGE=${1:?stage1 | stage2 | export}
OUT=${OUT:-runs}
COMMON=(--data "${DATA:-/data}" --data-source mount --mix "${MIX:-all}" --eval-windows 1
        --image-window 200,150 --max-tokens 262144 --windows-per-row 0 --step-log
        --lr 1e-5 --grad-accum 1 --tile-mlp 16384 --fsdp --full-ft
        --hours 70 --save-minutes 100000 --workers 4 --prefetch 6)

cd "$HERE"
case "$STAGE" in
  stage1)
    torchrun --standalone --nproc_per_node 8 train.py --model "${MODEL:-Qwen/Qwen3.6-35B-A3B}" \
      --output "$OUT/stage1" --max-steps 400 --save-steps 50 ${STAGE1_IDS:+--ids "$STAGE1_IDS"} "${COMMON[@]}" ${EXTRA:-}
    ;;
  stage2)
    : "${INIT:?INIT=<stage 1 checkpoint-400, exported to bf16 with export_hf.py>}"
    torchrun --nnodes "${NNODES:-2}" --node_rank "${NODE_RANK:-0}" --nproc_per_node 8 \
      --rdzv_backend c10d --rdzv_endpoint "${MASTER_ADDR:-127.0.0.1}:${MASTER_PORT:-29500}" --rdzv_id designworld-sft \
      train.py --model "$INIT" --output "$OUT/stage2" --max-steps 1012 --save-steps 100 --hsdp \
      ${STAGE2_IDS:+--ids "$STAGE2_IDS"} "${COMMON[@]}" ${EXTRA:-}
    ;;
  export)
    python export_hf.py "${2:?checkpoint dir}" "${3:?output dir}" --base "${BASE:-Qwen/Qwen3.6-35B-A3B}"
    ;;
  *) echo "unknown stage $STAGE (stage1 | stage2 | export)"; exit 2 ;;
esac
