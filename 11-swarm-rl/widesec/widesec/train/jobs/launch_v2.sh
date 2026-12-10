#!/usr/bin/env zsh
# The v2 big runs (and their smoke): four swarm setups on the same v2 data, order and settings.
#   zsh widesec/train/jobs/launch_v2.sh smoke   # 3 updates each, checkpoints at 2 and 3
#   zsh widesec/train/jobs/launch_v2.sh full    # 150 updates each, checkpoints every 10
#   zsh widesec/train/jobs/launch_v2.sh smoke talk3 spawn   # only these setups
# Each run continues from its setup's final checkpoint of the v1 bigger runs (240 updates on v1 data); solo40, the
# latency-matched baseline, from its 140-update checkpoint (it had no bigger run).
set -e
mode=${1:?smoke or full}
cd "$(dirname $0)/../../.."
export HF_TOKEN=$(grep '^HF_TOKEN_INFERENCE_JOBS=' ../../../../.env | cut -d= -f2- | tr -d '"')
if [[ $mode == smoke ]]; then updates=3; save=2; tag=smoke-v2c; timeout=3h; else updates=150; save=10; tag=dv2; timeout=30h; fi
common=(--flavor h200x8 --timeout $timeout --public-code tmpihk310v1-f4a713fe
        --vllm-gpus 4 --trainer-gpus 4 --fold-at 0.8 --context 32768 --max-staleness 2
        --split train_v2 --teams-per-update 128 --group-size 8 --concurrent-teams 160
        --updates $updates --save-steps $save --in-job-evals none --lr 2e-6 --epsilon 0.2 --epsilon-high 0.28)
R=/runs/widesec
typeset -A setup
setup[talk3]="--design team3 --agents 3 --prompt protocol_tips2 --collab-weight 0.1 --loo-weight 0.5 --max-tool-calls 40 --row-slots 8 --eval-designs team3 --init-from $R/widesec-big-talk3/train/checkpoint-100"
setup[spawn]="--design spawn --agents 1 --prompt spawnrule_spawnplan_tips2 --critical-path-weight 0.3 --spawn-cost-weight 0.2 --alloc-weight 0.2 --loo-weight 0.5 --max-tool-calls 40 --eval-designs spawn --init-from $R/widesec-big-spawn-alloc2/train/checkpoint-100"
setup[team3]="--design team3 --agents 3 --prompt rule_tips2 --collab-weight 0.1 --max-tool-calls 40 --row-slots 5 --eval-designs team3 --init-from $R/widesec-big-team3b/train/checkpoint-100"
setup[solo40]="--design solo --agents 1 --prompt tips2 --max-tool-calls 40 --row-slots 8 --eval-designs solo --init-from $R/widesec-cont3-solo/train/checkpoint-100"
setup[solo120]="--design solo120 --agents 1 --prompt tips2 --max-tool-calls 120 --row-slots 6 --eval-designs solo120 --init-from $R/widesec-big-solo120/train/checkpoint-100"
which=(${@:2})
(( ${#which} )) || which=(talk3 spawn team3 solo120 solo40)
for s in $which; do
  url=$(uv run --no-project --quiet --python 3.12 --with huggingface_hub python widesec/train/jobs/hf_job.py --submit \
        --name widesec-$tag-$s $common ${=setup[$s]} 2>&1 | tail -1)
  echo "$s ${url##*/}"
done
