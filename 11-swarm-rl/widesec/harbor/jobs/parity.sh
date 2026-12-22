#!/bin/bash
# HF Job entry: replay parity over recorded Wide SEC trajectories (see ../parity.py). Mounts: /src code (widesec/
# with harbor/ inside, s3/), /data the Wide SEC index bucket, /runs the runs bucket (trajectories). Writes
# parity.jsonl to the runs bucket.
set -euo pipefail
NAME=$1; shift
SHARDS=${SHARDS:-8}
OPENENV_SPEC=${OPENENV_SPEC:-"openenv @ git+https://github.com/adithya-s-k/OpenEnv.git@harbor-swarm-teams"}
pip install -q uv && uv pip install --system -q "$OPENENV_SPEC"
mkdir -p /tmp/data/index /tmp/out
t0=$(date +%s); cp /data/index/widesec.sqlite /tmp/data/index/; echo "index copied in $(( $(date +%s) - t0 ))s"
export WIDESEC_DB=/tmp/data/index/widesec.sqlite WIDESEC_TASKS_DIR=/data/tasks WIDESEC_TEAM_TIMEOUT_S=120
export PYTHONPATH=/src/widesec:/src/widesec/openenv
for i in $(seq 0 $((SHARDS - 1))); do
  python /src/widesec/harbor/parity.py --traj "$@" --shard $i/$SHARDS \
    --out /tmp/out/parity-$i.jsonl > /tmp/out/parity-$i.log 2>&1 &
done
wait
cat /tmp/out/parity-*.jsonl > /tmp/out/parity.jsonl
tail -n 3 /tmp/out/parity-*.log
python - <<'PY'
import json, collections
rows = [json.loads(l) for l in open("/tmp/out/parity.jsonl")]
by = collections.defaultdict(lambda: [0, 0, 0])
for r in rows:
    k = r["design"]; by[k][0] += 1; by[k][1] += bool(r.get("ok")); by[k][2] += bool(r.get("matches_recorded"))
print("design      episodes  identical  equal_recorded")
for k, (n, ok, rec) in sorted(by.items()):
    print(f"{k:<12}{n:>8}{ok:>11}{rec:>16}")
print("total", len(rows), "identical", sum(r.get("ok", False) for r in rows))
PY
hf buckets sync /tmp/out "hf://buckets/AdithyaSK/swarm-rl-runs/harbor-swarm/$NAME" --format quiet
