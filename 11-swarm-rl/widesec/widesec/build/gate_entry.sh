#!/usr/bin/env bash
# HF Job (CPU) command: run the hack gate on one shard of a task file from the data bucket and sync the verdicts
# (task id, policy, reward; no gold values) to hf://buckets/$OUT_BUCKET/widesec/<name>/.
#   args: <name> <tasks file under /data/tasks> <shard> <n_shards>
set -euo pipefail
name=$1; file=$2; shard=$3; n=$4
mkdir -p /workspace/src /workspace/outputs/$name
cp -a /src/. /workspace/src/
cd /workspace/src/widesec
uv venv --python 3.12 --seed .venv >/dev/null
export PATH="$PWD/.venv/bin:$PATH"
uv pip install --quiet pyarrow httpx "huggingface_hub>=1.0" numpy
O=/workspace/outputs/$name
dest="hf://buckets/${OUT_BUCKET}/widesec/$name"
trap 'hf buckets sync "$O" "$dest" --format quiet || true' EXIT
cp /data/index/widesec.sqlite /workspace/widesec.sqlite
python - "$file" "$shard" "$n" <<'PY'
import sys
f, k, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
import gzip
path = f"/data/tasks/{f}"
lines = (gzip.open(path, "rt") if path.endswith(".gz") else open(path)).readlines()
open("/workspace/shard.jsonl", "w").writelines(lines[k::n])
print(f"shard {k}/{n}: {len(lines[k::n])} of {len(lines)} tasks")
PY
python -m widesec.hackgate --db /workspace/widesec.sqlite --tasks /workspace/shard.jsonl --out /workspace/gate.json \
  --procs $(nproc) 2>&1 | tail -20 | tee $O/gate-$shard.log
python - "$O/gate-$shard.json" <<'PY'
import json, sys
from widesec.hackgate import in_range
g = json.load(open("/workspace/gate.json"))
bad = sorted({r["task"] for r in g["all"] if not in_range(r)})
fails = [{k: r[k] for k in ("task", "policy", "reward", "fail_cols")} for r in g["all"] if not in_range(r)]
json.dump({"summary": g["summary"], "bad_tasks": bad, "failures": fails, "n": len({r["task"] for r in g["all"]})},
          open(sys.argv[1], "w"), indent=1)
print(len(bad), "tasks fail")
PY
