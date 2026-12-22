#!/usr/bin/env bash
# HF Job (CPU) command: rebuild the cell data from the search index + SEC structured data, generate v2 tasks, gate a
# stratified sample through the hack gate, and sync the public outputs (training tasks with every benchmark and eval
# gold cell removed, stats, gate summary) to hf://buckets/$OUT_BUCKET/widesec/<name>/.
# Private outputs (the eval pool, the grounded cell table) stay in /workspace/private unless $PRIVATE_BUCKET is set.
set -euo pipefail
name=$1
shift
export JOBNAME=$name
mkdir -p /workspace/src /workspace/outputs/$name /workspace/private
cp -a /src/. /workspace/src/
if [ -d /srcpriv/widesec/bench ]; then
  mkdir -p /workspace/src/widesec/bench && cp -a /srcpriv/widesec/bench/. /workspace/src/widesec/bench/
fi
cd /workspace/src/widesec
uv venv --python 3.12 --seed .venv >/dev/null
export PATH="$PWD/.venv/bin:$PATH"
uv pip install --quiet pyarrow httpx "huggingface_hub>=1.0" numpy
D=/workspace/data; O=/workspace/outputs/$name; P=/workspace/private
dest="hf://buckets/${OUT_BUCKET}/widesec/$name"
sync_outputs() { hf buckets sync "$O" "$dest" --exclude "*.lock" --format quiet; }
(while sleep 600; do sync_outputs || true; done) &
trap 'sync_outputs || true' EXIT
procs=$(nproc)
ts() { echo "[$(date +%H:%M:%S)] $*" | tee -a $O/build.log; }
ts "copy index"; cp /data/index/widesec.sqlite /workspace/widesec.sqlite
ts "from_index"; python -m widesec.build.from_index --db /workspace/widesec.sqlite --out $D >> $O/build.log 2>&1
ts "sec";        python -m widesec.build.sec --data $D 2>&1 | tail -3 | tee -a $O/build.log
ts "fsn";        python -m widesec.build.fsn --data $D 2>&1 | tail -10 | tee -a $O/build.log
ts "sec (2)";    python -m widesec.build.sec --data $D 2>&1 | tail -3 | tee -a $O/build.log
ts "cells";      python -m widesec.build.cells --data $D 2>&1 | tail -4 | tee -a $O/build.log
ts "ground";     python -m widesec.build.ground --data $D --procs $procs 2>&1 | grep -v "filings$" | tail -70 | tee -a $O/build.log
ts "taskgen";    python -m widesec.build.taskgen --data $D --out $O/tasks_v2.jsonl --eval-out $P/eval_v2.jsonl --test-out $O/test_v2.jsonl \
                   --exclude bench/v1/tasks.jsonl bench/lh/tasks.jsonl "$@" 2>&1 | tee -a $O/taskgen.log | tail -5
ts "public data"  # the v2 eval pool and the cell table are public (user OK, 2026-12-06), minus bench v1 / lh gold
cp $P/eval_v2.jsonl $O/eval_v2.jsonl
python - <<'PY'
import json, os
import pyarrow as pa, pyarrow.parquet as pq
bench = set()
for f in ("bench/v1/tasks.jsonl", "bench/lh/tasks.jsonl"):
    if os.path.exists(f):
        for l in open(f):
            t = json.loads(l)
            bench |= {(r["cik"], c) for r in t["rows"] for c in t["columns"]}
o = "/workspace/outputs/" + os.environ["JOBNAME"]
cells = pq.read_table("/workspace/data/build/grounded_cells.parquet").to_pylist()
keep = [{k: v for k, v in c.items() if k != "weak_evidence"} for c in cells if (c["cik"], c["column"]) not in bench]
pq.write_table(pa.Table.from_pylist(keep), o + "/cells.parquet", compression="zstd")
for name in ("universe.parquet", "filings_8k.parquet"):
    pq.write_table(pq.read_table("/workspace/data/build/" + name), o + "/" + name, compression="zstd")
print(f"public cell table: {len(keep)} of {len(cells)} cells ({len(cells) - len(keep)} benchmark cells withheld)")
PY
ts "gate sample"
python - <<'PY'
import json, random
from collections import defaultdict
rows = [json.loads(l) for l in open("/workspace/outputs/" + __import__("os").environ["JOBNAME"] + "/tasks_v2.jsonl")]
by = defaultdict(list)
for t in rows:
    by[(t["tier"], t["selector"])].append(t)
rng = random.Random(0)
pick = [t for v in by.values() for t in rng.sample(v, min(len(v), 60))]
tp = "/workspace/outputs/" + __import__("os").environ["JOBNAME"] + "/test_v2.jsonl"
if __import__("os").path.exists(tp):  # every test task is gated
    pick += [json.loads(l) for l in open(tp)]
open("/workspace/gate_sample.jsonl", "w").write("".join(json.dumps(t) + "\n" for t in pick))
print(len(pick), "tasks in the gate sample")
PY
python -m widesec.hackgate --db /workspace/widesec.sqlite --tasks /workspace/gate_sample.jsonl --out $P/gate_sample.json \
  --procs $procs 2>&1 | tail -20 | tee $O/gate_sample.log
python - <<'PY'
import json, os
from collections import Counter, defaultdict
g = json.load(open("/workspace/private/gate_sample.json"))
from widesec.hackgate import in_range
bad = defaultdict(Counter)
tasks = {json.loads(l)["id"]: json.loads(l) for l in open("/workspace/gate_sample.jsonl")}
for r in g["all"]:
    if not in_range(r):
        t = tasks[r["task"]]
        bad[r["policy"]][t["selector"]] += 1
        for c in t["columns"]:
            bad[r["policy"] + ":col"][c] += 1
out = {"summary": g["summary"], "failures_by_policy": {k: dict(v.most_common(30)) for k, v in bad.items()},
       "n_tasks": len(tasks)}
# per-cell oracle misses by column: which new columns the grader and the grounding disagree on
miss = Counter(); tot = Counter()
for r in g["all"]:
    if r["policy"] in ("oracle", "oracle_rounded"):
        for k, v in (r.get("fail_cols") or {}).items():
            miss[r["policy"] + ":" + k] += v
        for k, v in (r.get("ok_cols") or {}).items():
            tot[r["policy"] + ":" + k] += v
out["oracle_fail_by_column"] = {k: {"fail": v, "ok": tot[k]} for k, v in miss.most_common()}
json.dump(out, open(f"/workspace/outputs/{os.environ['JOBNAME']}/gate_sample_summary.json", "w"), indent=1)
print(json.dumps(out["summary"], indent=1))
PY
cp $D/build/*.log $O/ 2>/dev/null || true
if [ -n "${PRIVATE_BUCKET:-}" ]; then
  ts "private sync"; hf buckets sync $P "hf://buckets/$PRIVATE_BUCKET/widesec-build/$name" --format quiet
  hf buckets sync $D/build "hf://buckets/$PRIVATE_BUCKET/widesec-build/$name/build" --format quiet
fi
ts "done"
sync_outputs
