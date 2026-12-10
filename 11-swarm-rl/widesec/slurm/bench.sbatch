#!/bin/bash
# Steps 5-9 for the benchmark: candidates -> natural wording (round-trip checked) -> hack gate over candidates
# -> pick 10/10/10 -> hack gate on the frozen bench.
#SBATCH -J widesec-bench
#SBATCH -p hopper-cpu
#SBATCH -c 16
#SBATCH --mem=60G
#SBATCH -t 4:00:00
#SBATCH -o /fsx/%u/projects/FineEnvs-workspace/widesec/logs/bench-%j.log
source /fsx/$USER/projects/FineEnvs-workspace/widesec/code/scripts/cluster_env.sh
set -e
cd $W
B=$D/bench
mkdir -p $B
if [ ! -s $B/candidates_worded.jsonl ]; then  # reuse candidates already generated and worded
  $PY -m widesec.build.tasks --data $D --out $B/candidates.jsonl --n ${N_CAND:-40} --seed ${SEED:-0}
  $PY -m widesec.build.wording --tasks $B/candidates.jsonl --out $B/candidates_worded.jsonl --dotenv $WS/.env
fi
$PY -m widesec.hackgate --db $D/index/widesec.sqlite --tasks $B/candidates_worded.jsonl --out $B/hackgate_candidates.json
$PY -m widesec.build.pick --tasks $B/candidates_worded.jsonl --hackgate $B/hackgate_candidates.json --out $B/v1
$PY -m widesec.hackgate --db $D/index/widesec.sqlite --tasks $B/v1/tasks.jsonl --out $B/v1/hackgate.json
echo BENCH_DONE
