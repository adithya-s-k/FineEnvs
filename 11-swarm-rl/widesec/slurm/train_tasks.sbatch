#!/bin/bash
# Stage 2 dry run: training tasks from the same pipeline, excluding benchmark specs and cells; oracle + cheats gate.
#SBATCH -J widesec-train-tasks
#SBATCH -p hopper-cpu
#SBATCH -c 16
#SBATCH --mem=60G
#SBATCH -t 4:00:00
#SBATCH -o /fsx/%u/projects/FineEnvs-workspace/widesec/logs/train-tasks-%j.log
source /fsx/$USER/projects/FineEnvs-workspace/widesec/code/scripts/cluster_env.sh
set -e
cd $W
T=$D/tasks
mkdir -p $T
cp $D/bench/v1/tasks.jsonl $T/bench.jsonl
$PY -m widesec.build.tasks --data $D --out $D/build/train_candidates.jsonl --n ${N_TRAIN:-400} --seed 1 --prefix train- \
  --exclude $D/bench/v1/tasks.jsonl
$PY -m widesec.hackgate --db $D/index/widesec.sqlite --tasks $D/build/train_candidates.jsonl \
  --out $D/build/train_hackgate.json --policies oracle oracle_rounded empty memory_no_citation guessed_ids units_thousands
$PY -m widesec.build.keep_passing --tasks $D/build/train_candidates.jsonl --hackgate $D/build/train_hackgate.json --out $T/train.jsonl
echo TRAIN_TASKS_DONE
