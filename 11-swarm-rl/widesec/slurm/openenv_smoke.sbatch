#!/bin/bash
# OpenEnv parity smoke: the server grades recorded benchmark episodes exactly like the library (replay), then a small
# live slice with an API model through the server (MODEL, TASK_IDS, DESIGNS). CPU only.
#SBATCH -J widesec-openenv-smoke
#SBATCH -p hopper-cpu
#SBATCH -c 16
#SBATCH --mem=48G
#SBATCH -t 3:00:00
#SBATCH -o /fsx/%u/projects/FineEnvs-workspace/widesec/logs/openenv-smoke-%j.log
source /fsx/$USER/projects/FineEnvs-workspace/env.sh
W=$WS/widesec
D=$W/data
OUT=$W/runs/${RUN:-openenv-smoke}
mkdir -p $OUT
source $W/.venv-train/bin/activate
export PYTHONPATH=$W/code:$W/code/openenv
PORT=${PORT:-8150}
WIDESEC_DB=$D/index/widesec.sqlite WIDESEC_TASKS_DIR=$D/tasks WIDESEC_TEAM_TIMEOUT_S=1800 MAX_CONCURRENT_ENVS=1024 \
  python -m uvicorn widesec_openenv.server:app --host 127.0.0.1 --port $PORT --log-level warning > $OUT/env.log 2>&1 &
SRV=$!
for i in $(seq 120); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && break; sleep 2; done
echo "server up after $((i*2))s"
if [ "${SKIP_REPLAY:-0}" != 1 ]; then
  python $W/code/openenv/smoke.py replay --url http://127.0.0.1:$PORT --db $D/index/widesec.sqlite \
    --tasks $D/tasks/bench.jsonl --traj $W/runs/v1/*/traj --out $OUT/replay.jsonl --concurrency ${CONC:-16} ${LIMIT:+--limit $LIMIT}
fi
if [ -n "$TASK_IDS" ]; then
  python $W/code/openenv/smoke.py live --url http://127.0.0.1:$PORT --model ${MODEL:-gemini-3.8-flash} \
    --designs ${DESIGNS:-team solo} --task-ids $TASK_IDS --tasks $D/tasks/bench.jsonl \
    --library-results $W/runs/v1/${MODEL:-gemini-3.8-flash}/results.jsonl --out $OUT/live.jsonl --dotenv $WS/.env
fi
kill $SRV
echo SMOKE_DONE
