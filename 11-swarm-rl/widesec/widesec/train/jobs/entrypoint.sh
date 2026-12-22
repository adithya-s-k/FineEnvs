#!/usr/bin/env bash
# The HF Job's command: copy the source, install the training venv, run, and keep the outputs synced to the bucket
# (hf://buckets/$OUT_BUCKET/widesec/<name>/ every SYNC_EVERY_SEC and at the end).
set -euo pipefail
name=$1
shift
mkdir -p /workspace/src /workspace/outputs/$name
cp -a /src/. /workspace/src/
if [ -d /srcpriv/widesec/bench ]; then  # public code, private benchmark files
  mkdir -p /workspace/src/widesec/bench && cp -a /srcpriv/widesec/bench/. /workspace/src/widesec/bench/
fi
cd /workspace/src/widesec
uv venv --python 3.12 --seed .venv
export PATH="$PWD/.venv/bin:$PATH"
bash widesec/train/jobs/install.sh 2>&1 | tee /workspace/outputs/$name/install.log

dest="hf://buckets/${OUT_BUCKET}/widesec/$name"
# The output bucket is public: benchmark eval transcripts (graded cells) stay in the Job; their scores are synced.
sync_outputs() { hf buckets sync "/workspace/outputs/$name" "$dest" --exclude "*.lock" --exclude "eval-*/traj/*" --format quiet; }
(while sleep "${SYNC_EVERY_SEC:-300}"; do sync_outputs || echo "periodic sync failed; the next one retries" >&2; done) &
syncer=$!
trap 'sync_outputs || true; exit 143' TERM

status=0
python widesec/train/jobs/run.py --name "$name" "$@" || status=$?
kill "$syncer" 2>/dev/null || true
for attempt in 1 2 3; do sync_outputs && break; sleep 30; done
echo "outputs synced to $dest (exit $status)"
exit "$status"
