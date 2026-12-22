#!/usr/bin/env bash
# The HF Job's command: copy the source, install, run, and keep the run's bucket in sync.
#
# Outputs go to local disk and reach the bucket through `hf buckets sync` every S3_SYNC_EVERY_SEC and at the end
# (a bucket mount drops files still uploading when the container stops; see 08-math-environments/fineproof):
#   /workspace/outputs/<name> -> <bucket>/<name>/       logs, episodes, Trackio, weight snapshots (never deleted)
#   /workspace/ckpt/<name>    -> <bucket>/<name>/ckpt/  the trainer's latest full checkpoints (mirrored, --delete)
set -euo pipefail
mkdir -p /workspace/s3 /workspace/outputs /workspace/ckpt
cp -a /s3-source/. /workspace/s3/
cd /workspace/s3
uv venv --python 3.12 --seed .venv
export PATH="$PWD/.venv/bin:$PATH"
bash jobs/install.sh

action=$1
name=$2
shift 2
bucket="hf://buckets/${S3_OUTPUT_BUCKET}"
sync_outputs() {
    hf buckets sync /workspace/outputs "$bucket" --exclude "*.lock" --format quiet
    if [[ -d "/workspace/ckpt/$name" ]] && compgen -G "/workspace/ckpt/$name/checkpoint-*" > /dev/null; then
        hf buckets sync "/workspace/ckpt/$name" "$bucket/$name/ckpt" --delete --format quiet
    fi
}
(while sleep "${S3_SYNC_EVERY_SEC:-300}"; do
    sync_outputs || echo "periodic sync to the bucket failed; the next one retries" >&2
done) &
syncer=$!
trap 'sync_outputs || true; exit 143' TERM

status=0
python jobs/run.py "$action" --name "$name" "$@" || status=$?
kill "$syncer" 2>/dev/null || true
wait "$syncer" 2>/dev/null || true
for attempt in 1 2 3; do
    sync_outputs && break
    if [[ $attempt == 3 ]]; then
        echo "final sync to the bucket failed" >&2
        exit 1
    fi
    sleep 30
done
echo "outputs synced to $bucket/$name"
exit "$status"
