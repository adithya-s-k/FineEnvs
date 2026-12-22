#!/usr/bin/env bash
# The HF Job's command for external-benchmark evals: copy the source, install (vLLM stack only when the plan serves
# policies), Java 21 + Pyserini for BrowseComp-Plus, run the plan, and keep /workspace/outputs synced to the public runs
# bucket. run.py decides what goes there (see run.publish): Wide SEC transcripts never leave the Job, BrowseComp-Plus
# transcripts leave only encrypted with the benchmark's canary scheme.
set -euo pipefail
name=$1
plan=$2
mkdir -p /workspace/src /workspace/outputs/$name /workspace/private
cp -a /src/. /workspace/src/
cd /workspace/src/widesec
log=/workspace/outputs/$name/install.log
if python3 -c "import json,sys; sys.exit(0 if json.load(open('$plan')).get('policies') else 1)"; then
  # the vLLM serving stack in its own venv (same pins as training), so the eval venv's Pyserini cannot move them
  uv venv --python 3.12 --seed .venv-vllm
  # install.sh ends with the repo's test suite under pipefail: a failing test (not ours) must not stop an eval, so
  # success is judged by the serving stack being there
  VIRTUAL_ENV=$PWD/.venv-vllm PATH="$PWD/.venv-vllm/bin:$PATH" bash widesec/train/jobs/install.sh >"$log" 2>&1 || true
  .venv-vllm/bin/python -c "import vllm" 2>/dev/null || { tail -50 "$log"; echo "vLLM install failed"; exit 1; }
  export VLLM_BIN=$PWD/.venv-vllm/bin/vllm
fi
uv venv --python 3.12 --seed .venv
export PATH="$PWD/.venv/bin:$PATH"
if grep -qE '"(qampari|trqa)"' "$plan"; then  # search models (bge reranker, E5 encoder) run on a GPU of the job
  uv pip install torch faiss-cpu >>"$log" 2>&1 || { tail -50 "$log"; exit 1; }
fi
uv pip install openai anthropic httpx pyarrow pandas numpy dateparser "huggingface_hub[cli]>=1.29.0" transformers \
  "pyserini>=1.2.0" install-jdk pymupdf >>"$log" 2>&1 || { tail -50 "$log"; exit 1; }
python - <<'PY' >>"$log" 2>&1
import jdk, os
p = jdk.install("21", vendor="Temurin", path="/opt/jdk")
os.symlink(p, "/opt/jdk/current")
PY
export JAVA_HOME=/opt/jdk/current
export PATH="$JAVA_HOME/bin:$PATH"
java -version 2>&1 | head -1

dest="hf://buckets/${OUT_BUCKET:-AdithyaSK/swarm-rl-runs}/widesec-ext/$name"
sync_outputs() { hf buckets sync /workspace/outputs/$name "$dest" --exclude "*.lock" --format quiet; }
(while sleep "${SYNC_EVERY_SEC:-300}"; do sync_outputs || echo "periodic sync failed; the next one retries" >&2; done) &
syncer=$!
trap 'sync_outputs || true; exit 143' TERM

status=0
python -m widesec.ext.jobs.run --name "$name" --plan "$plan" || status=$?
kill "$syncer" 2>/dev/null || true
for attempt in 1 2 3; do sync_outputs && break; sleep 30; done
echo "outputs synced to $dest (exit $status)"
exit "$status"
