#!/bin/bash
# Ship the widesec code to the cluster workspace (no git needed there).
set -e
cd "$(dirname "$0")/.."
rsync -az --delete --exclude __pycache__ --exclude .pytest_cache ./ science-login-2:/fsx/${CLUSTER_USER:-$USER}/projects/FineEnvs-workspace/widesec/code/
