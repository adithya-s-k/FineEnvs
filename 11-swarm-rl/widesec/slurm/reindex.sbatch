#!/bin/bash
#SBATCH -J widesec-reindex
#SBATCH -p hopper-cpu
#SBATCH -c 4
#SBATCH --mem=30G
#SBATCH -t 3:00:00
#SBATCH -o /fsx/%u/projects/FineEnvs-workspace/widesec/logs/reindex-%j.log
source /fsx/$USER/projects/FineEnvs-workspace/widesec/code/scripts/cluster_env.sh
cd $W
$PY -m widesec.build.reindex --db $D/index/widesec.sqlite --out $D/index/widesec2.sqlite && echo REINDEX_DONE
