#!/bin/bash
#SBATCH -J widesec-build
#SBATCH -p hopper-cpu
#SBATCH -c 46
#SBATCH --mem=60G
#SBATCH -t 4:00:00
#SBATCH -o /fsx/%u/projects/FineEnvs-workspace/widesec/logs/stepA5-%j.log
source /fsx/$USER/projects/FineEnvs-workspace/widesec/code/scripts/cluster_env.sh
set -e
cd $W
$PY -m widesec.build.cells --data $D
$PY -m widesec.build.ground --data $D --procs 44
$PY -m widesec.build.index --data $D
echo STEP_A_DONE
