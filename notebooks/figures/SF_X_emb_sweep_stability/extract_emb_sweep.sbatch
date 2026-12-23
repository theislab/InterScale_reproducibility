#!/bin/bash
#SBATCH --job-name=emb_sweep_extract
#SBATCH --cpus-per-task=8
#SBATCH --mem=120GB
#SBATCH --time=06:00:00
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --gres=gpu:1
#SBATCH --nice=10000
#SBATCH --output=/home/icb/francesca.drummer/1-Projects/A3_InterScale/InterScale_reproducibility/logs/emb_sweep_extract_%A_%a.out
#
# One array task per (dataset, E, seed): 2 x 4 x 5 = 40 tasks. Each task skips a model it has
# already extracted, so resubmitting the array only fills the gaps.
#
#   sbatch notebooks/figures/SF_X_emb_sweep_stability/extract_emb_sweep.sbatch           # all 40
#   sbatch --array=0 notebooks/figures/SF_X_emb_sweep_stability/extract_emb_sweep.sbatch  # one
set -euo pipefail
REPO=/home/icb/francesca.drummer/1-Projects/A3_InterScale/InterScale_reproducibility
WRAP=/ictstr01/groups/ml01/workspace/francesca.drummer/tools/apptainer_containers/interscale/run_interscale.sh

DATASETS=(legnini23 melton25)
ES=(16 32 64 128)
SEEDS=(40 41 42 43 44)
i=${SLURM_ARRAY_TASK_ID:-0}
DS=${DATASETS[$(( i / 20 ))]}
E=${ES[$(( (i / 5) % 4 ))]}
SEED=${SEEDS[$(( i % 5 ))]}
echo "task $i -> $DS E=$E seed=$SEED"
cd "$REPO"
# Node-local /tmp was full on supergpu39 and supergpu40 (Errno 28 in wandb login, DataLoader
# workers and the numba cache of the Moran step). Temporary files go to a per-task directory on
# the shared filesystem instead. APPTAINERENV_* variables survive run_interscale.sh's --cleanenv.
JOBTMP="$REPO/logs/tmp_${SLURM_JOB_ID:-local}_${i}"
mkdir -p "$JOBTMP"
trap 'rm -rf "$JOBTMP"' EXIT
export APPTAINERENV_TMPDIR="$JOBTMP" APPTAINERENV_NUMBA_CACHE_DIR="$JOBTMP/numba"
"$WRAP" notebooks/figures/SF_X_emb_sweep_stability/extract_emb_sweep.py --dataset "$DS" --E "$E" --seed "$SEED" "$@"
