#!/bin/bash
#SBATCH --job-name=gex_shuffle
#SBATCH --array=0-5
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=150G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --nice=10000
#SBATCH --output=figures/SF_X_melton_flow_reproducibility/logs/%x_%A_%a.out
#SBATCH --error=figures/SF_X_melton_flow_reproducibility/logs/%x_%A_%a.err
set -euo pipefail

# Retrain the attention model on expression-shuffled data, ONE ARRAY TASK PER SHUFFLE LEVEL.
# Submit from the repo root:
#
#   mkdir -p figures/SF_X_melton_flow_reproducibility/logs
#   sbatch figures/SF_X_melton_flow_reproducibility/run_train_gex_shuffle.sbatch
#
# One level only (task 5 is 100%):
#   sbatch --array=5 figures/SF_X_melton_flow_reproducibility/run_train_gex_shuffle.sbatch
#
# WHY AN ARRAY. The six levels are six independent trainings with nothing to share but the h5ad,
# so running them serially in one job would make the whole run all-or-nothing on a timeout and
# would take six times the walltime for no gain. train_gex_shuffle.py writes one manifest and one
# flow CSV PER LEVEL, so six concurrent tasks never write the same file.
#
# WHY 24h. The config comes from the seed sweep: 200 epochs with early stopping at patience 15.
# The stage-1 winner stopped at epoch 62. A shuffled level has less to fit and should stop no
# later, but a level that trains to the cap is the case this has to cover.
#
# WHY 150G. The 386,727 x 1600 attention array the read-out materialises is ~2.5 GB, and the
# extraction of one model on this dataset peaked near 90 GiB (see
# notebooks/melton_jimenez_25/run_extraction_array.sbatch). Training holds the graphs as well.

REPO=/ictstr01/home/icb/francesca.drummer/1-Projects/A3_InterScale/InterScale_reproducibility
RUN=/ictstr01/groups/ml01/workspace/francesca.drummer/tools/apptainer_containers/interscale/run_interscale.sh

# Written out rather than computed, so a log line names the level without the reader doing
# arithmetic. Must match LEVELS_PCT in train_gex_shuffle.py.
LEVELS=(0 10 20 50 80 100)
LEVEL=${LEVELS[$SLURM_ARRAY_TASK_ID]}

cd "$REPO"
mkdir -p figures/SF_X_melton_flow_reproducibility/logs

echo "=== task $SLURM_ARRAY_TASK_ID | level $LEVEL% | $(hostname) | $(date -Is) ==="
time "$RUN" figures/SF_X_melton_flow_reproducibility/train_gex_shuffle.py --levels "$LEVEL" "$@"
echo "=== done $(date -Is) ==="
