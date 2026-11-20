#!/bin/bash
#SBATCH --job-name=flow_null
#SBATCH --array=0-9
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --partition=cpu_p
#SBATCH --qos=cpu_normal
#SBATCH --nice=10000
#SBATCH --output=figures/SF_X_melton_flow_reproducibility/logs/%x_%A_%a.out
#SBATCH --error=figures/SF_X_melton_flow_reproducibility/logs/%x_%A_%a.err
set -euo pipefail

# Permutation null for net flow, one array task per model. Submit from the repo root:
#
#   mkdir -p figures/SF_X_melton_flow_reproducibility/logs
#   sbatch figures/SF_X_melton_flow_reproducibility/run_permutation_null.sbatch
#
# Tasks 0-4 are the gene arm, 5-9 the cell arm, seeds 40-44. Each needs attn_<arm>_<seed>.npy,
# which run_extraction_array.sbatch writes for the gene arm by default and for the cell arm with
# SAVE_ATTENTION_ALL=1. No GPU: the null is numpy over the cached relevance matrix (~2.3 s per
# permutation, ~4 min for 100).

REPO=/ictstr01/home/icb/francesca.drummer/1-Projects/A3_InterScale/InterScale_reproducibility
RUN=/ictstr01/groups/ml01/workspace/francesca.drummer/tools/apptainer_containers/interscale/run_interscale.sh

ARMS=(gene gene gene gene gene cell cell cell cell cell)
SEEDS=(  40   41   42   43   44   40   41   42   43   44)
ARM=${ARMS[$SLURM_ARRAY_TASK_ID]}
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}

cd "$REPO"
echo "=== task $SLURM_ARRAY_TASK_ID | arm $ARM | seed $SEED | $(hostname) | $(date -Is) ==="
time "$RUN" figures/SF_X_melton_flow_reproducibility/permutation_null.py --arm "$ARM" --seed "$SEED" "$@"
echo "=== done $(date -Is) ==="
