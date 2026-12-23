#!/bin/bash
#SBATCH --job-name=extract_flow
#SBATCH --array=0-9
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --nice=10000
#SBATCH --output=notebooks/melton_jimenez_25/logs/%x_%A_%a.out
#SBATCH --error=notebooks/melton_jimenez_25/logs/%x_%A_%a.err
set -euo pipefail

# Re-extract every model of the seed sweep, ONE ARRAY TASK PER MODEL.
#
#   sbatch notebooks/melton_jimenez_25/run_extraction_array.sbatch
#
# WHY AN ARRAY AND NOT THE NOTEBOOK.  run_interaction_analysis.sbatch drives the same ten models
# through Interaction_analysis.ipynb with nbconvert, which runs them serially inside one job and
# makes the whole run all-or-nothing on a timeout. It also exits non-zero whatever the models did:
# the last run reported FAILED after producing all ten CSVs, because two permutation cells raised
# CellExecutionError (`KEEP_REFERENCE_ATTENTION = False`, so no `_attn_matrix` existed for them to
# read). Calling extract_interaction_flow.py directly runs the models in parallel, keeps one
# model's failure from hiding the other nine, and makes the job resumable for free -- the script
# skips an (arm, seed) whose CSV already exists unless --refresh is passed.
#
# WHY 120G.  One model peaks near 90 GiB on this dataset (386,727 cells, max_seq_len 1600); see
# extract_interaction_flow.py's docstring for the measurements. One model per process means the
# ceiling is that peak rather than ten models' accumulation. --save-attention adds a
# 386,727 x 1600 float32 array, another ~2.5 GB.
#
# WHY --refresh.  Every CSV currently on disk was written by the previous aggregation kernel in
# `interscale.evaluation.net_streams`. The kernel now accumulates in float64 (the old one summed
# float32, which loses the low bits of a 1600-term sum), so stored flows move in about the 7th
# digit. Without --refresh the script would skip every model and leave the old numbers in place.
# The pre-change CSVs are kept in <out>/pre_float64_backup/ for the comparison.
#
# WHY --save-attention ON THE GENE ARM ONLY.  The permutation null needs the relevance matrix, and
# it is ~2.5 GB per model. The gene arm is the one the spatial claims rest on; the cell arm is the
# negative control and its null can be added later from a second run if wanted.

REPO=/ictstr01/home/icb/francesca.drummer/1-Projects/A3_InterScale/InterScale_reproducibility
RUN=/ictstr01/groups/ml01/workspace/francesca.drummer/tools/apptainer_containers/interscale/run_interscale.sh
EXTRACT="$REPO/notebooks/melton_jimenez_25/extract_interaction_flow.py"

# Task 0-4 are the gene arm, 5-9 the cell arm, seeds 40-44 in both. Written out rather than
# computed from the index so a log line names the model without the reader doing arithmetic.
ARMS=(gene gene gene gene gene cell cell cell cell cell)
SEEDS=(  40   41   42   43   44   40   41   42   43   44)

ARM=${ARMS[$SLURM_ARRAY_TASK_ID]}
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}

cd "$REPO"
mkdir -p notebooks/melton_jimenez_25/logs

ARGS=(--arm "$ARM" --seed "$SEED" --dataset melton25 --refresh)
# SAVE_ATTENTION_ALL=1 also saves the cell arm, for its permutation null:
#   SAVE_ATTENTION_ALL=1 sbatch --array=5-9 notebooks/melton_jimenez_25/run_extraction_array.sbatch
if [[ "$ARM" == "gene" || "${SAVE_ATTENTION_ALL:-0}" == "1" ]]; then
    ARGS+=(--save-attention)
fi

echo "=== task $SLURM_ARRAY_TASK_ID | arm $ARM | seed $SEED | $(hostname) | $(date -Is) ==="
printf 'extract_interaction_flow.py %s\n' "${ARGS[*]}"

time "$RUN" "$EXTRACT" "${ARGS[@]}"

echo "=== done $(date -Is) ==="
