#!/bin/bash
#SBATCH --job-name=interaction_flow
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --nice=10000
#SBATCH --output=notebooks/melton_jimenez_25/logs/%x_%j.out
#SBATCH --error=notebooks/melton_jimenez_25/logs/%x_%j.err
set -euo pipefail

# Execute Interaction_analysis.ipynb in place, so the notebook keeps its own outputs.
#
# WHY NOT FROM AN INTERACTIVE SESSION.  The interactive GPU sessions here are allocated 60 GB,
# and one model of this sweep peaks near 90 GiB on its own: 386,727 cells, max_seq_len 1600, and
# `get_model_output` materialises an n_cells x max_seq_len frame and then copies it into the
# AnnData. Once the first run is cached the notebook only redraws, which an interactive kernel
# handles fine -- this job is for the first run, and for any run with REFRESH = True.
#
# WHY 200G AND NOT MORE.  The notebook runs each model in its own process
# (extract_interaction_flow.py), so the ceiling is ONE model's peak rather than ten models'
# accumulation. That matters: in-process, the resident set climbed 100 -> 121 -> 178 GiB over
# three models and a 256 GB job was heading for the same OOM that killed the 60 GB one. The
# notebook process itself stays small -- it only launches subprocesses and reads their CSVs.
# Per-model timings and sizes are printed into the log below.

REPO=/ictstr01/home/icb/francesca.drummer/1-Projects/A3_InterScale/InterScale_reproducibility
RUN=/ictstr01/groups/ml01/workspace/francesca.drummer/tools/apptainer_containers/interscale/run_interscale.sh
NB=notebooks/melton_jimenez_25/Interaction_analysis.ipynb

cd "$REPO"
mkdir -p notebooks/melton_jimenez_25/logs

# kernel_name=python3 is the container's own kernel. The notebook's stored kernelspec is only a
# hint for the Jupyter UI, and an earlier version of this notebook carried a kernel that exists
# on no machine here, which made nbconvert fail with NoSuchKernel before executing a single cell.
"$RUN" -m jupyter nbconvert \
    --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=python3 \
    --ExecutePreprocessor.timeout=86400 \
    "$NB"

echo "=== figures ==="
ls -1 "$REPO/figures/melton25/interaction_flow"
