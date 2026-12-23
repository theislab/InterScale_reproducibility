#!/bin/bash
#SBATCH --job-name=render_ablation
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --nice=10000
#SBATCH --output=figures/SF_X_melton_flow_reproducibility/logs/%x_%j.out
#SBATCH --error=figures/SF_X_melton_flow_reproducibility/logs/%x_%j.err
set -euo pipefail

# Render attn_matrix_ablation.qmd to self-contained HTML. Submit from the repo root:
#
#   mkdir -p figures/SF_X_melton_flow_reproducibility/logs
#   sbatch figures/SF_X_melton_flow_reproducibility/render.sbatch
#
# WHY A JOB AND NOT `quarto render` ON THE LOGIN NODE. The setup cell loads the sweep model and
# runs inference over all 386,727 cells, and the label section recomputes the null from the
# notebook's n_permutations within-window shuffles. That is GPU work and tens of GB of RAM.
#
# WHY 4h. The label null dominates the render: 100 shuffles take about 40 minutes, and the rest
# of the notebook adds five. Raise this if the notebook's n_permutations goes up -- at 1000 it
# needs roughly 7 hours.
#
# WHY A KERNEL OF ITS OWN. The .qmd names the kernel `interscale-repro`, which is the mamba env
# `plots`: it has seaborn and anndata but no torch, no interscale and no scanpy, so it cannot run
# the setup cell. The notebook is not wrong -- that kernel suits the CPU-only notebooks that read
# cached .npy attention. Here quarto runs INSIDE the apptainer image and the kernel is the
# image's own python, which has everything. The kernelspec is written at submit time and reached
# through JUPYTER_PATH, so the user's own kernels are left alone.
#
# WHY A COPY OF THE .QMD. `quarto render -M jupyter:<kernel>` does NOT override the front matter
# -- quarto reads the engine before merging CLI metadata, so it silently uses the kernel named in
# the file. Verified: the override rendered against `interscale-repro` and died on `import torch`.
# So the kernel line is rewritten in a copy, which is rendered and then removed. The .qmd itself
# is never modified, and the copy sits beside it because quarto writes its output next to the
# source.

REPO=/ictstr01/home/icb/francesca.drummer/1-Projects/A3_InterScale/InterScale_reproducibility
QMD=figures/SF_X_melton_flow_reproducibility/attn_matrix_ablation.qmd

CONTAINER_DIR=/ictstr01/groups/ml01/workspace/francesca.drummer/tools/apptainer_containers/interscale
SIF="${INTERSCALE_SIF:-$CONTAINER_DIR/interscale-current.sif}"
SRC="${INTERSCALE_REPO:-/home/icb/francesca.drummer/1-Projects/A3_InterScale/interscale}"
QUARTO=/ictstr01/groups/ml01/workspace/francesca.drummer/tools/quarto/quarto-1.11.9/bin/quarto
CONTAINER_PY=/opt/conda/envs/interscale/bin/python

# Outside the repo, so a render never adds files to it.
KERNEL_ROOT=/ictstr01/home/icb/francesca.drummer/1-Projects/A3_InterScale/.quarto_kernels
KERNEL_NAME=interscale-container
mkdir -p "$KERNEL_ROOT/kernels/$KERNEL_NAME" "$REPO/figures/SF_X_melton_flow_reproducibility/logs"
cat > "$KERNEL_ROOT/kernels/$KERNEL_NAME/kernel.json" <<JSON
{
  "argv": ["$CONTAINER_PY", "-m", "ipykernel_launcher", "-f", "{connection_file}"],
  "display_name": "InterScale container",
  "language": "python"
}
JSON

cd "$REPO"

COPY="${QMD%.qmd}.__render__.qmd"
sed "s/^jupyter: .*/jupyter: $KERNEL_NAME/" "$QMD" > "$COPY"
trap 'rm -rf "$REPO/$COPY" "$REPO/${COPY%.qmd}_files"' EXIT

echo "=== render $QMD | $(hostname) | $(date -Is) ==="

time apptainer exec --nv --cleanenv \
    -B "$SRC/src:/opt/interscale_src" \
    -B /ictstr01:/ictstr01 -B /lustre:/lustre -B /localscratch:/localscratch \
    --env "QUARTO_PYTHON=$CONTAINER_PY" \
    --env "JUPYTER_PATH=$KERNEL_ROOT" \
    --env "HOME=$HOME" \
    --env "XDG_CACHE_HOME=$KERNEL_ROOT/cache" \
    ${WANDB_API_KEY:+--env "WANDB_API_KEY=$WANDB_API_KEY"} \
    "$SIF" "$QUARTO" render "$COPY" --to html --execute

mv "${COPY%.qmd}.html" "${QMD%.qmd}.html"

echo "=== done $(date -Is) ==="
ls -la figures/SF_X_melton_flow_reproducibility/*.html
