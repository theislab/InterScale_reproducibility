#!/bin/bash
#SBATCH --job-name=render_emb_sweep
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=1:00:00
#SBATCH --partition=cpu_p
#SBATCH --qos=cpu_normal
#SBATCH --nice=10000
#SBATCH --output=/home/icb/francesca.drummer/1-Projects/A3_InterScale/InterScale_reproducibility/logs/render_emb_sweep_%j.out
set -euo pipefail

# Render emb_sweep_stability.qmd to self-contained HTML beside it, inside the interscale
# container. Submit from the repo root after extract_emb_sweep.sbatch has finished:
#
#   sbatch notebooks/figures/SF_X_emb_sweep_stability/render.sbatch
#
# The notebook only reads the extracted tables, so it needs no GPU. Kernel and copy handling
# follow figures/SF_X_melton_flow_reproducibility/render.sbatch: quarto ignores a CLI kernel
# override, so the kernel line is rewritten in a temporary copy, and the .qmd is never modified.

REPO=/ictstr01/home/icb/francesca.drummer/1-Projects/A3_InterScale/InterScale_reproducibility
QMD=notebooks/figures/SF_X_emb_sweep_stability/emb_sweep_stability.qmd

CONTAINER_DIR=/ictstr01/groups/ml01/workspace/francesca.drummer/tools/apptainer_containers/interscale
SIF="${INTERSCALE_SIF:-$CONTAINER_DIR/interscale-current.sif}"
SRC="${INTERSCALE_REPO:-/home/icb/francesca.drummer/1-Projects/A3_InterScale/interscale}"
QUARTO=/ictstr01/groups/ml01/workspace/francesca.drummer/tools/quarto/quarto-1.11.9/bin/quarto
CONTAINER_PY=/opt/conda/envs/interscale/bin/python

KERNEL_ROOT=/ictstr01/home/icb/francesca.drummer/1-Projects/A3_InterScale/.quarto_kernels
KERNEL_NAME=interscale-container
mkdir -p "$KERNEL_ROOT/kernels/$KERNEL_NAME"
cat > "$KERNEL_ROOT/kernels/$KERNEL_NAME/kernel.json" <<JSON
{
  "argv": ["$CONTAINER_PY", "-m", "ipykernel_launcher", "-f", "{connection_file}"],
  "display_name": "InterScale container",
  "language": "python"
}
JSON

cd "$REPO"
JOBTMP="$REPO/logs/tmp_render_${SLURM_JOB_ID:-local}"
mkdir -p "$JOBTMP"
COPY="${QMD%.qmd}.__render__.qmd"
sed "s/^jupyter: .*/jupyter: $KERNEL_NAME/" "$QMD" > "$COPY"
trap 'rm -rf "$REPO/$COPY" "$REPO/${COPY%.qmd}_files" "$JOBTMP"' EXIT

apptainer exec --cleanenv \
    -B "$SRC/src:/opt/interscale_src" \
    -B /ictstr01:/ictstr01 -B /lustre:/lustre \
    --env "QUARTO_PYTHON=$CONTAINER_PY" \
    --env "JUPYTER_PATH=$KERNEL_ROOT" \
    --env "HOME=$HOME" \
    --env "TMPDIR=$JOBTMP" \
    --env "XDG_CACHE_HOME=$KERNEL_ROOT/cache" \
    ${WANDB_API_KEY:+--env "WANDB_API_KEY=$WANDB_API_KEY"} \
    "$SIF" "$QUARTO" render "$COPY" --to html --execute

mv "${COPY%.qmd}.html" "${QMD%.qmd}.html"
ls -la "${QMD%.qmd}.html"
