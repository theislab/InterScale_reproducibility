#!/bin/bash
#SBATCH --job-name=cozi_SF_X
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --partition=cpu_p
#SBATCH --qos=cpu_normal
#SBATCH --nice=10000
#SBATCH --output=figures/SF_X_melton_CTxCT/logs/%x_%j.out
#SBATCH --error=figures/SF_X_melton_CTxCT/logs/%x_%j.err
set -euo pipefail

REPO=/ictstr01/home/icb/francesca.drummer/1-Projects/A3_InterScale/InterScale_reproducibility
RUN=/ictstr01/groups/ml01/workspace/francesca.drummer/tools/apptainer_containers/cozi/run_cozi.sh
FIGDIR="$REPO/figures/SF_X_melton_CTxCT"

cd "$REPO"

# 60 px is the local neighbourhood the panel was built on; 1000 px reaches ~13% of the
# cells in a FOV (measured: ~600-700 neighbours/cell against ~2 at 60 px) and is the
# global-interaction counterpart. cozi.py keys its cache and its panel filenames on the
# radius, so the two runs cannot overwrite each other.
for R in 60 1000; do
    echo "=============== radius $R ==============="
    "$RUN" figures/SF_X_melton_CTxCT/cozi.py --radius "$R"

    # cozi.py writes a single provenance.json per run, so the second radius would leave the
    # folder claiming to describe both. Keep one copy per radius; the plain file stays as
    # whatever ran last.
    cp "$FIGDIR/provenance.json" "$FIGDIR/provenance_cozi_r${R}.json"
done

# The panels belong in img/ alongside the two benchmark figures; the CSVs the panels were
# drawn from and the provenance stay in the figure folder.
mkdir -p "$FIGDIR/img"
mv -f "$FIGDIR"/cozi_dotplot_*.pdf "$FIGDIR"/cozi_dotplot_*.png "$FIGDIR/img/"
echo "panels ->"; ls -1 "$FIGDIR/img" | grep cozi
