"""F4 g -- gene programs read off the two decoders of one melton25 seed.

A *program* here is a latent dimension's gene set: the genes whose standardized decoder
loading on that dimension is both large and specific to it. Three panels per run:

    dim_importance   which dimensions survive the cumulative-importance cutoff, local and
                     global side by side -- the selection every gene set below is read off
    {which}_loadings gene x dimension heatmap of the signed standardized loadings, one
                     panel per decoder

The four analysis steps are called here in the open -- ``set_full_reproducibility``,
``gene_loadings``, ``calculate_dim_importance``, ``get_genes_dim`` -- rather than through a
wrapper, so the script shows what it does to the loadings. Both panels are drawn by the
package's own plotting (``interscale.pl.dim_importance_elbow``, and ``get_genes_dim``'s
``plot=True``), so they look like the notebook's.

Inputs are not stated here. The checkpoints come from a wandb sweep named in
``config_files/sweeps.yml``, the h5ad from the run those checkpoints belong to, and all
typography from ``figures/config.yml`` -- see ``src/repro_config.py`` for why.

READ THE DEFAULT ARM AS A NEGATIVE CONTROL. ``--masking cell`` (sweep p5q4yr1n) is the arm
the exploratory notebook used and so the default here, but its own sweep yaml carries the
banner "THIS ARM DOCUMENTS A NEGATIVE RESULT. IT IS NOT A MODEL FOR DOWNSTREAM SPATIAL
CLAIMS": zero of its 60 stage-1 trials passed the calibration guard, and the configuration
these seeds carry reconstructs worse than the constant per-gene train mean (val_r2 -0.028
against -0.0007). A program found in loadings that do not reconstruct is a program of a
model that does not work. ``--masking gene`` draws the arm that does.

Note on the selection parameters: ``DIMS = None`` with ``CUMULATIVE_CUTOFF`` reads the
dimension selection ``calculate_dim_importance`` stored, rather than scoring all
``n_embed`` dimensions. That is deliberate and it is the parameter that dominates
everything downstream -- at ``n_top=3``, scoring every dimension returns a large fraction of
the panel, so any program would be "recovered" largely by construction. Pass ``--dims all``
to reproduce the notebook's exploratory first pass instead.

Run:

    python figures/F4_melton_analysis/g_gene_programs.py
    python figures/F4_melton_analysis/g_gene_programs.py --masking gene
    python figures/F4_melton_analysis/g_gene_programs.py --seed 42 --n-top 5
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

import matplotlib
import matplotlib.pyplot as plt

# The repo ROOT goes on sys.path, never REPO/"src": `src/wandb.py` would then be importable as
# top-level `wandb` and shadow the real package. The root is safe -- the repo's `wandb/` run-log
# directory is only a namespace portion, which a real installed package always beats.
REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

# Both trailing markers are needed. pyproject sets isort's float_to_top, which would hoist this
# import above the sys.path block three lines up, where src is not importable yet; the skip
# marker stops that, and the noqa silences ruff's module-level-import-not-at-top for the
# position that is correct here.
from src import load  # noqa: E402  # isort: skip

FIGURE_ID = "F4_melton_analysis"
DATASET = "melton25"
SWEEP = "seed_loss_pearson"

# The registry task each masking arm was submitted for. It does not build the configs -- those
# come from the runs -- but it is what lets the runs be checked against the registry.
TASKS = {"cell": "node_reg", "gene": "node_reg_genemask"}

SEED = 40
REPRO_SEED = 40

# Program selection. These define the analysis rather than how it looks, so they live here and
# not in figures/config.yml. See the module docstring on DIMS.
DIMS = None
CUMULATIVE_CUTOFF = 0.2
SPACING = 2
N_TOP = 3
RANK_BY = "loading_x_sd"
MIN_FRAC = 0.2
SPECIFICITY_MIN = 1.5

COMPONENTS = ("local", "global")

ELBOW_FIGSIZE = (12, 5)
HEATMAP_FIGSIZE = (3.3, 5)


def build_parser():
    """CLI for the figure."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--masking", default="cell", choices=sorted(TASKS), help="sweep arm (default cell)")
    p.add_argument("--seed", type=int, default=SEED, help=f"which seed of the sweep (default {SEED})")
    p.add_argument("--dims", default=DIMS, help="'all' to score every dimension; default reads the selection")
    p.add_argument("--cumulative-cutoff", type=float, default=CUMULATIVE_CUTOFF, help="dimension importance kept")
    p.add_argument("--n-top", type=int, default=N_TOP, help="top-loading genes per dimension")
    p.add_argument("--min-frac", type=float, default=MIN_FRAC, help="drop genes expressed in fewer cells than this")
    p.add_argument("--specificity-min", type=float, default=SPECIFICITY_MIN, help="min ratio over the runner-up dim")
    p.add_argument("--font-size", type=int, default=9, help="base font size")
    # A flag, not just $INTERSCALE_FIG_DIR: the apptainer wrapper runs with --cleanenv, which
    # drops every host variable except the WANDB_* whitelist, so an env-only override is
    # silently ignored inside the container.
    p.add_argument("--fig-dir", type=Path, default=None, help="write outside the repo's figures/")
    p.add_argument("--out-dir", type=Path, default=None, help="where the panels go (default: the figure folder's img/)")
    return p


def save(fig, out_dir, stem):
    """Write a figure as .pdf (for the manuscript) and .png (for looking at)."""
    for suffix in ("pdf", "png"):
        fig.savefig(out_dir / f"{stem}.{suffix}", bbox_inches="tight")
    plt.close(fig)


def main():
    """Read the gene programs off one seed's two decoders and draw them."""
    args = build_parser().parse_args()
    matplotlib.use("Agg")  # headless; set here, not at module scope -- see the import block

    # Imported here rather than at module scope so `--help` works without wandb, torch and the
    # interscale package installed.
    import interscale
    from interscale.evaluation import (
        calculate_dim_importance,
        gene_loadings,
        get_genes_dim,
    )
    from interscale.tl.utils import set_full_reproducibility

    from src.sweep_models import load_sweep_models

    # Seeded before anything else rather than left to whatever was last in scope.
    set_full_reproducibility(REPRO_SEED)

    if args.fig_dir is not None:
        os.environ["INTERSCALE_FIG_DIR"] = str(args.fig_dir)

    cfg = load(start=Path(__file__).parent, font_size=args.font_size)
    st = cfg.style  # applies figures/config.yml's rcParams: font, sizes, title weight, furniture
    out_dir = Path(args.out_dir) if args.out_dir is not None else cfg.fig_dir(FIGURE_ID) / "img"
    out_dir.mkdir(parents=True, exist_ok=True)

    seed = int(args.seed)
    task = TASKS[args.masking]

    # One seed, so `seeds=[seed]` restricts the sweep rather than loading five checkpoints to
    # use one. The h5ad comes from the run, not the registry: a checkpoint can only be loaded
    # against the file it was trained on, and melton25's registry entry has moved since.
    sweep = load_sweep_models(DATASET, task, SWEEP, arm=args.masking, seeds=[seed])
    print(sweep)
    print(f"out    : {out_dir}")

    adata = sweep.read_adata()
    adata, model = sweep.run_inference(adata, seed, prefix=f"{seed}", repro_seed=REPRO_SEED)

    run_cfg = sweep.cfg_for(seed)
    layer_key = run_cfg.dataset.layer_key
    n_embed = int(run_cfg.model.n_embed)
    dims = "all" if str(args.dims).lower() == "all" else None
    dims_arg = list(range(n_embed)) if dims == "all" else None
    cumulative_cutoff = None if dims == "all" else args.cumulative_cutoff
    stem = f"gene_programs_{args.masking}_seed{seed}"

    # 1. Standardized gene loadings, into adata.varm.
    #
    # local_latent_key is the LOCAL embedding, not the global one. `predict_local` decodes the
    # local embedding through the local decoder, so standardizing those loadings by the global
    # embedding's std -- which the published notebook did, passing the global key on both sides
    # -- rescales every local dimension by the wrong constant and changes which genes are
    # selected.
    set_full_reproducibility(REPRO_SEED)
    gene_loadings(
        adata,
        model,
        local_latent_key=f"{seed}_local_emb",
        global_latent_key=f"{seed}_global_emb",
        local_varm_key=f"{seed}_local_std_gene_loadings",
        global_varm_key=f"{seed}_global_std_gene_loadings",
        layer_key=layer_key,
    )

    # 2. Dimension importance. It also STORES the selection in adata.uns, which is what step 3
    #    reads when `dims_arg` is None -- so the two cannot drift apart.
    fig, axes = plt.subplots(1, 2, figsize=ELBOW_FIGSIZE)
    importance = {}
    for ax, which in zip(axes, COMPONENTS):
        importance[which] = calculate_dim_importance(
            adata,
            which=which,
            prefix=seed,
            mode="full",
            use_ratio=True,
            cumulative_cutoff=cumulative_cutoff,
            spacing=SPACING,
        )
        title = f"seed {seed}: {which} dim importance elbow"
        # dim_importance_elbow sizes its own text from `fontsize` rather than reading rcParams,
        # so config.yml's label size has to be handed to it. Its title would then come out at
        # `fontsize + 1`, so the config's title size and weight are restored afterwards.
        interscale.pl.dim_importance_elbow(
            importance[which], title=title, ax=ax, fontsize=st.label_fontsize, show=False
        )
        ax.set_title(title, **st.title_kw)
    fig.tight_layout()
    save(fig, out_dir, f"{stem}_dim_importance")

    # 3. Top-loading genes per selected dimension, with the gene x dim heatmap of them.
    frames = {}
    for which in COMPONENTS:
        try:
            df, ax = get_genes_dim(
                adata,
                which=which,
                prefix=seed,
                dims=dims_arg,
                n_top=args.n_top,
                X_layer=layer_key,
                min_frac=args.min_frac,
                rank_by=RANK_BY,
                enforce_specificity=True,
                specificity_min=args.specificity_min,
                plot=True,
                show=False,
                figsize=HEATMAP_FIGSIZE,
            )
        except ValueError as exc:
            # "No genes passed the specificity filter" is the signature of noise loadings, and
            # the cell arm may legitimately have no program. An empty frame named here is the
            # honest result; lowering specificity_min until something came back would return
            # the top of a noise ranking in the same format as a real program.
            if "specificity" not in str(exc).lower():
                raise
            print(f"  {which}: NO PROGRAM -- {exc}")
            frames[which] = pd.DataFrame(index=pd.Index([], name="gene"))
            continue
        frames[which] = df
        save(ax.figure, out_dir, f"{stem}_{which}_loadings")
        print(f"  {which}: {df.shape[0]} genes x {df.shape[1]} dims -> {stem}_{which}_loadings")

    for which in COMPONENTS:
        frames[which].to_csv(out_dir / f"{stem}_{which}.csv")

    # `dims_left` is a numpy array, so `x or []` would raise "truth value of an array with more
    # than one element is ambiguous" -- it is None only when no cutoff was applied (--dims all).
    dims_used = {}
    for which in COMPONENTS:
        left = importance[which]["dims_left"]
        dims_used[which] = [] if left is None else [int(d) for d in left]

    cfg.write_provenance(
        FIGURE_ID,
        datasets=[DATASET],
        params={
            "panel": "g_gene_programs",
            "masking": args.masking,
            "task": task,
            "seed": seed,
            "repro_seed": REPRO_SEED,
            "layer_key": layer_key,
            "n_embed": n_embed,
            "dims": dims,
            "cumulative_cutoff": cumulative_cutoff,
            "spacing": SPACING,
            "n_top": args.n_top,
            "rank_by": RANK_BY,
            "min_frac": args.min_frac,
            "enforce_specificity": True,
            "specificity_min": args.specificity_min,
            "dims_used": dims_used,
            "n_genes": {w: int(frames[w].shape[0]) for w in COMPONENTS},
            "font_family": st.general["font_family"],
            "label_fontsize": st.label_fontsize,
            "out_dir": str(out_dir),
        },
        extra=sweep.provenance(),
        filename=f"provenance_g_gene_programs_{args.masking}.json",
    )
    print(f"done -> {out_dir}")


if __name__ == "__main__":
    main()
