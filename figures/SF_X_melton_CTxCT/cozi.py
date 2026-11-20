"""SF X -- cell type x cell type neighbourhood preference on the CosMx pancreas (melton25).

COZIpy's neighbourhood enrichment preference (NEP) scores how much more often a neighbour
cell type is found around an index cell type than a permutation null allows. One panel: the
published example FOVs side by side on a shared symmetric colour scale, so the two conditions
can be read against each other.

    dot colour = z-score                (palettes.divergent_muted in figures/config.yml)
    dot size   = conditional ratio      (fraction of index cells with >=1 neighbour of that type)

Both must be read together: a large z-score on a pair that almost never co-occurs is not a
biological preference. See Schiller et al. 2026, https://doi.org/10.1038/s41467-026-71699-z.

Inputs are not stated here. The h5ad comes from the sibling repo's dataset registry, the
example FOVs and all styling from figures/config.yml -- see src/repro_config.py for why.

Note on RADIUS: 60 px is the neighbourhood for *this* statistic and is deliberately NOT the
registry's `spatial_neigbors_kwargs.radius: 110`, which is the graph the model was trained on.
The two answer different questions, so they are allowed to differ; `--radius` sweeps it.

Run:

    python figures/SF_X_melton_CTxCT/cozi.py
    python figures/SF_X_melton_CTxCT/cozi.py --radius 80 --n-permutations 1000
    python figures/SF_X_melton_CTxCT/cozi.py --refresh          # recompute, ignore cached NEP
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
import matplotlib.pyplot as plt

import anndata as ad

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

FIGURE_ID = "SF_X_melton_CTxCT"
DATASET = "melton25"

CT_KEY = "cell_type_coarse"  # cell type annotation used as COZIpy labels
SAMPLE_KEY = "slide_fov"  # COZIpy runs per sample -> loop over these
SPATIAL_KEY = "spatial"  # per-cell coordinates in adata.obsm

# NEP parameters. See the module docstring on RADIUS.
NBH_DEF = "radius"
RADIUS = 60  # same units as adata.obsm[SPATIAL_KEY] (CosMx px)
N_PERMUTATIONS = 300
MIN_CELL_COUNT = 20
RANDOM_STATE = 0

SIZE_SCALE = 600
LEGEND_RATIOS = (0.25, 0.50, 0.75, 1.00)


def build_parser():
    """CLI for the figure."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--radius", type=float, default=RADIUS, help=f"neighbourhood radius in px (default {RADIUS})")
    p.add_argument("--n-permutations", type=int, default=N_PERMUTATIONS, help="permutations for the null")
    p.add_argument("--min-cell-count", type=int, default=MIN_CELL_COUNT, help="drop cell types rarer than this")
    p.add_argument("--seed", type=int, default=RANDOM_STATE, help="permutation seed")
    p.add_argument("--nbh-def", default=NBH_DEF, choices=["radius", "knn", "delaunay"], help="neighbourhood graph")
    p.add_argument("--refresh", action="store_true", help="recompute NEP even if a cached CSV exists")
    p.add_argument("--font-size", type=int, default=9, help="base font size")
    # A flag, not just $INTERSCALE_FIG_DIR: the apptainer wrapper runs with --cleanenv, which
    # drops every host variable except the WANDB_* whitelist, so an env-only override is
    # silently ignored inside the container.
    p.add_argument("--fig-dir", type=Path, default=None, help="write outside the repo's figures/")
    return p


def load_obs(adata_path):
    """Read only what NEP needs: the cell-type labels, the sample column and the coordinates.

    Opened backed, so the expression matrix (386,727 x 678) never enters memory -- this
    analysis uses coordinates and labels only.
    """
    adata = ad.read_h5ad(adata_path, backed="r")
    try:
        obs = adata.obs[[CT_KEY, SAMPLE_KEY]].copy()
        coords = np.asarray(adata.obsm[SPATIAL_KEY], dtype=float)
    finally:
        if adata.isbacked:
            adata.file.close()
    return obs, coords


def code_mapping(obs):
    """Integer codes 1..n for the cell types, built once on the FULL object.

    ``run_cozi`` wants integer labels. Building the map on everything rather than per slide
    keeps the codes identical across samples, so the two FOVs stay comparable.
    """
    series = obs[CT_KEY]
    categories = list(series.cat.categories) if hasattr(series, "cat") else sorted(series.astype(str).unique())
    ct_to_code = {ct: i + 1 for i, ct in enumerate(categories)}
    return ct_to_code, {code: ct for ct, code in ct_to_code.items()}


def slide_frame(obs, coords, slide, ct_to_code):
    """``x, y, ct`` for one slide/FOV, with cell types as integer codes."""
    mask = (obs[SAMPLE_KEY].astype(str) == slide).values
    return pd.DataFrame(
        {
            "x": coords[mask, 0],
            "y": coords[mask, 1],
            "ct": obs[CT_KEY][mask].astype(str).map(ct_to_code).astype(int).values,
        }
    )


def run_nep(df, args):
    """Run COZIpy on one slide and return its result frame.

    ``cozipy`` is imported here rather than at module scope so that ``--help`` and a cached
    re-draw still work in an environment that does not have it.
    """
    from cozipy.neighbors import radius_graph
    from cozipy.nep_cozi import run_cozi

    coords = df[["x", "y"]].values.astype(float)
    labels = df["ct"].values.astype(int)

    if args.nbh_def == "radius":
        degree = np.asarray(radius_graph(coords, args.radius).tocsr().sum(axis=1)).ravel()
        print(
            f"    radius={args.radius:g} -> {degree.mean():.2f} neighbours/cell "
            f"(median {np.median(degree):.0f}), {(degree == 0).sum()} cells with none"
        )

    return run_cozi(
        coords,
        labels,
        nbh_def=args.nbh_def,
        radius=args.radius,
        n_permutations=args.n_permutations,
        random_state=args.seed,
        min_cell_count=args.min_cell_count,
        return_df=True,
        normalize_zscore=False,
    )


def plot_order(res, code_to_ct, style):
    """Cell-type codes ordered as the shared palette orders them.

    Sorting by integer code would order the axes by however the categorical happened to be
    built, which differs from every other melton25 figure. Any cell type present but absent
    from the palette is kept, appended at the end, so nothing is silently dropped.
    """
    present = set(res["index_cell_type"].unique()) | set(res["neighbor_cell_type"].unique())
    palette_order = list(style.cell_types(DATASET))
    code_of = {ct: code for code, ct in code_to_ct.items()}

    ordered = [code_of[ct] for ct in palette_order if ct in code_of and code_of[ct] in present]
    leftover = sorted(present - set(ordered))
    if leftover:
        print(f"    note: {[code_to_ct.get(c, c) for c in leftover]} are not in the melton25 palette")
    return ordered + leftover


def cozi_dotplot(res, style, ax=None, title=None, code_to_ct=None, vmax=None, order=None):
    """Draw one NEP dot plot.

    Parameters
    ----------
    res : pandas.DataFrame
        ``run_cozi`` output: index_cell_type, neighbor_cell_type, zscore, cond_ratio.
    style : src.figure_style.FigureStyle
        Supplies the muted divergent ramp, title and legend keywords.
    ax : matplotlib.axes.Axes, optional
        Axes to draw into; a new figure is made when None.
    title : str, optional
        Axes title.
    code_to_ct : dict, optional
        Integer label -> cell type name, for the tick labels.
    vmax : float, optional
        Symmetric colour limit. Inferred from the data when None.
    order : list, optional
        Cell-type codes, in the order the axes should use.

    """
    types = list(order) if order is not None else sorted(res["index_cell_type"].unique())
    n = len(types)

    z = res.pivot(index="index_cell_type", columns="neighbor_cell_type", values="zscore")
    c = res.pivot(index="index_cell_type", columns="neighbor_cell_type", values="cond_ratio")
    z = z.reindex(index=types, columns=types).values
    c = c.reindex(index=types, columns=types).values

    xs, ys = np.meshgrid(range(n), range(n))
    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(5.5, 6))

    if vmax is None:
        vmax = np.nanmax(np.abs(z))

    points = ax.scatter(
        xs,
        ys,
        c=z.flatten(),
        s=np.nan_to_num(c.flatten()) * SIZE_SCALE,
        cmap=style.palette("divergent_muted"),
        vmin=-vmax,
        vmax=vmax,
        edgecolors="none",
    )

    labels = [code_to_ct[t] for t in types] if code_to_ct is not None else types
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=90)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Neighbour cell type")
    ax.set_ylabel("Index cell type")
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    if title is not None:
        ax.set_title(title, **style.title_kw)

    fig.colorbar(points, ax=ax).set_label("z-score")

    for value in LEGEND_RATIOS:
        ax.scatter([], [], s=value * SIZE_SCALE, color=style.palettes.get("neutral", "gray"), label=f"{value:.2f}")
    ax.legend(title="conditional ratio", loc="upper center", bbox_to_anchor=(0.5, -0.35), ncol=4, **style.legend_kw)

    return fig, ax


def save(fig, out_dir, stem):
    """Write a figure as .pdf (for the manuscript) and .png (for looking at)."""
    for suffix in ("pdf", "png"):
        fig.savefig(out_dir / f"{stem}.{suffix}", bbox_inches="tight")
    plt.close(fig)


def main():
    """Compute NEP for the published example FOVs and draw the dot plots."""
    args = build_parser().parse_args()
    matplotlib.use("Agg")  # headless; set here, not at module scope -- see the import block

    if args.fig_dir is not None:
        os.environ["INTERSCALE_FIG_DIR"] = str(args.fig_dir)

    cfg = load(start=Path(__file__).parent, font_size=args.font_size)
    style = cfg.style
    out_dir = cfg.fig_dir(FIGURE_ID)
    adata_path = cfg.dataset_path(DATASET)
    slides = cfg.slides(DATASET)

    print(f"data   : {adata_path}")
    print(f"slides : {slides}")
    print(f"out    : {out_dir}")

    obs, coords = load_obs(adata_path)
    ct_to_code, code_to_ct = code_mapping(obs)

    (out_dir / f"celltype_code_mapping_{CT_KEY}.json").write_text(
        json.dumps({"ct_to_code": ct_to_code, "code_to_ct": {str(k): v for k, v in code_to_ct.items()}}, indent=2)
        + "\n"
    )
    pd.DataFrame({"code": list(code_to_ct), "cell_type": list(code_to_ct.values())}).to_csv(
        out_dir / f"celltype_code_mapping_{CT_KEY}.csv", index=False
    )

    suffix = f"{CT_KEY}_{args.nbh_def}{args.radius:g}"
    results = {}
    for condition, slide in slides.items():
        print(f"  {slide} ({condition}):")
        cache = out_dir / f"cozi_nep_{slide}_{suffix}.csv"

        if cache.is_file() and not args.refresh:
            print(f"    cached -> {cache.name} (--refresh to recompute)")
            results[slide] = pd.read_csv(cache)
            continue

        df = slide_frame(obs, coords, slide, ct_to_code)
        print(f"    {len(df)} cells, {df['ct'].nunique()} cell types")
        df.to_csv(out_dir / f"{CT_KEY}_{slide}.csv", index=False)

        res = run_nep(df, args)
        res["index_cell_type_name"] = res["index_cell_type"].map(code_to_ct)
        res["neighbor_cell_type_name"] = res["neighbor_cell_type"].map(code_to_ct)
        res[SAMPLE_KEY] = slide
        res["condition"] = condition
        res.to_csv(cache, index=False)
        results[slide] = res

    order = plot_order(pd.concat(results.values()), code_to_ct, style)

    # Only the side-by-side panel is written. The single-FOV versions were the same dots on
    # a per-FOV colour scale, which is the one scale the comparison must NOT be read on, and
    # the manuscript uses the paired panel. Per-FOV numbers stay available in the cozi_nep_*
    # CSVs, so nothing is lost but the duplicate renders.
    #
    # Shared symmetric limit, so the two conditions can be compared directly.
    vmax = max(np.nanmax(np.abs(r["zscore"].values)) for r in results.values())
    fig, axes = plt.subplots(1, len(slides), figsize=(6 * len(slides), 6.5))
    for ax, (condition, slide) in zip(np.atleast_1d(axes), slides.items()):
        cozi_dotplot(
            results[slide], style, ax=ax, title=f"{slide} ({condition})", code_to_ct=code_to_ct, vmax=vmax, order=order
        )
    fig.tight_layout()
    save(fig, out_dir, f"cozi_dotplot_{'_'.join(slides.values())}_{suffix}")

    cfg.write_provenance(
        FIGURE_ID,
        datasets=[DATASET],
        params={
            "ct_key": CT_KEY,
            "sample_key": SAMPLE_KEY,
            "spatial_key": SPATIAL_KEY,
            "nbh_def": args.nbh_def,
            "radius": args.radius,
            "n_permutations": args.n_permutations,
            "min_cell_count": args.min_cell_count,
            "random_state": args.seed,
            "slides": slides,
            "shared_vmax": float(vmax),
        },
    )
    print(f"done -> {out_dir}")


if __name__ == "__main__":
    main()
