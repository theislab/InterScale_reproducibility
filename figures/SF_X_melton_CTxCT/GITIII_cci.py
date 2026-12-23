"""GITIII cell-type x cell-type interaction matrices (manuscript panel B).

One self-contained step: the small per-condition CSVs in -> the figure out. It reads only
`results/cci_by_condition/*.csv` (9x9 tables) plus `qc_cross_condition_edges.json`, never
the influence tensors or the trained GRIT checkpoint, so it runs in seconds on a login
node with numpy/pandas/matplotlib and needs no GPU and no container.

Why it exists. `plot_cci_heatmaps.py` renders every panel the run can produce -- three
value conventions x two conditions x three range buckets, plus two 2x3 grids -- and the
published panel is a hand-cropped subset of one of those grids. This script draws that
panel directly: conditions x range buckets, in the order and at the size the figure uses,
with the inputs, the metric and the threshold all on the command line. Nothing here
recomputes a CCI; `compute_cci_by_condition.py` already did that.

METRICS (`--metric`), all rows = sender, columns = receiver:

  r              Pearson r recovered from the saved signed max Z as
                 r = z / sqrt(n - 2 + z^2), with n the RECEIVER-cell count (so n varies
                 by column). This is the published panel. It exists because GITIII's z
                 test is hopelessly over-powered at this sample size -- with
                 1,879-98,440 receiver cells per type, r = 0.02 already clears Bonferroni
                 and 75-81 of 81 pairs are "significant", so the manuscript's
                 grey-equals-n.s. convention carries no information here. r is the same
                 quantity on an n-independent scale, and a cut on |r| gives a sparse
                 panel for a defensible reason.
                 CAVEAT: signed_max_z is a MAXIMUM statistic (the most extreme of 979
                 genes), so r inherits an upward selection bias. Read it as a relative
                 ranking across pairs, not as an unbiased per-pair effect size.
  n_significant  Number of the 979 genes clearing Bonferroni for that pair. Non-negative,
                 so a sequential map. This is the direct analogue of CellAgentChat's
                 integer interaction-count matrices, i.e. the one to use for a
                 like-for-like comparison between the two methods.
  signed_max_z   The raw signed max Z, grey below the Bonferroni |z| cut. Kept for
                 continuity with the GITIII paper's own panel; see the caveat above for
                 why it is nearly saturated on this dataset.

The |r| cut is not a significance threshold, just the point below which a pair is not
worth reading. 0.3 leaves roughly 18-40 of 81 pairs depending on condition and bucket.

COLOURS. Each edge carries TWO strips. The inner one is the cell type, in the shared
melton25 palette from `figures/config.yml`, so this panel colours Beta, Alpha, Ductal ...
exactly as the CellAgentChat panel beside it and every other melton25 figure does; it needs
no legend because the tick labels name the same types. The outer one is the Endocrine /
Exocrine / Stromal / Immune class, and that is the one the legend explains. Both are drawn
because the axis order is alphabetical, so class membership is NOT contiguous and the strip
is the only thing carrying it. The heatmap ramp is left alone -- it encodes an effect size,
not a cell type.

Inputs are not stated here. The CCI tables come from the benchmark tree (a sibling of this
repo, like `interscale/`) and every cell-type colour from `figures/config.yml`; `--in-dir`
overrides the former, and `src/repro_config.py` says why neither is a literal.

Run:

    python figures/SF_X_melton_CTxCT/GITIII_cci.py                        # published panel
    python figures/SF_X_melton_CTxCT/GITIII_cci.py --metric n_significant # CAC-comparable
    python figures/SF_X_melton_CTxCT/GITIII_cci.py --buckets all short long --r-min 0.2
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb, TwoSlopeNorm
from matplotlib.patches import Patch

matplotlib.use("Agg")

# The repo ROOT goes on sys.path, never REPO/"src": `src/wandb.py` would then be importable
# as top-level `wandb` and shadow the real package. The root is safe -- the repo's `wandb/`
# run-log directory is only a namespace portion, which a real installed package always beats.
REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

# Aliased: this module defines its own load() for the CCI tables further down, which would
# otherwise shadow this one and turn load(start=...) into a TypeError.
# Both trailing markers are needed. pyproject sets isort's float_to_top, which would hoist this
# import above the sys.path block three lines up, where src is not importable yet; the skip
# marker stops that, and the noqa silences ruff's module-level-import-not-at-top for the
# position that is correct here.
from src import load as load_repro_config  # noqa: E402  # isort: skip


HERE = Path(__file__).resolve().parent

FIGURE_ID = "SF_X_melton_CTxCT"
DATASET = "melton25"

# The benchmark tree is a SIBLING of this repo, the same arrangement as `interscale/`.
# Derived rather than written out, so moving the pair of repos together keeps this working.
BENCHMARK_ROOT = REPO.parent / "benchmarks" / "GITIII" / "cosmx_pancreas_run"

CONDITIONS = ["ND", "T1D"]
# CLI name -> (filename suffix, panel label)
BUCKETS = {
    "all": ("", "all range"),
    "short": ("_short", "short range"),
    "long": ("_long", "long range"),
}

# Pancreas analogue of the manuscript's GABAergic / Glutamatergic / Non-neuronal class
# bars.
CLASSES = [
    ("Endocrine", ["Alpha", "Beta", "Endocrine"], "#c0392b"),
    ("Exocrine", ["Acinar", "Ductal"], "#3f7fbf"),
    ("Stromal", ["Endothelial", "Fibroblasts"], "#5fa052"),
    ("Immune", ["Immune", "Mast"], "#d08a2e"),
]
ORDER = sorted(ct for _, members, _ in CLASSES for ct in members)
CT_CLASS = {ct: name for name, members, _ in CLASSES for ct in members}
CLASS_COLOR = {name: col for name, _, col in CLASSES}
# Abbreviated ticks: the full names overrun the narrow grid panels.
LABEL = {"Endocrine": "Endocr.", "Endothelial": "Endoth.", "Fibroblasts": "Fibro."}
TICK = [LABEL.get(ct, ct) for ct in ORDER]

GREY = "#d9d9d9"
DIVERGING = LinearSegmentedColormap.from_list("gitiii_z", ["#2222cc", "#8e8ee8", "#ffffff", "#eda08f", "#d93b1e"])
SEQUENTIAL = LinearSegmentedColormap.from_list("gitiii_count", ["#ffffff", "#fbd9c8", "#e8745a", "#a01d08"])


# --------------------------------------------------------------------- data
def load(in_dir, name, cond, suffix):
    """One saved 9x9 CCI table, reindexed onto ORDER, or (None, path) when it is missing."""
    path = os.path.join(in_dir, f"{name}_{cond}{suffix}.csv")
    if not os.path.exists(path):
        return None, path
    df = pd.read_csv(path, index_col=0).reindex(index=ORDER, columns=ORDER)
    df.index.name = "sender"
    df.columns.name = "receiver"
    return df, path


def effect_size(in_dir, cond, suffix):
    """Pearson r recovered from the signed max Z as z / sqrt(n - 2 + z^2).

    ``n`` is the receiver-cell count, so it varies by COLUMN, not by row.
    """
    z, path = load(in_dir, "signed_max_z", cond, suffix)
    if z is None:
        return None, path
    counts = os.path.join(in_dir, f"receiver_cell_counts{suffix}.csv")
    n = pd.read_csv(counts, index_col=0)[cond].reindex(z.columns).values[None, :]
    r = pd.DataFrame(z.values / np.sqrt(n - 2 + z.values**2), index=z.index, columns=z.columns)
    r.index.name, r.columns.name = "sender", "receiver"
    return r, path


def panel_data(in_dir, metric, cond, suffix, r_min, z_crit):
    """(values, mask, path) for one panel. mask = cells drawn grey."""
    if metric == "r":
        df, path = effect_size(in_dir, cond, suffix)
        mask = None if df is None else df.abs().values < r_min
    elif metric == "signed_max_z":
        df, path = load(in_dir, "signed_max_z", cond, suffix)
        mask = None if df is None else df.abs().values <= z_crit
    else:
        df, path = load(in_dir, "n_significant", cond, suffix)
        mask = None if df is None else df.values <= 0
    return df, mask, path


# --------------------------------------------------------------------- drawing
def draw(ax, df, norm, cmap, mask):
    """Heatmap with grey for masked cells and a thin white grid, as in the panel."""
    cmap = cmap.copy()
    cmap.set_bad(GREY)
    im = ax.imshow(
        np.ma.masked_array(df.values, mask=mask), cmap=cmap, norm=norm, aspect="equal", interpolation="nearest"
    )
    n = len(ORDER)
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", length=0)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(TICK, rotation=90, fontsize=8)
    ax.set_yticklabels(TICK, fontsize=8)
    ax.xaxis.set_ticks_position("bottom")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    return im


def add_edge_bars(fig, ax, ct_color):
    """Right-edge (sender) and bottom-edge (receiver) colour strips, two deep.

    Inner strip = cell type, from the shared melton25 palette. Outer strip = the
    Endocrine/Exocrine/Stromal/Immune class. Two strips rather than one because the axis
    order is alphabetical: the cell-type colours tie this panel to the other melton25
    figures, and the class strip is still the only thing showing the grouping.

    Figure-coordinate axes placed against `ax`, so they can only be added once the
    layout has settled -- call this after tight_layout, never before.

    Drawn as literal RGB rather than through a colormap, so each cell gets exactly its
    colour with no interpolation at the boundaries.
    """
    n = len(ORDER)
    ct_rgb = np.array([to_rgb(ct_color[ct]) for ct in ORDER])
    class_rgb = np.array([to_rgb(CLASS_COLOR[CT_CLASS[ct]]) for ct in ORDER])
    pos = ax.get_position()

    # one strip width/height, then the same again for the outer strip
    w = pos.width / n * 0.55
    cax_r_ct = fig.add_axes([pos.x1 + w * 0.35, pos.y0, w, pos.height])
    cax_r_cls = fig.add_axes([pos.x1 + w * 1.50, pos.y0, w, pos.height])
    cax_r_ct.imshow(ct_rgb.reshape(n, 1, 3), aspect="auto", interpolation="nearest")
    cax_r_cls.imshow(class_rgb.reshape(n, 1, 3), aspect="auto", interpolation="nearest")

    h = pos.height / n * 0.55
    cax_b_ct = fig.add_axes([pos.x0, pos.y0 - h * 1.35, pos.width, h])
    cax_b_cls = fig.add_axes([pos.x0, pos.y0 - h * 2.50, pos.width, h])
    cax_b_ct.imshow(ct_rgb.reshape(1, n, 3), aspect="auto", interpolation="nearest")
    cax_b_cls.imshow(class_rgb.reshape(1, n, 3), aspect="auto", interpolation="nearest")

    for cax in (cax_r_ct, cax_r_cls, cax_b_ct, cax_b_cls):
        cax.set_xticks([])
        cax.set_yticks([])
        for s in cax.spines.values():
            s.set_visible(False)

    # receiver labels belong below BOTH strips, not behind them
    ax.set_xticklabels([])
    cax_b_cls.set_xticks(range(n))
    cax_b_cls.set_xticklabels(TICK, rotation=90, fontsize=8)
    cax_b_cls.tick_params(length=0)


def main():
    """Draw the GITIII CCI panels and write the numbers behind them."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--in-dir",
        type=Path,
        default=BENCHMARK_ROOT / "results" / "cci_by_condition",
        help="directory written by compute_cci_by_condition.py (default: the " "sibling benchmarks tree)",
    )
    p.add_argument("--out-dir", type=Path, default=None, help="where the panels go (default: the figure folder's img/)")
    p.add_argument(
        "--metric",
        choices=["r", "n_significant", "signed_max_z"],
        default="r",
        help="see METRICS in the module docstring",
    )
    p.add_argument(
        "--buckets",
        nargs="+",
        choices=list(BUCKETS),
        default=["short", "long"],
        help="range buckets, in panel-column order",
    )
    p.add_argument("--r-min", type=float, default=0.3, help="|r| below which a pair is drawn grey (--metric r only)")
    p.add_argument(
        "--out-stem",
        default=None,
        help="output basename; the default encodes --metric and --buckets so "
        "two panel configurations cannot overwrite each other",
    )
    p.add_argument("--dpi", type=int, default=300)
    args = p.parse_args()

    # rcParams land on construction, so every size/weight below follows figures/config.yml.
    cfg = load_repro_config(start=Path(__file__).parent)
    style = cfg.style
    ct_color = style.cell_types(DATASET, keys=ORDER)  # raises if the palette lost a type

    out_dir = Path(args.out_dir) if args.out_dir is not None else cfg.fig_dir(FIGURE_ID) / "img"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"colours : {cfg.config_path} -> palettes.{DATASET}")
    print(f"in      : {args.in_dir}")
    print(f"out     : {out_dir}")

    with open(os.path.join(args.in_dir, "qc_cross_condition_edges.json")) as fh:
        qc = json.load(fh)
    z_crit = qc["z_crit_bonferroni"]
    split = qc.get("range_split_um", float("nan"))

    mats, masks, sources = {}, {}, {}
    for cond in CONDITIONS:
        for b in args.buckets:
            suffix, _ = BUCKETS[b]
            df, mask, path = panel_data(args.in_dir, args.metric, cond, suffix, args.r_min, z_crit)
            if df is None:
                print(f"!! missing {path}")
                continue
            mats[(cond, b)], masks[(cond, b)], sources[(cond, b)] = df, mask, path

    if not mats:
        raise SystemExit(f"no CCI matrices found under {args.in_dir}")

    # One colour scale over every panel, so the condition x range contrast is readable
    # directly off the colours. Built from the unmasked cells only: including the greyed
    # ones would compress the scale towards zero.
    shown = [m.values[~masks[k]] for k, m in mats.items() if (~masks[k]).any()]
    allv = np.concatenate(shown) if shown else np.array([-1.0, 1.0])
    if args.metric == "n_significant":
        cmap = SEQUENTIAL
        norm = Normalize(vmin=0.0, vmax=max(float(allv.max()), 1.0))
        label = "significant genes"
    else:
        cmap = DIVERGING
        lim = max(float(np.abs(allv).max()), 1e-6)
        norm = TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)
        label = "effect size r" if args.metric == "r" else "Z-score"

    nrow, ncol = len(CONDITIONS), len(args.buckets)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 4.6 * nrow), squeeze=False)
    drawn = []
    im = None
    for i, cond in enumerate(CONDITIONS):
        for j, b in enumerate(args.buckets):
            ax = axes[i, j]
            if (cond, b) not in mats:
                ax.axis("off")
                continue
            im = draw(ax, mats[(cond, b)], norm, cmap, masks[(cond, b)])
            ax.set_title(f"{cond} — {BUCKETS[b][1]}", fontsize=11)
            if j == 0:
                ax.set_ylabel("Sender", fontsize=10)
            else:
                ax.set_yticklabels([])
            drawn.append(ax)

    fig.suptitle(
        f"GITIII CCI network ({label}) — sender x receiver, by condition and " f"range (split {split:g} µm)",
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0.04, 0.92, 0.96])
    # tight_layout packs the rows assuming the receiver labels sit directly under each
    # axes, but add_class_bars moves them below the strip, so without this the top row's
    # labels land on the bottom row's title.
    fig.subplots_adjust(hspace=0.40)
    for ax in drawn:
        add_edge_bars(fig, ax, ct_color)

    # Placed from the laid-out figure, not at a fixed x. Each panel now carries TWO edge
    # strips, which reach further right than the single class strip did; a hardcoded 0.945
    # put the colorbar on top of them. Measuring after add_edge_bars keeps it clear of
    # whatever the strips actually occupy at this figure size and bucket count.
    right = max(a.get_position().x1 for a in fig.axes)
    cbar = fig.colorbar(im, cax=fig.add_axes([right + 0.012, 0.25, 0.013, 0.5]))
    cbar.set_label(label, fontsize=10)
    handles = [Patch(facecolor=col, label=name) for name, _, col in CLASSES]
    if args.metric == "r":
        handles.append(Patch(facecolor=GREY, label=f"|r| < {args.r_min:g}"))
    elif args.metric == "signed_max_z":
        handles.append(Patch(facecolor=GREY, label="n.s."))
    else:
        handles.append(Patch(facecolor=GREY, label="no significant gene"))
    # negative anchor: the receiver labels hang below the class strip, so the legend has
    # to clear them. bbox_inches="tight" grows the canvas to fit.
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=9, frameon=False, bbox_to_anchor=(0.46, -0.045))

    stem = args.out_stem or f"gitiii_cci_matrices_{args.metric}_{'-'.join(args.buckets)}"
    stem = str(out_dir / stem)
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    # one row per plotted cell, so the figure's numbers are inspectable. Derived
    # matrices land here rather than back in --in-dir: the inputs stay as the compute
    # job left them.
    rows = []
    for (cond, b), mat in mats.items():
        long = mat.stack().rename(args.metric).reset_index()
        long.insert(0, "bucket", b)
        long.insert(0, "condition", cond)
        long["greyed"] = masks[(cond, b)].ravel()
        rows.append(long)
    pd.concat(rows, ignore_index=True).to_csv(f"{stem}.csv", index=False)

    print(f"metric {args.metric}; Bonferroni |z| > {z_crit:.3f}; " f"range split {split:g} um; |r| cut {args.r_min:g}")
    for (cond, b), mat in mats.items():
        kept = int((~masks[(cond, b)]).sum())
        print(
            f"  {cond:>3} {b:>5}: {kept:>2}/{mat.size} pairs shown  "
            f"<- {os.path.relpath(sources[(cond, b)], args.in_dir)}"
        )
    print(f"\nFigure -> {stem}.png / .pdf")
    print(f"Plotted values -> {stem}.csv")

    # `datasets` is empty on purpose: this panel never opens the h5ad. It is drawn from
    # GITIII's saved per-condition tables, so those paths are the provenance that matters
    # and they go in `params`. A separate filename -- three analyses share this folder and
    # the default provenance.json belongs to cozi.py.
    cfg.write_provenance(
        FIGURE_ID,
        params={
            "tool": "GITIII",
            "in_dir": str(args.in_dir),
            "sources": {f"{cond}_{b}": str(path) for (cond, b), path in sources.items()},
            "metric": args.metric,
            "buckets": args.buckets,
            "r_min": args.r_min,
            "z_crit_bonferroni": z_crit,
            "range_split_um": split,
            "order": ORDER,
            "cell_type_colors": ct_color,
            "classes": {name: members for name, members, _ in CLASSES},
        },
        filename="provenance_gitiii.json",
    )


if __name__ == "__main__":
    main()
