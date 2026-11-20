"""CellAgentChat cell-type x cell-type interaction-count matrices (manuscript panel A).

One self-contained step: the small per-run CSVs in -> the figure out. It reads only
`fov_runs/<slide_fov>/cci_delta_<tag>/1_interaction_matrix.csv` (9x9 integers), so it
needs neither the container, nor R, nor the CellAgentChat package, nor the model
checkpoints. Plain numpy/pandas/matplotlib on a login node is enough.

Why it exists. The panel used to come out of `render_fov_panels.py`, which imports
CellAgentChat internals, monkey-patches `output_paths._project_root` and
`Communication._script_path`, and shells out to the package's `heatmaps.R`
(ComplexHeatmap) once per panel. That path reproduces only inside the Apptainer image,
breaks when several R sessions race for a temp dir, and gives no control over the colour
scale or the panel order. The arithmetic it plots, though, is already finished and saved
in those CSVs -- nothing here recomputes a CCI.

The layout deliberately mirrors `heatmaps.R` so the output drops into the same figure:
white->pink->red->brown heatmap interpolated in CIE L*a*b* (what `circlize::colorRamp2`
does by default), marginal bar plots of the per-receiver and per-sender totals and
cell-type colour strips on the left and bottom edges.

COLOURS. The cell-type strips and marginal bars use the shared melton25 palette from
`figures/config.yml`, NOT CellAgentChat's own `scPalette` (src/heatmaps.R), so this panel
colours Beta, Alpha, Ductal ... exactly as every other melton25 figure in the manuscript
does and can be read beside them. The heatmap ramp itself is left as heatmaps.R has it:
it encodes an interaction COUNT, not a cell type, and is the method's own convention.

ORIENTATION. `1_interaction_matrix.csv` is written by `bckground_distribution.save` as
`DataFrame.from_dict(dict1, orient="index").transpose()` where `dict1[sender][receiver]`,
so on disk rows are RECEIVERS and columns are SENDERS. `heatmaps.R` transposes it
(`data2 = t(data1)`) before plotting, which is why its rows are labelled "Source
(Sender)". This script does the same transpose -- do not drop it.

DELTA SEMANTICS. `abm.py:261`: "For long-range mode, a delta value less than 1 is used,
while for short-range mode, a delta value greater than 1 is employed." So delta = 10 is
the SHORT-range panel and delta = 0.1 the LONG-range one. The labels in the current
composite figure have the two delta numbers the wrong way round (the short-range panel is
annotated delta = 0.1 and the long-range one delta = 10); the titles written here are the
correct pairing.

SCALE. Default is `--scale panel`, which is what ComplexHeatmap does (breaks run from
each panel's own min to its own max) and what the published panel shows. Panels are then
NOT comparable to one another by colour -- the ND and T1D FOVs have different
microns-per-normalised-unit (see figures/nd_vs_t1d/normalized_distance_scale.csv), so raw
counts are not comparable across FOVs anyway; compare ranks and block structure, not
shades. `--scale shared` forces one scale over all panels if you want the contrast to be
read directly, at the cost of flattening the sparser panels.

Inputs are not stated here. The interaction matrices come from the benchmark tree
(a sibling of this repo, like `interscale/`) and every colour from `figures/config.yml`;
`--fov-root` overrides the former, and `src/repro_config.py` says why neither is a literal.

Run:

    python figures/SF_X_melton_CTxCT/CellAgentChat_cci.py
    python figures/SF_X_melton_CTxCT/CellAgentChat_cci.py --deltas 0.1 1 10   # + baseline
    python figures/SF_X_melton_CTxCT/CellAgentChat_cci.py --scale shared
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.ticker import MaxNLocator

matplotlib.use("Agg")

# The repo ROOT goes on sys.path, never REPO/"src": `src/wandb.py` would then be importable
# as top-level `wandb` and shadow the real package. The root is safe -- the repo's `wandb/`
# run-log directory is only a namespace portion, which a real installed package always beats.
REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

# Both trailing markers are needed. pyproject sets isort's float_to_top, which would hoist this
# import above the sys.path block three lines up, where src is not importable yet; the skip
# marker stops that, and the noqa silences ruff's module-level-import-not-at-top for the
# position that is correct here.
from src import load  # noqa: E402  # isort: skip


HERE = Path(__file__).resolve().parent

FIGURE_ID = "SF_X_melton_CTxCT"
DATASET = "melton25"

# The benchmark tree is a SIBLING of this repo, the same arrangement as `interscale/`.
# Derived rather than written out, so moving the pair of repos together keeps this working.
BENCHMARK_ROOT = REPO.parent / "benchmarks" / "CellAgentChat" / "cosmx_pancreas_run"

# slide_fov -> condition. 1_12 (ND) and 1_10 (T1D) are the two FOVs the per-FOV runs used;
# see run_log.md step "FOV-level ND vs T1D".
CONDITIONS = [("ND", "1_12"), ("T1D", "1_10")]

# delta value -> (directory tag, mode). Tags are how fov_cci.py named the output dirs.
DELTAS = {
    0.1: ("0p1", "long-range"),
    1.0: ("1", "baseline"),
    10.0: ("10", "short-range"),
}

# Canonical axis order, shared with render_fov_panels.py. abm.get_cluster_choices() is
# list(set(...)), so each run's own order is arbitrary and the panels would otherwise not
# be comparable cell-for-cell.
CANONICAL = ["Alpha", "Beta", "Endocrine", "Acinar", "Ductal", "Endothelial", "Fibroblasts", "Immune", "Mast"]

# heatmaps.R: col = c("White", "pink", "Red", "Brown"), i.e. R's colour names.
RAMP_HEX = ["#FFFFFF", "#FFC0CB", "#FF0000", "#A52A2A"]


# --------------------------------------------------------------------- colour ramp
# circlize::colorRamp2 interpolates in CIE L*a*b* by default, not in RGB. Doing the same
# here is what makes these panels match the existing R ones rather than merely resemble
# them: an RGB ramp through "pink" runs visibly lighter through the mid range.
def _srgb_to_lab(rgb):
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = lin @ m.T / np.array([0.95047, 1.0, 1.08883])
    d = 6 / 29
    f = np.where(xyz > d**3, np.cbrt(xyz), xyz / (3 * d**2) + 4 / 29)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], axis=1)


def _lab_to_srgb(lab):
    fy = (lab[:, 0] + 16) / 116
    fx = fy + lab[:, 1] / 500
    fz = fy - lab[:, 2] / 200
    d = 6 / 29
    f = np.stack([fx, fy, fz], axis=1)
    xyz = np.where(f > d, f**3, 3 * d**2 * (f - 4 / 29))
    xyz = xyz * np.array([0.95047, 1.0, 1.08883])
    m_inv = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
    lin = xyz @ m_inv.T
    rgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.clip(lin, 0, None) ** (1 / 2.4) - 0.055)
    return np.clip(rgb, 0, 1)


def lab_colormap(hex_colors, n=256):
    """Piecewise-linear ramp through `hex_colors` at evenly spaced stops, in L*a*b*."""
    anchors = np.array([matplotlib.colors.to_rgb(c) for c in hex_colors])
    lab = _srgb_to_lab(anchors)
    stops = np.linspace(0, 1, len(hex_colors))
    t = np.linspace(0, 1, n)
    interp = np.stack([np.interp(t, stops, lab[:, k]) for k in range(3)], axis=1)
    return ListedColormap(_lab_to_srgb(interp), name="cac_white_pink_red_brown")


CMAP = lab_colormap(RAMP_HEX)


# --------------------------------------------------------------------- data
def load_matrix(fov_root, fov, tag):
    """Sender x receiver counts in CANONICAL order, or None if that run is missing."""
    path = os.path.join(fov_root, fov, f"cci_delta_{tag}", "1_interaction_matrix.csv")
    if not os.path.exists(path):
        return None, path
    # On disk: rows = receiver, columns = sender (see ORIENTATION in the module docstring).
    df = pd.read_csv(path, index_col=0).T
    missing = set(df.index) - set(CANONICAL)
    if missing:
        raise ValueError(f"{path}: cell types not in CANONICAL: {sorted(missing)}")
    df = df.reindex(index=CANONICAL, columns=CANONICAL).fillna(0)
    df.index.name = "sender"
    df.columns.name = "receiver"
    return df, path


# --------------------------------------------------------------------- drawing
def draw_panel(fig, outer, mat, title, norm, show_cbar, ct_color, style):
    """One ComplexHeatmap-style panel inside the gridspec cell `outer`.

    Grid, matching heatmaps.R's annotation slots:
        .            | receiver totals |  .
        type strip   | heatmap         | sender totals
        .            | type strip      |  .
    """
    n = len(mat)
    gs = outer.subgridspec(
        3, 4, width_ratios=[0.07, 1.0, 0.34, 0.12], height_ratios=[0.34, 1.0, 0.07], wspace=0.06, hspace=0.06
    )
    ax_top = fig.add_subplot(gs[0, 1])
    ax_left = fig.add_subplot(gs[1, 0])
    ax_hm = fig.add_subplot(gs[1, 1])
    ax_right = fig.add_subplot(gs[1, 2])
    ax_bottom = fig.add_subplot(gs[2, 1])

    colors = [ct_color[ct] for ct in mat.index]

    # heatmap
    im = ax_hm.imshow(mat.values, cmap=CMAP, norm=norm, aspect="equal", interpolation="nearest")
    ax_hm.set_xticks([])
    ax_hm.set_yticks([])
    ax_hm.tick_params(length=0, pad=2)
    for spine in ax_hm.spines.values():
        spine.set_visible(False)

    # marginal totals. Top = column sums = interactions received per receiver type;
    # right = row sums = interactions sent per sender type. Same as anno_barplot(colSums)
    # / anno_barplot(rowSums) on the transposed matrix in heatmaps.R.
    recv = mat.sum(axis=0).values
    send = mat.sum(axis=1).values

    ax_top.bar(range(n), recv, color=colors, width=0.82)
    ax_top.set_xlim(-0.5, n - 0.5)
    ax_top.set_xticks([])
    ax_top.tick_params(axis="y", labelsize=7, length=2)
    ax_top.yaxis.set_major_locator(MaxNLocator(4, integer=True))
    ax_top.spines[["top", "right", "bottom"]].set_visible(False)
    # the panel title goes above the marginal bars, not above the heatmap, or it lands
    # inside the bar plot
    ax_top.set_title(title, pad=8, **style.title_kw)

    # barh with an inverted y axis so bar i sits on heatmap row i
    ax_right.barh(range(n), send, color=colors, height=0.82)
    ax_right.set_ylim(n - 0.5, -0.5)
    ax_right.set_yticks([])
    ax_right.tick_params(axis="x", labelsize=7, length=2, rotation=90)
    ax_right.xaxis.set_major_locator(MaxNLocator(3, integer=True))
    ax_right.spines[["top", "right", "left"]].set_visible(False)

    # cell-type strips. Drawn as literal RGB so each cell gets exactly its palette colour.
    rgb = np.array([matplotlib.colors.to_rgb(c) for c in colors])
    ax_left.imshow(rgb.reshape(n, 1, 3), aspect="auto", interpolation="nearest")
    ax_bottom.imshow(rgb.reshape(1, n, 3), aspect="auto", interpolation="nearest")
    ax_left.set_xticks([])
    ax_bottom.set_yticks([])
    # sender names go to the far left of the strip and receiver names below it, as
    # heatmaps.R places them (row_names_side = "left", outside left_annotation)
    ax_left.set_yticks(range(n))
    ax_left.set_yticklabels(mat.index, fontsize=9)
    ax_bottom.set_xticks(range(n))
    ax_bottom.set_xticklabels(mat.columns, rotation=90, fontsize=9)
    ax_bottom.tick_params(length=0, pad=2)
    for ax in (ax_left, ax_bottom):
        for spine in ax.spines.values():
            spine.set_visible(False)

    if show_cbar:
        ax_cb = fig.add_subplot(gs[1, 3])
        cbar = fig.colorbar(im, cax=ax_cb)
        cbar.set_label("Num of Interactions", fontsize=8)
        cbar.ax.tick_params(labelsize=7)
    return im


def main():
    """Draw the CellAgentChat interaction-count panels and write the numbers behind them."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--fov-root",
        type=Path,
        default=BENCHMARK_ROOT / "fov_runs",
        help="directory holding <slide_fov>/cci_delta_<tag>/ (default: the " "sibling benchmarks tree)",
    )
    p.add_argument("--out-dir", type=Path, default=None, help="where the panels go (default: the figure folder's img/)")
    p.add_argument(
        "--deltas",
        type=float,
        nargs="+",
        default=[10.0, 0.1],
        choices=sorted(DELTAS),
        help="delta values, in panel-row order",
    )
    p.add_argument(
        "--scale",
        choices=["panel", "shared"],
        default="panel",
        help="'panel' = each panel on its own min..max (ComplexHeatmap's "
        "behaviour, matches the published figure); 'shared' = one scale "
        "for all panels",
    )
    p.add_argument(
        "--out-stem",
        default=None,
        help="output basename; the default encodes --deltas so two panel " "configurations cannot overwrite each other",
    )
    p.add_argument("--dpi", type=int, default=300)
    args = p.parse_args()

    # rcParams land on construction, so every size/weight below follows figures/config.yml.
    cfg = load(start=Path(__file__).parent)
    style = cfg.style
    ct_color = style.cell_types(DATASET, keys=CANONICAL)  # raises if the palette lost a type

    out_dir = Path(args.out_dir) if args.out_dir is not None else cfg.fig_dir(FIGURE_ID) / "img"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"colours : {cfg.config_path} -> palettes.{DATASET}")
    print(f"in      : {args.fov_root}")
    print(f"out     : {out_dir}")

    mats, sources = {}, {}
    for delta in args.deltas:
        tag, _ = DELTAS[delta]
        for cond, fov in CONDITIONS:
            mat, path = load_matrix(args.fov_root, fov, tag)
            if mat is None:
                print(f"!! missing {path}")
                continue
            mats[(delta, cond)] = mat
            sources[(delta, cond)] = path

    if not mats:
        raise SystemExit(f"no interaction matrices found under {args.fov_root}")

    shared_norm = None
    if args.scale == "shared":
        allv = np.concatenate([m.values.ravel() for m in mats.values()])
        shared_norm = Normalize(vmin=float(allv.min()), vmax=float(allv.max()))

    nrow, ncol = len(args.deltas), len(CONDITIONS)
    fig = plt.figure(figsize=(6.4 * ncol, 5.4 * nrow))
    grid = fig.add_gridspec(nrow, ncol, wspace=0.46, hspace=0.42)

    rows = []
    for i, delta in enumerate(args.deltas):
        _, mode = DELTAS[delta]
        for j, (cond, fov) in enumerate(CONDITIONS):
            if (delta, cond) not in mats:
                continue
            mat = mats[(delta, cond)]
            norm = shared_norm or Normalize(vmin=float(mat.values.min()), vmax=float(mat.values.max()))
            title = f"{cond} (FOV {fov}) — {mode} (δ = {delta:g})"
            draw_panel(
                fig, grid[i, j], mat, title, norm, show_cbar=(args.scale == "panel"), ct_color=ct_color, style=style
            )
            # one row per plotted cell, so the figure's numbers are inspectable
            long = mat.stack().rename("n_interactions").reset_index()
            long.insert(0, "delta", delta)
            long.insert(0, "condition", cond)
            long.insert(2, "mode", mode)
            long.insert(3, "slide_fov", fov)
            rows.append(long)

    # the shared scale needs exactly one colorbar, placed after the panels are laid out
    if shared_norm is not None:
        # a dedicated figure-coordinate axes, not `ax=fig.axes`: the latter steals space
        # from every panel and shifts the strips out of line with their heatmaps.
        # bbox_inches="tight" grows the canvas to fit it.
        sm = plt.cm.ScalarMappable(norm=shared_norm, cmap=CMAP)
        cbar = fig.colorbar(sm, cax=fig.add_axes([0.97, 0.32, 0.011, 0.36]))
        cbar.set_label("Num of Interactions", fontsize=9)

    fig.text(0.015, 0.5, "Source (Sender)", rotation=90, va="center", fontsize=12)
    fig.suptitle("CellAgentChat — significant interactions per sender x receiver pair", y=0.985, **style.title_kw)

    stem = args.out_stem or ("cac_cci_matrices_delta_" + "-".join(DELTAS[d][0] for d in args.deltas))
    stem = str(out_dir / stem)
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    table = pd.concat(rows, ignore_index=True)
    table.to_csv(f"{stem}.csv", index=False)

    print(f"scale: {args.scale}")
    for (delta, cond), mat in mats.items():
        print(
            f"  {cond:>3} delta={delta:<4g} {DELTAS[delta][1]:>11}: "
            f"total={int(mat.values.sum()):>6}  max={int(mat.values.max()):>4}  "
            f"<- {os.path.relpath(sources[(delta, cond)], args.fov_root)}"
        )
    print(f"\nFigure -> {stem}.png / .pdf")
    print(f"Plotted values -> {stem}.csv")

    # `datasets` is empty on purpose: this panel never opens the h5ad. It is drawn from
    # CellAgentChat's saved interaction matrices, so those paths are the provenance that
    # matters and they go in `params`. A separate filename -- three analyses share this
    # folder and the default provenance.json belongs to cozi.py.
    cfg.write_provenance(
        FIGURE_ID,
        params={
            "tool": "CellAgentChat",
            "fov_root": str(args.fov_root),
            "sources": {f"{cond}_delta_{delta:g}": str(path) for (delta, cond), path in sources.items()},
            "conditions": dict(CONDITIONS),
            "deltas": args.deltas,
            "scale": args.scale,
            "canonical_order": CANONICAL,
            "cell_type_colors": ct_color,
        },
        filename="provenance_cellagentchat.json",
    )


if __name__ == "__main__":
    main()
