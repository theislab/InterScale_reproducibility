"""Two ablations of the attention net flow: shuffled cell-type LABELS and shuffled EXPRESSION.

Both ask whether the sender -> receiver structure read out of InterScale's attention is a
property of the tissue or of the aggregation that produces it. They cut at different depths:

labels
    The trained model is left alone. ``cell_type_coarse`` is permuted WITHIN each window and the
    net flow is recomputed from the same relevance matrix, so every window keeps its composition
    and the attention itself never changes -- only which cell carries which label. Produced by
    ``figures/SF_X_melton_flow_reproducibility/permutation_null.py``; this module only reads the
    CSVs it writes.
expression
    The MODEL is retrained. A growing fraction of cells has its whole expression profile swapped
    with another cell's while positions, labels, splits and windows stay where they are, so the
    attention is refitted on scrambled data. Produced by
    ``figures/SF_X_melton_flow_reproducibility/train_gex_shuffle.py``.

A label shuffle therefore tests the read-out and an expression shuffle tests the model. Neither
replaces the other: a flow that survives the label null may still be an artefact of the trained
attention, and a flow that decays under expression shuffling may still be a composition effect.

The plotting functions take their colours and colormaps as arguments rather than reading
``figures/config.yml`` themselves, so a caller passes ``cfg.style``'s values and this module
holds no appearance of its own.

Import with the REPO ROOT on ``sys.path``, never ``src/`` itself -- ``src/wandb.py`` shadows the
real ``wandb`` package from inside ``src/``.
"""

from __future__ import annotations

import json
import math
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "apply_permutation",
    "cell_type_signal",
    "flow_rows",
    "flows_from_rows",
    "label_null_matrices",
    "level_signal_table",
    "permutation_orders",
    "plot_level_matrices",
    "plot_observed_vs_null",
    "plot_sender_scores",
    "read_gex_levels",
    "read_label_null",
    "release_model",
    "relevance_without_graph",
    "significance_marks",
]

# The three quantities `permutation_null.py` tests, one CSV each per (arm, seed).
NULL_QUANTITIES = ("score", "pair", "shift")


# -- label permutation: reading what permutation_null.py wrote --------------------------------


def read_label_null(null_dir, arm, seed, quantity="score"):
    """One quantity's null table for one model, as written by ``permutation_null.py``.

    Parameters
    ----------
    null_dir : path
        ``figures/SF_X_melton_flow_reproducibility/null``.
    arm : {"cell", "gene"}
        Masking arm of the seed sweep the attention came from.
    seed : int
        Model seed within that arm.
    quantity : {"score", "pair", "shift"}
        ``score`` is the per-cell-type sender score (row mean of the all_samples net flow),
        ``pair`` the 36 upper-triangle net flow entries, ``shift`` the T1D-minus-ND sender score.

    Returns
    -------
    pandas.DataFrame
        Columns ``observed``, ``null_mean``, ``null_sd``, ``z``, ``p``, indexed by cell type
        (``score``, ``shift``) or by the ``(sender, receiver)`` pair (``pair``).

    """
    if quantity not in NULL_QUANTITIES:
        raise ValueError(f"quantity must be one of {NULL_QUANTITIES}, not {quantity!r}")
    path = null_dir / f"null_{quantity}_{arm}_{seed}.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} does not exist. Run\n"
            f"  python figures/SF_X_melton_flow_reproducibility/permutation_null.py "
            f"--arm {arm} --seed {seed}\n"
            "or submit run_permutation_null.sbatch, which runs all ten (arm, seed) pairs."
        )
    index = ["sender", "receiver"] if quantity == "pair" else [pd.read_csv(path, nrows=0).columns[0]]
    return pd.read_csv(path, index_col=index)


def label_null_matrices(pair_table, cell_types):
    """The ``pair`` table as three full sender x receiver matrices.

    ``permutation_null.py`` stores only the upper triangle, because net flow is antisymmetric
    (``agg.T - agg``) and the lower triangle is the same number with the opposite sign. The
    observed and null-mean matrices are filled back that way; the p-value matrix is filled
    symmetrically, since a pair is one test whichever way round it is written.

    Returns
    -------
    dict of pandas.DataFrame
        ``{"observed": ..., "null_mean": ..., "p": ...}``, all indexed and columned by
        ``cell_types``.

    """
    position = {cell_type: i for i, cell_type in enumerate(cell_types)}
    out = {}
    for column, antisymmetric in (("observed", True), ("null_mean", True), ("p", False)):
        matrix = np.zeros((len(cell_types), len(cell_types)))
        for (sender, receiver), value in pair_table[column].items():
            i, j = position[sender], position[receiver]
            matrix[i, j] = value
            matrix[j, i] = -value if antisymmetric else value
        if not antisymmetric:
            np.fill_diagonal(matrix, np.nan)  # a cell type is not tested against itself
        out[column] = pd.DataFrame(matrix, index=cell_types, columns=cell_types)
    return out


def significance_marks(p_values, cutoffs=(0.05, 0.01), marks=("*", "**"), blank="ns"):
    """Stars per entry of a p-value table, as a frame of the same shape.

    The default cutoffs stop at 0.01 on purpose. An empirical p from ``n`` permutations cannot
    fall below ``1 / (n + 1)``, so with the 100 permutations ``permutation_null.py`` draws the
    smallest attainable p is 0.0099 and a ``p < 0.001`` star could never be awarded however
    strong the effect. Pass a longer ``cutoffs``/``marks`` pair after running more permutations.
    """
    if len(cutoffs) != len(marks):
        raise ValueError("cutoffs and marks must have the same length")
    values = np.asarray(p_values, dtype=float)
    out = np.full(values.shape, blank, dtype=object)
    for cutoff, mark in zip(cutoffs, marks, strict=True):  # strictest cutoff last, so it wins
        out[values < cutoff] = mark
    out[np.isnan(values)] = ""
    if isinstance(p_values, pd.DataFrame):
        return pd.DataFrame(out, index=p_values.index, columns=p_values.columns)
    return pd.Series(out, index=p_values.index)


def plot_observed_vs_null(matrices, cmap, titles=("Observed", "Label-shuffled null"), figsize=(13, 5.2)):
    """Observed net flow beside the null mean, on ONE shared colour scale, with stars.

    The shared scale is the point of the figure: the null mean is what the same aggregation
    returns when only the labels are scrambled, so the two panels are directly comparable and a
    blank right-hand panel is the result rather than a plotting choice.

    Parameters
    ----------
    matrices : dict
        Output of :func:`label_null_matrices`.
    cmap : str or matplotlib.colors.Colormap
        Divergent colormap. Pass ``cfg.style.attention_cmap``, the key every attention matrix reads.

    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    limit = float(np.nanmax(np.abs(matrices["observed"].to_numpy()))) or 1.0
    annot = significance_marks(matrices["p"])
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)
    panels = [(titles[0], "observed", annot), (titles[1], "null_mean", None)]
    for ax, (title, key, marks) in zip(axes, panels, strict=True):
        sns.heatmap(
            matrices[key],
            ax=ax,
            cmap=cmap,
            center=0,
            vmin=-limit,
            vmax=limit,
            annot=marks,
            fmt="",
            annot_kws={"fontsize": 7},
            cbar=ax is axes[-1],  # one bar for both: the shared scale is what makes them comparable
            cbar_kws={"label": "Net flow"},
            square=True,
        )
        ax.set_title(title)
        ax.set_xlabel("Receiver")
    axes[0].set_ylabel("Sender")
    fig.tight_layout()
    return fig, axes


def plot_sender_scores(score_table, colors, figsize=(8, 4.2), null_label="Null mean +/- SD"):
    """Observed sender score per cell type against the band the label shuffle produces.

    One bar per cell type in its own colour, with the null's mean +/- SD drawn as a grey band
    around zero-ish values and the empirical p printed above each bar. A bar that leaves the band
    is a direction the window's composition alone does not produce.
    """
    import matplotlib.pyplot as plt

    table = score_table.sort_values("observed")
    x = np.arange(len(table))
    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(x, table["observed"], color=[colors[c] for c in table.index], width=0.68, zorder=3)
    ax.errorbar(
        x,
        table["null_mean"],
        yerr=table["null_sd"],
        fmt="_",
        color="0.35",
        markersize=14,
        capsize=4,
        linewidth=1.2,
        label=null_label,
        zorder=4,
    )
    for xi, (value, p) in enumerate(zip(table["observed"], table["p"], strict=True)):
        offset = 0.02 * np.nanmax(np.abs(table["observed"]))
        ax.text(
            xi,
            value + (offset if value >= 0 else -offset),
            f"p={p:.3f}",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=7,
        )
    ax.axhline(0, color="0.2", linewidth=0.8, zorder=2)
    ax.set_xticks(x, table.index, rotation=45, ha="right")
    ax.set_ylabel("Sender score")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig, ax


# -- expression permutation: building the levels ----------------------------------------------


def permutation_orders(n_obs, levels_pct, seed):
    """Row order of the expression matrix at each level: row ``i`` takes the profile of ``order[i]``.

    One fixed shuffling of all cells serves every level and a level selects the first ``n`` of it,
    so the cells selected at one level are a subset of those selected at the next and the levels
    form a series rather than independent draws. A selected cell can still draw its own row, so a
    level moves one to three fewer cells than it selected. Level 0 is the untouched data.

    A level's own shuffle comes from a stream seeded by ``(seed, pct)``, not from one stream read
    level by level. That is what lets one SLURM task train one level: asked for level 50 alone, a
    task gets the same order it would get in a run of the whole series. Drawing them in sequence
    instead would make every level depend on which levels preceded it in the call.

    Parameters
    ----------
    n_obs : int
        Number of cells, AFTER whatever filtering training applied.
    levels_pct : sequence of int
        Percentages in 0..100, increasing. Any subset of the series is a valid call.
    seed : int
        Seeds the pool and, with the level, each level's draw.

    Returns
    -------
    dict
        ``{pct: ndarray of row indices}``.

    """
    levels_pct = list(levels_pct)
    if levels_pct != sorted(set(levels_pct)) or not all(0 <= pct <= 100 for pct in levels_pct):
        raise ValueError(f"levels_pct must be increasing percentages in 0..100, got {levels_pct}")
    # The pool is seeded by `seed` alone, so which cells move at a level does not depend on the
    # other levels in the call -- that is what keeps the subsets nested across separate runs.
    pool = np.random.default_rng(seed).permutation(n_obs)
    orders = {}
    for pct in levels_pct:
        order = np.arange(n_obs)
        n_drawn = int(round(pct / 100 * n_obs))
        if n_drawn >= 2:
            drawn = pool[:n_drawn]
            order[drawn] = np.random.default_rng([seed, pct]).permutation(drawn)
        orders[pct] = order
    return orders


def apply_permutation(adata, order, layer_key):
    """A lean AnnData whose expression rows are permuted; obs, var and obsm stay in place.

    Only ``X`` and ``layer_key`` are carried over. melton25_pp's two donor-normalised layers are
    dense and ~1 GB each, and node_reg reads neither, so copying them would triple the memory a
    level needs for nothing.

    Permuting the already-normalised layer is equivalent to permuting the raw counts and
    renormalising: a whole profile moves together with its own library size, and
    ``normalize_total``'s target (the median library size) is a property of the multiset of
    library sizes, which a row permutation does not change. Doing it this way makes level 0 the
    untouched data bit for bit, rather than the data put through a second normalisation.
    """
    import anndata as ad

    if adata.X is None:
        raise ValueError(
            "adata.X is None. Under anndata 0.13 a loop over adata.layers yields a trailing None, "
            "its alias for X, so `del adata.layers[key]` over that loop deletes X."
        )
    out = ad.AnnData(
        X=adata.X[order].copy(),
        obs=adata.obs.copy(),
        var=adata.var.copy(),
        obsm={key: np.asarray(value)[:].copy() for key, value in adata.obsm.items()},
        uns=dict(adata.uns),
    )
    out.layers[layer_key] = adata.layers[layer_key][order].copy()
    return out


# -- expression permutation: the per-level flow tables ----------------------------------------


def flow_rows(level_pct, flows, run_id=None):
    """Long-form rows of one level's net flow matrices, one row per (condition, sender, receiver)."""
    return [
        {
            "level_pct": level_pct,
            "run_id": run_id,
            "condition": str(condition),
            "sender": sender,
            "receiver": receiver,
            "net_flow": float(matrices["mean"].loc[sender, receiver]),
            "net_flow_std": float(matrices["std"].loc[sender, receiver]),
        }
        for condition, matrices in flows.items()
        for sender in matrices["mean"].index
        for receiver in matrices["mean"].columns
    ]


def read_gex_levels(out_dir):
    """Every retrained level that is on disk, from the per-level files ``train_gex_shuffle.py`` writes.

    Parameters
    ----------
    out_dir : path
        ``figures/SF_X_melton_flow_reproducibility/gex_shuffle``.

    Returns
    -------
    flows : dict
        ``flows[level_pct][condition]`` with the ``mean`` and ``std`` net flow matrices.
    manifest : pandas.DataFrame
        One row per level: wandb run id, checkpoint artifact, epochs trained, minutes, and the
        sweep the config came from. Indexed by ``level_pct``.

    """
    out_dir = Path(out_dir)
    by_level = sorted(out_dir.glob("net_flow_*.csv"), key=lambda p: int(p.stem.rsplit("_", 1)[-1]))
    if not by_level:
        raise FileNotFoundError(
            f"no net_flow_*.csv in {out_dir}. Train the levels first:\n"
            "  sbatch figures/SF_X_melton_flow_reproducibility/run_train_gex_shuffle.sbatch"
        )
    flows = flows_from_rows(pd.concat([pd.read_csv(p) for p in by_level], ignore_index=True))
    manifest = pd.DataFrame(
        [json.loads(p.read_text()) for p in sorted(out_dir.glob("manifest_*.json"), key=lambda p: p.stat().st_mtime)]
    )
    return flows, manifest.set_index("level_pct").sort_index()


def flows_from_rows(rows):
    """The inverse of :func:`flow_rows`: ``flows[level][condition]`` holds ``mean`` and ``std``."""
    flows = {}
    for (level_pct, condition), part in rows.groupby(["level_pct", "condition"]):
        flows.setdefault(int(level_pct), {})[condition] = {
            "mean": part.pivot(index="sender", columns="receiver", values="net_flow"),
            "std": part.pivot(index="sender", columns="receiver", values="net_flow_std"),
        }
    return flows


def cell_type_signal(mean):
    """Aggregate absolute net flow one cell type carries, as sender and as receiver.

    Halved, so the nine cell types' values add up to the total absolute flow of the matrix rather
    than to twice it: an antisymmetric matrix holds every pair once in each triangle.
    """
    absolute = np.abs(mean.to_numpy(dtype=float))
    return pd.Series((np.nansum(absolute, axis=0) + np.nansum(absolute, axis=1)) / 2, index=mean.index)


def level_signal_table(flows):
    """``level_pct``, ``condition``, ``cell_type``, ``signal`` for every level and condition."""
    return pd.DataFrame(
        [
            {"level_pct": int(level_pct), "condition": condition, "cell_type": cell_type, "signal": float(value)}
            for level_pct, by_condition in sorted(flows.items())
            for condition, matrices in by_condition.items()
            for cell_type, value in cell_type_signal(matrices["mean"]).items()
        ]
    )


def plot_level_matrices(flows, condition, cmap, levels=None, n_cols=3, title=None, title_kw=None):
    """One net flow heatmap per permutation level, all on one shared colour scale.

    A fading panel means a fading flow; the shared scale is what makes that readable.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    levels = sorted(flows) if levels is None else list(levels)
    matrices = {pct: flows[pct][condition]["mean"] for pct in levels}
    limit = max(float(np.nanmax(np.abs(m.to_numpy(dtype=float)))) for m in matrices.values()) or 1.0
    n_rows = math.ceil(len(levels) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.4 * n_cols, 4.2 * n_rows), squeeze=False, layout="constrained")
    flat = axes.ravel()
    for position, (ax, pct) in enumerate(zip(flat, levels, strict=False)):
        sns.heatmap(
            matrices[pct],
            ax=ax,
            cmap=cmap,
            center=0,
            vmin=-limit,
            vmax=limit,
            cbar=False,
            square=True,
            xticklabels=True,
            yticklabels=True,
        )
        ax.set_title("0%, reference" if pct == 0 else f"{pct}% permuted")
        # Explicit, because seaborn rotates long tick labels on its own and stacks them unreadably.
        ax.set_xticks(ax.get_xticks(), matrices[pct].columns, rotation=60, ha="right", rotation_mode="anchor")
        ax.set_yticks(ax.get_yticks(), matrices[pct].index, rotation=0)
        ax.set_xlabel("Receiver" if position >= len(levels) - n_cols else "")
        ax.set_ylabel("Sender" if position % n_cols == 0 else "")
    for ax in flat[len(levels) :]:
        ax.set_visible(False)
    mappable = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-limit, limit))
    fig.colorbar(mappable, ax=axes, shrink=0.6, pad=0.02, label="Net flow")
    if title:
        # Centred and in the style's title size: left-aligned at default size it read as a stray
        # caption next to the panel titles, which carry axes.titlesize from figures/config.yml.
        fig.suptitle(title, **(title_kw or {}))
    return fig, axes


def plot_signal_curves(signal, colors, condition="all_samples", figsize=(7.5, 5)):
    """Aggregate absolute net flow against the permutation level, one line per cell type.

    A cell type whose flow rests on the spatial arrangement of expression should lose signal as
    the permutation grows. A flat line says the flow does not depend on where expression sits.
    """
    import matplotlib.pyplot as plt

    part = signal[signal["condition"] == condition]
    levels = sorted(part["level_pct"].unique())
    fig, ax = plt.subplots(figsize=figsize)
    for cell_type, group in part.groupby("cell_type"):
        group = group.sort_values("level_pct")
        ax.plot(group["level_pct"], group["signal"], marker="o", color=colors[cell_type], label=cell_type)
    ax.set_xticks(levels, [f"{pct}%" for pct in levels])
    ax.set_xlabel("Cells whose expression profile was permuted")
    ax.set_ylabel("Aggregate absolute net flow")
    ax.set_ylim(bottom=0)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False, fontsize=8, title="Cell type")
    fig.tight_layout()
    return fig, ax


# -- retraining plumbing: what one level must release before the next starts -------------------


@contextmanager
def relevance_without_graph():
    """Compute the attention relevance without recording it for autograd.

    ``SelfAttentionRelevance.generate_relevance`` updates its matrix in place from maps that still
    require gradients, which makes the matrix part of its own autograd graph: a reference cycle
    inside torch that Python's garbage collector cannot free, holding every window's whole graph
    alive. Nothing differentiates the relevance, so detaching the maps gives the same values. Left
    alone, memory grows with every level until the job is killed.
    """
    from interscale.tl.self_attn_relevance import SelfAttentionRelevance

    avg_heads = SelfAttentionRelevance.avg_heads
    SelfAttentionRelevance.avg_heads = staticmethod(lambda attn_map, grad: avg_heads(attn_map.detach(), grad.detach()))
    try:
        yield
    finally:
        SelfAttentionRelevance.avg_heads = staticmethod(avg_heads)


def release_model(model):
    """Drop what outlives a trained model: the class-level AnnData stores and the kept attention.

    The model classes keep every AnnData they were ``_setup_anndata``'d with in a class-level
    dict, and the attention layers keep the last window's maps. Both survive ``del model``, so a
    loop over levels holds every level's data at once without this.
    """
    type(model)._setup_adata_manager_store.clear()
    type(model)._per_instance_manager_store.clear()
    for module in model.module.modules():
        for name in ("attn_output", "attn_output_weights", "attn_gradients"):
            if hasattr(module, name):
                setattr(module, name, None)
