"""Gene ranks compared between two conditions, per decoder.

:func:`interscale.evaluation.calculate_gene_ranks` ranks every gene over a set of cells for the
local and the global decoder. The functions here rank the genes inside each condition on its own
and plot one condition's ranks against the other's, so a gene far off the diagonal is predicted
well under one condition and poorly under the other. The legnini23 and melton25 gene-rank
notebooks both use them::

    from src.gene_rank_utils import condition_rank_table, plot_condition_ranks

    table = condition_rank_table(
        train, conditions, metric=metric, condition_key=condition_key,
        layer_key=data_cols["layer_key"],
        local_layer=f"{SEED}_y_pred_local", global_layer=f"{SEED}_y_pred_global",
    )
    fig = plot_condition_ranks(table, conditions, metric, palette=st.palette(DATA)["condition"],
                               style=st, top_n=TOP_N)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from interscale.evaluation import calculate_gene_ranks
from interscale.pl import COLOR_OTHER

import pandas as pd

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from anndata import AnnData

from src.figure_style import FigureStyle, INK_2

DECODERS = ("local", "global")


def condition_rank_table(
    cells: AnnData,
    conditions: Sequence[str],
    *,
    metric: str,
    condition_key: str,
    layer_key: str | None,
    local_layer: str,
    global_layer: str,
) -> pd.DataFrame:
    """Rank every gene inside each condition on its own, for both decoders.

    Parameters
    ----------
    cells
        Cells to rank over. Must carry both prediction layers and ``condition_key`` in ``obs``.
    conditions
        The two conditions to compare, in x, y order.
    metric
        Per-gene metric, one of ``interscale.evaluation._gene_rank_analysis.GENE_RANK_METRICS``.
    condition_key
        Column of ``cells.obs`` holding the condition.
    layer_key
        Layer with the normalized expression the predictions are scored against; ``None`` for ``X``.
    local_layer, global_layer
        Layers with the local and the global decoder's predictions.

    Returns
    -------
    pandas.DataFrame
        One row per gene, with a ``"<decoder> <condition>"`` rank column per combination. A higher
        rank means a better score.
    """
    table = None
    for condition in conditions:
        ranks = calculate_gene_ranks(
            cells[cells.obs[condition_key] == condition],
            layer_key=layer_key,
            layers_local_pred=local_layer,
            layers_global_pred=global_layer,
            metric=metric,
        )
        ranks = ranks[["gene", "Local Rank", "Global Rank"]].rename(
            columns={"Local Rank": f"local {condition}", "Global Rank": f"global {condition}"}
        )
        table = ranks if table is None else table.merge(ranks, on="gene", how="inner")
    return table


def plot_condition_ranks(
    table: pd.DataFrame,
    conditions: Sequence[str],
    metric: str,
    *,
    palette: Mapping[str, str],
    style: FigureStyle,
    top_n: int = 5,
) -> Figure:
    """Scatter one condition's gene ranks against the other's, one panel per decoder.

    Parameters
    ----------
    table
        The frame :func:`condition_rank_table` returns.
    conditions
        The two conditions, in x, y order.
    metric
        The metric the ranks come from, for the panel titles.
    palette
        Colour per condition, e.g. ``cfg.style.palette(DATA)["condition"]``.
    style
        The repo's figure style, ``cfg.style``, for title, label and legend fonts.
    top_n
        Genes labelled per direction and panel.

    Returns
    -------
    matplotlib.figure.Figure
        The local decoder on the left, the global one on the right.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    for ax, which in zip(axes, DECODERS):
        x_col, y_col = f"{which} {conditions[0]}", f"{which} {conditions[1]}"
        ax.scatter(table[x_col], table[y_col], alpha=0.5, color=COLOR_OTHER, label="all genes")

        # The rank difference is positive for genes the first condition predicts better, so its
        # two ends are the genes each condition predicts better.
        difference = table[x_col] - table[y_col]
        for condition, picks in (
            (conditions[0], table.loc[difference.nlargest(top_n).index]),
            (conditions[1], table.loc[difference.nsmallest(top_n).index]),
        ):
            colour = palette[condition]
            ax.scatter(picks[x_col], picks[y_col], color=colour, zorder=3, label=f"better in {condition}")
            for _, row in picks.iterrows():
                ax.annotate(
                    row["gene"],
                    xy=(row[x_col], row[y_col]),
                    xytext=(5, 5),
                    textcoords="offset points",
                    fontsize=style.label_fontsize,
                    color=colour,
                )

        lo, hi = table[[x_col, y_col]].to_numpy().min(), table[[x_col, y_col]].to_numpy().max()
        ax.plot([lo, hi], [lo, hi], linestyle="--", color=INK_2, alpha=0.6)
        ax.set_xlabel(f"rank - {conditions[0]}")
        ax.set_ylabel(f"rank - {conditions[1]}")
        ax.set_title(f"{which} decoder - {metric}", **style.title_kw)
    axes[-1].legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", **style.legend_kw)
    fig.tight_layout()
    return fig
