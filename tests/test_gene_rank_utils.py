"""Tests for ``src.gene_rank_utils``, the per-condition gene-rank comparison.

Run from the repo root::

    python -m pytest tests/test_gene_rank_utils.py -q
"""

import pytest

import numpy as np
import pandas as pd

import matplotlib

import anndata as ad

from src.gene_rank_utils import condition_rank_table, plot_condition_ranks

matplotlib.use("Agg")

CONDITIONS = ["ND", "T1D"]


@pytest.fixture
def cells():
    """200 cells, two conditions, two prediction layers; g0 is predicted well under ND only."""
    rng = np.random.default_rng(0)
    n_cells, n_genes = 200, 12
    x = rng.normal(1.0, 0.5, size=(n_cells, n_genes)).clip(0)
    obs = pd.DataFrame({"condition": pd.Categorical(np.repeat(CONDITIONS, n_cells // 2))})
    adata = ad.AnnData(x, obs=obs)
    adata.obs_names = [f"c{i}" for i in range(n_cells)]
    adata.var_names = [f"g{j}" for j in range(n_genes)]
    noise = rng.normal(0, 0.3, size=x.shape)
    adata.layers["local"] = x + noise
    adata.layers["global"] = x + 2 * noise
    # Gene g0 is predicted perfectly by the local decoder under ND only.
    nd = (obs["condition"] == "ND").to_numpy()
    adata.layers["local"][nd, 0] = x[nd, 0]
    adata.layers["local"][~nd, 0] = rng.normal(1.0, 0.5, size=(~nd).sum())
    return adata


def table_for(cells):
    """Rank the fixture's genes by r2 per condition."""
    return condition_rank_table(
        cells,
        CONDITIONS,
        metric="r2",
        condition_key="condition",
        layer_key=None,
        local_layer="local",
        global_layer="global",
    )


def test_table_has_one_rank_column_per_decoder_and_condition(cells):
    """The table has one rank column per decoder and condition, one row per gene."""
    table = table_for(cells)
    assert list(table.columns) == ["gene", "local ND", "global ND", "local T1D", "global T1D"]
    assert len(table) == cells.n_vars


def test_gene_predicted_well_in_one_condition_ranks_higher_there(cells):
    """A gene predicted well only under ND ranks higher under ND."""
    row = table_for(cells).set_index("gene").loc["g0"]
    assert row["local ND"] > row["local T1D"]


def test_plot_returns_one_panel_per_decoder(cells):
    """The figure has a local and a global panel, and the legend sits on the last one."""
    from src import load

    style = load().style
    fig = plot_condition_ranks(
        table_for(cells),
        CONDITIONS,
        "r2",
        palette={"ND": "#000000", "T1D": "#ffffff"},
        style=style,
        top_n=2,
    )
    assert len(fig.axes) == 2
    assert fig.axes[-1].get_legend() is not None
