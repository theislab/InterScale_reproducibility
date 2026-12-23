"""Tests for the dimension-vs-genes panel in ``src.decoder_stability``.

What can go wrong here is silent: the row looks right whichever column of the embedding it
drew, whichever slide it drew it on, and whichever gene ended up under which title. So the
data is planted and every panel is read back off the axes:

- dimension 2 is ``3*G0 - G1`` exactly, so its panel must equal that column and the two gene
  panels must equal those two genes;
- slide A holds 40 of the 60 cells, so a panel with 60 points means the sample filter missed;
- the dimension index is 0-based, the same convention ``dim_embedding_adata`` writes.

Run from the repo root::

    python -m pytest tests/test_decoder_stability_plots.py -q
"""

import sys
from pathlib import Path

import pytest

import numpy as np
import pandas as pd

import matplotlib

import anndata as ad

from src.decoder_stability import _color_limits, plot_dim_top_genes_spatial

matplotlib.use("Agg")


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


GENES = ["G0", "G1", "G2", "G3"]
LAYER = "expr"
PREFIX = 7
N_A = 40  # cells on slide A
N_B = 20


def make_adata(n_a=N_A, n_b=N_B):
    """Cells on two slides; ``7_local_emb[:, 2]`` is ``3*G0 - G1`` and nothing else."""
    rng = np.random.default_rng(0)
    n = n_a + n_b
    expr = rng.gamma(2.0, 1.0, size=(n, len(GENES)))
    a = ad.AnnData(X=expr.copy())
    a.var_names = GENES
    a.layers[LAYER] = expr
    a.obs["slide"] = pd.Categorical(["A"] * n_a + ["B"] * n_b)
    a.obsm["spatial"] = rng.uniform(0, 100, size=(n, 2))

    Z = rng.normal(size=(n, 5))
    Z[:, 2] = 3.0 * expr[:, 0] - expr[:, 1]
    a.obsm[f"{PREFIX}_local_emb"] = Z
    return a


@pytest.fixture
def adata():
    """The planted object at its default size: 40 cells on slide A, 20 on slide B."""
    return make_adata()


@pytest.fixture
def loadings():
    """One seed's gene-set frame: gene x dim, signed scores, columns labelled ``str(dim)``."""
    return pd.DataFrame({"2": [0.9, -0.6, 0.2, np.nan], "4": [0.1, 0.1, 0.1, 0.1]}, index=GENES)


def data_axes(fig):
    """The panel axes, left to right. ``fig.axes`` also holds one colorbar axes per panel."""
    return [ax for ax in fig.axes if ax.get_label() != "<colorbar>"]


def panel_values(ax):
    """The per-cell colour values squidpy handed to the scatter on this axes."""
    mappable = [c for c in ax.collections if c.get_array() is not None]
    assert mappable, "no colour-mapped scatter on this axes"
    return np.sort(np.asarray(mappable[0].get_array(), dtype=float))


def test_each_panel_carries_the_quantity_its_title_claims(adata, loadings):
    """The dimension panel draws the dimension, and each gene panel draws the gene it names."""
    fig, table = plot_dim_top_genes_spatial(
        adata, 2, loadings, prefix=PREFIX, n_genes=2, layer_key=LAYER, sample="A", sample_key="slide"
    )
    axes = data_axes(fig)
    assert len(axes) == 3, "one dimension panel and two gene panels"

    on_a = adata.obs["slide"].to_numpy() == "A"
    expected_dim = np.sort(adata.obsm[f"{PREFIX}_local_emb"][on_a, 2])
    np.testing.assert_allclose(panel_values(axes[0]), expected_dim)

    # G0 first, G1 second: the frame's |score| order, not var_names order.
    assert list(table["gene"]) == ["G0", "G1"]
    for ax, gene in zip(axes[1:], ["G0", "G1"], strict=True):
        expected = np.sort(adata[on_a, gene].layers[LAYER].ravel())
        np.testing.assert_allclose(panel_values(ax), expected)


def test_the_dimension_index_is_zero_based(adata, loadings):
    """``dim=2`` is the third column of the embedding, the convention dim_embedding_adata writes."""
    Z = adata.obsm[f"{PREFIX}_local_emb"]
    for dim in (0, 2):
        frame = loadings.rename(columns={"2": str(dim)})
        fig, _ = plot_dim_top_genes_spatial(adata, dim, frame, prefix=PREFIX, n_genes=1, layer_key=LAYER)
        drawn = panel_values(data_axes(fig)[0])
        np.testing.assert_allclose(drawn, np.sort(Z[:, dim]))


def test_sample_restricts_the_cells_and_the_correlation(adata, loadings):
    """Only the named slide is drawn, and the reported r is computed over those cells alone."""
    _, table = plot_dim_top_genes_spatial(
        adata, 2, loadings, prefix=PREFIX, n_genes=1, layer_key=LAYER, sample="A", sample_key="slide"
    )
    assert table["n_cells"].unique().tolist() == [N_A]

    on_a = adata.obs["slide"].to_numpy() == "A"
    expected_r = np.corrcoef(adata[on_a, "G0"].layers[LAYER].ravel(), adata.obsm[f"{PREFIX}_local_emb"][on_a, 2])[0, 1]
    assert table.loc[0, "pearson_r"] == pytest.approx(expected_r)
    # The planted dimension is 3*G0 - G1, so G0 must correlate with it strongly and positively.
    assert expected_r > 0.5


def test_n_genes_truncates_a_frame_but_never_an_explicit_list(adata, loadings):
    """The ranking happens here only for a frame; a list the caller chose is drawn in full."""
    fig, table = plot_dim_top_genes_spatial(adata, 2, loadings, prefix=PREFIX, n_genes=1, layer_key=LAYER)
    assert len(table) == 1

    fig, table = plot_dim_top_genes_spatial(adata, 2, ["G0", "G1", "G2"], prefix=PREFIX, n_genes=1, layer_key=LAYER)
    assert list(table["gene"]) == ["G0", "G1", "G2"]
    assert table["loading"].isna().all(), "a bare gene list has no loading to report"


def test_a_series_is_drawn_in_the_order_given(adata):
    """A gene -> loading Series keeps its order, so a ranking computed earlier is not redone."""
    series = pd.Series({"G2": -0.3, "G0": 0.9})
    _, table = plot_dim_top_genes_spatial(adata, 2, series, prefix=PREFIX, layer_key=LAYER)
    assert list(table["gene"]) == ["G2", "G0"]
    assert list(table["loading"]) == [-0.3, 0.9]


def test_the_embedding_key_is_named_by_prefix_which_or_outright(adata, loadings):
    """``prefix``/``which`` build the obsm key; ``emb_key`` replaces it; a wrong key names itself."""
    adata.obsm["custom_emb"] = adata.obsm[f"{PREFIX}_local_emb"]
    _, table = plot_dim_top_genes_spatial(adata, 2, loadings, emb_key="custom_emb", n_genes=1, layer_key=LAYER)
    assert len(table) == 1

    with pytest.raises(KeyError, match="99_local_emb"):
        plot_dim_top_genes_spatial(adata, 2, loadings, prefix=99, layer_key=LAYER)
    with pytest.raises(KeyError, match=f"{PREFIX}_global_emb"):
        plot_dim_top_genes_spatial(adata, 2, loadings, prefix=PREFIX, which="global", layer_key=LAYER)


def test_bad_inputs_say_what_is_wrong(adata, loadings):
    """Each rejection names the offending value, not just its type."""
    with pytest.raises(IndexError, match="out of range"):
        plot_dim_top_genes_spatial(adata, 9, loadings, prefix=PREFIX, layer_key=LAYER)
    with pytest.raises(KeyError, match="NOPE"):
        plot_dim_top_genes_spatial(adata, 2, ["NOPE"], prefix=PREFIX, layer_key=LAYER)
    with pytest.raises(ValueError, match="no cells with slide"):
        plot_dim_top_genes_spatial(adata, 2, loadings, prefix=PREFIX, sample="C", sample_key="slide", layer_key=LAYER)
    with pytest.raises(ValueError, match="local.*global"):
        plot_dim_top_genes_spatial(adata, 2, loadings, prefix=PREFIX, which="middle", layer_key=LAYER)


def test_a_signed_quantity_gets_symmetric_colour_limits():
    """A dimension is clipped symmetrically so the colour zero is the value zero."""
    values = np.array([-4.0, -1.0, 0.0, 1.0, 2.0])
    vmin, vmax, order = _color_limits(values, center=True, pct=100)
    assert vmin == -vmax == -4.0
    # strongest drawn last, so a weak cell never hides a strong one
    assert values[order[-1]] == -4.0

    vmin, vmax, _ = _color_limits(np.array([0.0, 1.0, 5.0]), center=False, pct=100)
    assert (vmin, vmax) == (0.0, 5.0)


def dot_area(fig):
    """The scatter's dot area, in points squared, off the first panel."""
    ax = data_axes(fig)[0]
    collection = next(c for c in ax.collections if c.get_array() is not None)
    return float(np.unique(collection.get_sizes())[0])


def test_the_dot_size_follows_the_panel_not_the_cell_count(loadings):
    """The default dot area is a share of the panel, so one slide is not drawn at 25x the rest.

    squidpy's own rule is ``120000 / n_obs`` of the object it is handed. This function hands it
    one slide, so that rule sizes the dots by how many cells the slide happens to hold and a
    small slide comes out with enormous dots. Here the panel sets the size: quadrupling the
    panel area quadruples the dot area.
    """
    # 2000 cells on the slide, so the panel rule sits inside its clip range at both sizes.
    dense = make_adata(n_a=2000)
    kw = {"prefix": PREFIX, "n_genes": 1, "layer_key": LAYER, "sample": "A", "sample_key": "slide"}
    small, _ = plot_dim_top_genes_spatial(dense, 2, loadings, panel_size=1.5, **kw)
    large, _ = plot_dim_top_genes_spatial(dense, 2, loadings, panel_size=3.0, **kw)
    assert dot_area(large) == pytest.approx(4 * dot_area(small), rel=0.02)
    assert dot_area(small) != pytest.approx(120000 / 2000), "squidpy's default, not this one"

    explicit, _ = plot_dim_top_genes_spatial(dense, 2, loadings, size=7.5, **kw)
    assert dot_area(explicit) == pytest.approx(7.5)


class StubStyle:
    """Stand-in for FigureStyle: the two colormaps this panel reads off it."""

    loadings_cmap = "PiYG"
    continuous_cmap = "magma"


def cmap_name(ax):
    """The colormap of the scatter on this axes."""
    return next(c for c in ax.collections if c.get_array() is not None).get_cmap().name


def test_the_dimension_takes_the_loadings_colormap(adata, loadings):
    """The dimension is drawn in the map the loading heatmap uses, the genes in the continuous one.

    Both are read off the style rather than named here, so a figure cannot show the same signed
    quantity in two different divergent maps.
    """
    fig, _ = plot_dim_top_genes_spatial(
        adata, 2, loadings, prefix=PREFIX, n_genes=1, layer_key=LAYER, style=StubStyle()
    )
    dim_ax, gene_ax = data_axes(fig)
    assert cmap_name(dim_ax) == "PiYG"
    assert cmap_name(gene_ax) == "magma"

    override, _ = plot_dim_top_genes_spatial(
        adata, 2, loadings, prefix=PREFIX, n_genes=1, layer_key=LAYER, style=StubStyle(), dim_cmap="RdBu_r"
    )
    assert cmap_name(data_axes(override)[0]) == "RdBu_r"
