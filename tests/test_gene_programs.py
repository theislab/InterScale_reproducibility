"""Tests for ``src.gene_programs``, the local/global pathway enrichment panel.

No Enrichr call happens here: the frames are planted in Enrichr's own shape, so what is tested
is the part that can be wrong silently -- which terms survive the ranking, how the overlap is
read, and which side of the centre line a group lands on.

Run from the repo root::

    python -m pytest tests/test_gene_programs.py -q
"""

import sys
from pathlib import Path

import pytest

import numpy as np
import pandas as pd

import matplotlib

from src.gene_programs import plot_term_bars, top_terms

matplotlib.use("Agg")


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def enrichr_frame(terms, padj, overlap):
    """A frame shaped like ``gseapy.enrichr(...).results``, in no particular order."""
    return pd.DataFrame({"Term": terms, "Adjusted P-value": padj, "Overlap": overlap, "Odds Ratio": 1.0})


@pytest.fixture
def enrichment():
    """Two groups. `global` is far more significant, and each has one term that must be cut."""
    return {
        "local": enrichr_frame(["L weak", "L strong", "L middle"], [1e-2, 1e-8, 1e-5], ["3/1200", "8/120", "4/95"]),
        "global": enrichr_frame(["G weak", "G strong", "G middle"], [1e-3, 1e-18, 1e-9], ["4/510", "11/140", "7/62"]),
    }


def test_the_ranking_is_per_group_not_over_the_pool(enrichment):
    """Each group keeps its own best `n_top`, so a weakly enriched group still appears.

    Over the pool, global's terms would take every slot here and the panel would compare a
    group against nothing.
    """
    terms = top_terms(enrichment, n_top=2)
    assert terms.groupby("group").size().to_dict() == {"local": 2, "global": 2}
    assert set(terms.loc[terms["group"] == "local", "term"]) == {"L strong", "L middle"}
    assert "L weak" not in set(terms["term"])


def test_the_overlap_is_read_as_a_fraction(enrichment):
    """`gene_ratio` is Enrichr's `Overlap` text, 8/120, as a number."""
    terms = top_terms(enrichment, n_top=3).set_index("term")
    assert terms.loc["L strong", "gene_ratio"] == pytest.approx(8 / 120)
    assert terms.loc["G middle", "gene_ratio"] == pytest.approx(7 / 62)
    assert terms.loc["L strong", "overlap"] == "8/120"
    assert terms.loc["G strong", "neg_log10_padj"] == pytest.approx(18.0)


def test_an_adjusted_p_of_zero_is_refused_by_name(enrichment):
    """-log10(0) has no finite value, so the bar would have no length. Say which term."""
    enrichment["local"].loc[0, "Adjusted P-value"] = 0.0
    enrichment["local"].loc[0, "Term"] = "L zero"
    with pytest.raises(ValueError, match="L zero"):
        top_terms(enrichment, n_top=3)


def test_unusable_input_says_what_is_missing(enrichment):
    """An empty result and a renamed column each name themselves."""
    with pytest.raises(ValueError, match="local"):
        top_terms({"local": enrichment["local"].iloc[:0], "global": enrichment["global"]})
    renamed = enrichment["global"].rename(columns={"Overlap": "overlap"})
    with pytest.raises(KeyError, match="Overlap"):
        top_terms({"global": renamed})


def test_each_group_takes_its_own_side_of_the_centre_line(enrichment):
    """`left` bars run negative and `right` bars positive; the lengths stay the p-values."""
    terms = top_terms(enrichment, n_top=3)
    fig = plot_term_bars(terms, left="local", right="global")
    widths = {bar.get_y(): bar.get_width() for bar in fig.axes[0].patches}
    by_term = dict(zip(fig.axes[0].get_yticklabels(), sorted(widths)))  # label order == bar order
    for label, y in by_term.items():
        expected = float(terms.set_index("term").loc[label.get_text(), "neg_log10_padj"])
        sign = -1 if label.get_text().startswith("L") else 1
        assert widths[y] == pytest.approx(sign * expected)


def test_the_axis_labels_are_absolute_not_negative(enrichment):
    """The sign is a side of the plot, not a negative p-value, so no tick reads as one."""
    fig = plot_term_bars(top_terms(enrichment, n_top=3))
    fig.canvas.draw()
    labels = [t.get_text() for t in fig.axes[0].get_xticklabels() if t.get_text()]
    assert labels, "no x tick labels drawn"
    assert not any(label.startswith("-") or label.startswith("−") for label in labels)


def test_a_group_that_belongs_to_neither_side_is_refused(enrichment):
    """A third group has nowhere to go, and silently dropping it would lose terms."""
    terms = top_terms(enrichment, n_top=3)
    terms.loc[0, "group"] = "middle"
    with pytest.raises(ValueError, match="middle"):
        plot_term_bars(terms, left="local", right="global")


def test_the_colour_clip_touches_the_colour_only(enrichment):
    """Clipping stabilises the colour contrast; the reported ratio keeps its real value."""
    terms = top_terms(enrichment, n_top=3)
    assert terms["gene_ratio"].max() > 0.05
    fig = plot_term_bars(terms, clip_gene_ratio=0.05)
    assert terms["gene_ratio"].max() == pytest.approx(7 / 62), "the frame keeps the real ratio"
    colorbar = fig.axes[-1]
    assert "clipped at 0.05" in colorbar.get_ylabel()
    # the two bars above the clip get the same colour, which is what clipping means
    shades = {tuple(np.round(bar.get_facecolor(), 5)) for bar in fig.axes[0].patches}
    assert len(shades) < len(terms)


# ------------------------------------------------------------------------------------------
# the background the terms are read against
# ------------------------------------------------------------------------------------------


@pytest.fixture
def panel():
    """A 40-gene panel whose first 10 genes are near-silent, so they fail any min_frac."""
    rng = np.random.default_rng(0)
    X = rng.poisson(2.0, size=(200, 40)).astype(float)
    X[:, :10] = (rng.random((200, 10)) < 0.02) * 1.0
    return [f"G{i:02d}" for i in range(40)], X


def test_the_universe_is_the_filter_the_selection_ran(panel):
    """``selection_universe`` must drop exactly what ``get_genes_dim``'s min_frac drops.

    A background wider than the selection's filter is the error this function exists to stop:
    it credits the term list with genes the ranking could never have returned.
    """
    ad = pytest.importorskip("anndata")
    pytest.importorskip("interscale")
    from interscale.evaluation import get_genes_dim

    from src.gene_programs import selection_universe

    genes, X = panel
    adata = ad.AnnData(X=X.copy())
    adata.var_names = genes
    adata.layers["log1p_norm"] = np.log1p(X)
    adata.varm["seed0_local_std_gene_loadings"] = np.random.default_rng(1).normal(size=(40, 4))

    universe = selection_universe(adata, layer_key="log1p_norm", min_frac=0.2)
    assert set(universe.index) == set(genes[10:])
    assert (universe["sd"] > 0).all()

    selected = get_genes_dim(
        adata,
        "local",
        prefix="seed0",
        dims=[0, 1, 2, 3],
        n_top=5,
        X_layer="log1p_norm",
        min_frac=0.2,
        rank_by="loading_x_sd",
        plot=False,
    )
    assert set(selected.index) <= set(universe.index)


def test_a_selected_gene_outside_the_universe_is_refused(panel):
    """``require`` is the guard against reconstructing a filter the selection never ran."""
    ad = pytest.importorskip("anndata")
    pytest.importorskip("interscale")

    from src.gene_programs import selection_universe

    genes, X = panel
    adata = ad.AnnData(X=X.copy())
    adata.var_names = genes
    adata.layers["log1p_norm"] = np.log1p(X)

    with pytest.raises(ValueError, match="outside the universe"):
        selection_universe(adata, layer_key="log1p_norm", min_frac=0.99, require=genes[10:15])


# ------------------------------------------------------------------------------------------
# the two nulls
# ------------------------------------------------------------------------------------------


@pytest.fixture
def lists():
    """A universe of 60 genes, split into a 10-gene local list and a 12-gene global one."""
    universe = [f"G{i:02d}" for i in range(60)]
    return universe, universe[:10], universe[10:22]


def test_the_permutation_p_is_bounded_by_the_number_of_draws(lists):
    """A term holding the whole list cannot be beaten, so its p is 1/(n+1), never 0."""
    from src.gene_programs import permutation_null

    universe, local, _ = lists
    out = permutation_null(
        local,
        universe=universe,
        term_genes={"all": local, "none": universe[30:40]},
        n_permutations=200,
        seed=0,
    ).set_index("term")
    assert out.loc["all", "p_perm"] == pytest.approx(1 / 201)
    assert out.loc["none", "p_perm"] == 1.0  # 0 observed hits: every draw ties it
    assert out.loc["all", "observed"] == 10


def test_the_null_is_drawn_with_the_weights_the_ranking_uses(lists):
    """A gene of weight 0 is never drawn, which is also true of a gene of sd 0 in the ranking."""
    from src.gene_programs import permutation_null

    universe, local, _ = lists
    weights = np.ones(len(universe))
    weights[:20] = 0.0  # includes every gene of the term below
    out = permutation_null(
        local,
        universe=universe,
        term_genes={"unreachable": universe[:20]},
        weights=weights,
        n_permutations=100,
        seed=0,
    )
    assert out.loc[0, "null_mean"] == 0.0
    with pytest.raises(ValueError, match="non-zero weight"):
        permutation_null(
            local,
            universe=universe,
            term_genes={"t": local},
            weights=(np.arange(len(universe)) < 5).astype(float),
            n_permutations=10,
        )


def test_a_gene_outside_the_universe_is_refused(lists):
    """Drawing the null from a different set than the selection came from is not comparable."""
    from src.gene_programs import permutation_null

    universe, local, _ = lists
    with pytest.raises(ValueError, match="outside universe"):
        permutation_null(local + ["NOT_ON_THE_PANEL"], universe=universe, term_genes={"t": local}, n_permutations=10)


def test_the_contrast_puts_a_one_sided_term_on_its_side(lists):
    """The side is the higher hit rate, not the larger count."""
    from src.gene_programs import contrast_terms

    universe, local, glob = lists
    out = contrast_terms(
        local,
        glob,
        term_genes={"local_only": local, "global_only": glob, "both": local[:5] + glob[:6]},
    ).set_index("term")
    assert out.loc["local_only", "side"] == "local"
    assert out.loc["global_only", "side"] == "global"
    assert out.loc["local_only", "padj_contrast"] < 0.05
    assert out.loc["both", "padj_contrast"] > 0.05
    assert out.loc["both", "n_left"] == 5 and out.loc["both", "n_right"] == 6


def test_the_contrast_refuses_lists_that_share_a_gene(lists):
    """The two lists are the two halves of one background, so a gene in both counts twice."""
    from src.gene_programs import contrast_terms

    universe, local, glob = lists
    with pytest.raises(ValueError, match="share"):
        contrast_terms(local, glob + local[:1], term_genes={"t": local})


def test_an_untestable_term_is_dropped_before_the_fdr(lists):
    """min_hits keeps terms the two lists never hit out of the FDR denominator."""
    from src.gene_programs import contrast_terms

    universe, local, glob = lists
    out = contrast_terms(local, glob, term_genes={"missed": universe[40:50], "hit": local}, min_hits=1)
    assert list(out["term"]) == ["hit"]
