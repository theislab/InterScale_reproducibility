"""Pathway enrichment of the local and global gene sets, and the panel it is read from.

The analysis started in ``notebooks/exploration/legnini_23/Gene_loadings_analysis.ipynb``:
take the genes a decoder selects and the other does not, test each list for enriched terms,
and read the two sets of terms against each other. Two melton notebooks hold their own copy of
the same code, which is why it lives here rather than in a fourth notebook.

What this module does NOT do is run the enrichment. The query is the analysis -- which gene
list, which library, which organism, which background -- so it stays visible in the
notebook::

    import gseapy as gp
    from src.decoder_stability import local_global_split
    from src.gene_programs import contrast_terms, permutation_null, plot_term_bars, selection_universe, top_terms

    split = local_global_split(loadings["local"], loadings["global"])
    universe = selection_universe(adata, layer_key=LAYER, min_frac=MIN_FRAC,
                                  require=split["unique_local"] + split["unique_global"])
    library = gp.get_library(GENE_SET_LIBRARY, organism=ORGANISM)       # cut to the panel in the notebook
    enrich = {
        which: gp.enrich(
            gene_list=split[f"unique_{which}"], gene_sets=library,
            background=universe.index.tolist(), outdir=None,
        ).results
        for which in ("local", "global")
    }
    terms = top_terms(enrich, n_top=N_TOP_TERMS)
    fig = plot_term_bars(terms, style=cfg.style)

Three things make the result a statement about *this* experiment rather than about a genome:

* The background is the panel genes the selection could have picked, which
  :func:`selection_universe` reconstructs, and each term is cut down to those genes.
  ``gp.enrichr`` tests against a genome-wide background instead, which on a targeted panel
  makes every adjusted p-value optimistic and lets a term the panel measures once come out
  significant.
* :func:`permutation_null` asks whether gene sets of the same size, drawn with the same sd
  bias the ranking has, hit the term as often. That is the question a fixed background cannot
  answer, because ``rank_by="loading_x_sd"`` favours high-variance genes.
* :func:`contrast_terms` tests the local hits against the global hits directly, which is what
  "this program is local" actually claims.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, fisher_exact

import matplotlib as mpl
import matplotlib.pyplot as plt

__all__ = ["top_terms", "plot_term_bars", "selection_universe", "permutation_null", "contrast_terms"]

#: Columns of an Enrichr result frame this module reads.
TERM_COL = "Term"
P_COL = "Adjusted P-value"
OVERLAP_COL = "Overlap"


def top_terms(
    results: Mapping[str, pd.DataFrame],
    *,
    n_top: int = 6,
    term_col: str = TERM_COL,
    p_col: str = P_COL,
    overlap_col: str = OVERLAP_COL,
) -> pd.DataFrame:
    """The ``n_top`` most significant terms of each group, as one tidy frame.

    Parameters
    ----------
    results
        ``{group: enrichr results}``, e.g. ``{"local": enr_local.results, ...}``. The group
        names are carried through to :func:`plot_term_bars`, which puts one group on each side.
    n_top
        Terms kept per group, ranked by ``p_col`` ascending. Taken per group rather than over
        the pool, so a group with weak enrichment still appears instead of being crowded out --
        which is the comparison the panel is for.

    Returns
    -------
    One row per kept term, with ``group``, ``term``, ``padj``, ``neg_log10_padj``,
    ``gene_ratio`` (the overlap read as a fraction) and ``overlap`` as Enrichr wrote it.

    Raises
    ------
    ValueError
        If a kept term has an adjusted p-value of 0, where ``-log10`` has no finite value and a
        bar would be infinitely long. Enrichr returns that only below double precision.
    """
    kept = []
    for group, frame in results.items():
        if frame is None or len(frame) == 0:
            raise ValueError(f"no enrichment results for group {group!r} -- was the gene list empty?")
        missing = [c for c in (term_col, p_col, overlap_col) if c not in frame.columns]
        if missing:
            raise KeyError(f"group {group!r}: enrichment frame has no column {missing}; it has {list(frame.columns)}")
        block = frame.sort_values(p_col, kind="stable").head(n_top).copy()
        block.insert(0, "group", str(group))
        kept.append(block)

    df = pd.concat(kept, ignore_index=True)
    padj = df[p_col].astype(float)
    neg_log10 = -np.log10(padj)
    if not np.isfinite(neg_log10).all():
        bad = df.loc[~np.isfinite(neg_log10), term_col].tolist()
        raise ValueError(
            f"adjusted p-value of 0 for {bad}, so -log10 is not finite and the bar has no length. "
            "Drop those terms, or floor the p-value, and say which in the notebook."
        )
    # "3/120" -> 3/120: the share of the term's genes the list covers, which is what the bar
    # colour carries. Kept as text too, because the two numbers are what a reader checks.
    counts = df[overlap_col].astype(str).str.split("/", expand=True).astype(float)
    return pd.DataFrame(
        {
            "group": df["group"],
            "term": df[term_col],
            "padj": padj,
            "neg_log10_padj": neg_log10,
            "gene_ratio": counts[0] / counts[1],
            "overlap": df[overlap_col].astype(str),
        }
    )


def plot_term_bars(
    terms: pd.DataFrame,
    *,
    left: str = "local",
    right: str = "global",
    style=None,
    cmap=None,
    group_colors: Mapping[str, str] | None = None,
    clip_gene_ratio: float | None = 0.05,
    figsize: tuple[float, float] = (8.0, 4.5),
    bar_height: float = 0.7,
    cbar_label: str = "gene ratio",
    xlabel: str = "-log10(adjusted p-value)",
    title: str | None = None,
):
    """Enriched terms of two groups as one diverging bar chart, coloured by gene ratio.

    ``left`` grows to the left of a centre line and ``right`` to the right, so the two gene
    sets are compared on one significance axis without a legend. Bar length is
    ``-log10(padj)``; bar colour is the gene ratio, i.e. how much of the term the list covers,
    because a long bar over a two-gene overlap is a different claim than a long bar over
    twenty.

    Parameters
    ----------
    terms
        The frame :func:`top_terms` returns. Every row's ``group`` must be ``left`` or
        ``right``.
    style
        A :class:`~src.figure_style.FigureStyle` (``cfg.style``). Supplies the colormap and the
        local/global colours for the two end labels. ``cmap`` / ``group_colors`` override it.
    clip_gene_ratio
        Upper limit for the COLOUR only, not for the reported ratio: one term covering a large
        share of a small gene set otherwise flattens the colour of every other bar. ``None``
        uses the full range. The colorbar says when it is clipped.

    Returns
    -------
    The :class:`~matplotlib.figure.Figure`. The caller saves it, so the figure id and the
    output directory stay in the notebook.
    """
    groups = set(terms["group"].unique())
    if not groups <= {left, right}:
        raise ValueError(f"terms has groups {sorted(groups)}, which are not {left!r} and {right!r}")
    if cmap is None:
        cmap = style.continuous_cmap if style is not None else plt.rcParams["image.cmap"]
    if group_colors is None:
        group_colors = style.palette("interscale") if style is not None else {}

    df = terms.copy()
    # One signed axis: the sign is the side of the centre line, never a negative p-value. The
    # tick labels are formatted back to absolute values below, so the axis reads the same on
    # both sides of zero.
    df["signed"] = np.where(df["group"] == left, -df["neg_log10_padj"], df["neg_log10_padj"])
    df = df.sort_values("signed", key=lambda s: s.abs(), ascending=True, kind="stable").reset_index(drop=True)

    shade = df["gene_ratio"] if clip_gene_ratio is None else df["gene_ratio"].clip(upper=clip_gene_ratio)
    norm = mpl.colors.Normalize(vmin=float(shade.min()), vmax=float(shade.max()))
    colormap = mpl.colormaps[cmap] if isinstance(cmap, str) else cmap

    fig, ax = plt.subplots(figsize=figsize)
    ax.barh(df["term"], df["signed"], color=colormap(norm(shade)), edgecolor="none", height=bar_height)
    ax.axvline(0, color=mpl.rcParams["axes.edgecolor"], linewidth=1)

    span = float(df["neg_log10_padj"].max()) * 1.1
    ax.set_xlim(-span, span)
    ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{abs(v):g}"))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    for name, x, ha in ((left, -span, "left"), (right, span, "right")):
        ax.text(x, len(df) - 0.4, name, ha=ha, va="bottom", color=group_colors.get(name, mpl.rcParams["text.color"]))

    mappable = mpl.cm.ScalarMappable(cmap=colormap, norm=norm)
    mappable.set_array([])
    cbar = fig.colorbar(mappable, ax=ax, pad=0.02)
    cbar.set_label(cbar_label if clip_gene_ratio is None else f"{cbar_label} (clipped at {clip_gene_ratio:g})")
    cbar.outline.set_visible(False)

    if title is not None:
        ax.set_title(title, **(style.title_kw if style is not None else {}))
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------------------------
# the background: the genes the selection could have picked
# ------------------------------------------------------------------------------------------


def selection_universe(
    adata,
    *,
    layer_key: str | None = None,
    min_frac: float = 0.0,
    min_sd: float | None = None,
    require: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Panel genes that pass the expression filter the gene selection ran, with their sd.

    This is the background the enrichment has to be read against: not the genome, and not the
    whole panel either, but the genes :func:`interscale.evaluation.get_genes_dim` could have
    returned. It reads the per-gene statistics from that function's own helper rather than
    recomputing them -- a second implementation of ``frac`` or ``sd`` is how a background and
    the selection it is supposed to describe end up being different gene sets.

    Parameters
    ----------
    adata
        The object the selection was run on.
    layer_key
        Layer the statistics are read from; ``None`` uses ``adata.X``. Pass what
        ``get_genes_dim(X_layer=...)`` was passed.
    min_frac
        Fraction of cells with expression > 0 a gene must reach: ``get_genes_dim``'s
        ``min_frac``.
    min_sd
        Optional sd cutoff: ``get_genes_dim``'s ``min_sd``. ``None`` applies none.
    require
        Genes that must be in the result, i.e. the lists the selection returned. A gene
        missing here means the filter reconstructed is not the one the selection ran, so it
        raises rather than testing against a background the selection never drew from.

    Returns
    -------
    One row per eligible gene, indexed by gene name, with ``frac`` and ``sd``. The index is the
    background to hand ``gseapy``; ``sd`` is the weight to draw the permutation null with when
    the ranking used ``rank_by="loading_x_sd"``.
    """
    # Private, and imported here rather than at module scope: it keeps this module importable
    # without interscale (the tests do that), and it is the point of the function -- the
    # background has to be filtered on the numbers the selection filtered on.
    from interscale.evaluation._latent_analysis import _gene_expression_stats

    X = adata.layers[layer_key] if layer_key is not None else adata.X
    frac, sd = _gene_expression_stats(X)
    stats = pd.DataFrame({"frac": frac, "sd": sd}, index=pd.Index(np.asarray(adata.var_names), name="gene"))

    keep = np.isfinite(stats["sd"].to_numpy())
    if min_frac:
        keep &= stats["frac"].to_numpy() >= min_frac
    if min_sd is not None:
        keep &= stats["sd"].to_numpy() >= min_sd
    universe = stats.loc[keep]

    if require is not None:
        missing = sorted(set(require) - set(universe.index))
        if missing:
            raise ValueError(
                f"{len(missing)} selected gene(s) lie outside the universe, e.g. {missing[:10]}. "
                f"layer_key={layer_key!r}, min_frac={min_frac} and min_sd={min_sd} have to be the ones "
                "get_genes_dim was called with, or this background is not the set the selection drew from."
            )
    return universe


def permutation_null(
    gene_list: Sequence[str],
    *,
    universe: Sequence[str],
    term_genes: Mapping[str, Sequence[str]],
    weights: Sequence[float] | None = None,
    n_permutations: int = 1000,
    seed: int = 0,
) -> pd.DataFrame:
    """Empirical p-value per term, against gene sets drawn the way the selection draws.

    The ranking weights loadings by ``sd(expression)``, so it favours high-variance genes, and
    on a cell-typing panel those are largely cell-type markers. A fixed background does not
    account for that: the hypergeometric test asks whether a uniform draw from the panel would
    hit the term as often, not whether a draw of the same size with the same sd bias would.
    This asks the second question.

    One draw is ``len(gene_list)`` genes from ``universe``, without replacement, with
    probability proportional to ``weights``. Every term is scored against the same draws, so
    the terms stay comparable and the cost does not grow with their number.

    Parameters
    ----------
    gene_list
        The selected genes, e.g. ``split["unique_local"]``. Must lie inside ``universe``.
    universe
        Gene names to draw from: :func:`selection_universe`'s index.
    term_genes
        ``{term: genes}``, each already cut down to the panel. Only the terms you intend to
        report belong here, because the FDR is taken over exactly these.
    weights
        Sampling weight per gene of ``universe``, in that order. ``sd`` reproduces the
        ranking's sd weighting; ``None`` draws uniformly. A gene of weight 0 is never drawn,
        which is also true of the ranking.
    n_permutations
        Draws. The smallest reachable p-value is ``1 / (n_permutations + 1)``.
    seed
        Generator seed, so a re-run gives the same null.

    Returns
    -------
    One row per term: ``term``, ``observed`` (hits in ``gene_list``), ``null_mean``,
    ``p_perm`` (share of draws reaching ``observed``, with the usual +1) and ``padj_perm``
    (Benjamini-Hochberg over the terms passed).
    """
    cols = ["term", "observed", "null_mean", "p_perm", "padj_perm"]
    if not term_genes:
        return pd.DataFrame({c: pd.Series(dtype=float) for c in cols}).astype({"term": object})

    n_permutations = int(n_permutations)
    if n_permutations < 1:
        raise ValueError(f"n_permutations must be >= 1, got {n_permutations}")

    genes = np.asarray(list(universe), dtype=object)
    selected = list(dict.fromkeys(gene_list))  # the draw size is the size of the SET, not the list
    outside = sorted(set(selected) - set(genes.tolist()))
    if outside:
        raise ValueError(
            f"{len(outside)} gene(s) of gene_list lie outside universe, e.g. {outside[:10]} -- "
            "the null would then be drawn from a different set than the selection was."
        )
    n = len(selected)
    if n > genes.size:
        raise ValueError(f"cannot draw {n} genes without replacement from a universe of {genes.size}")

    p = None
    if weights is not None:
        p = np.asarray(weights, dtype=float).ravel()
        if p.size != genes.size:
            raise ValueError(f"weights has {p.size} entries for a universe of {genes.size}")
        if not np.isfinite(p).all() or (p < 0).any():
            raise ValueError("weights must be finite and non-negative")
        if int((p > 0).sum()) < n:
            raise ValueError(f"only {int((p > 0).sum())} genes carry a non-zero weight, fewer than the {n} drawn")
        p = p / p.sum()

    rng = np.random.default_rng(seed)
    draws = [frozenset(rng.choice(genes, size=n, replace=False, p=p)) for _ in range(n_permutations)]

    selected_set = set(selected)
    rows = []
    for term, members in term_genes.items():
        term_set = set(members)
        null = np.fromiter((len(d & term_set) for d in draws), dtype=float, count=n_permutations)
        observed = len(selected_set & term_set)
        rows.append(
            {
                "term": term,
                "observed": observed,
                "null_mean": float(null.mean()),
                "p_perm": float((1 + int((null >= observed).sum())) / (n_permutations + 1)),
            }
        )

    out = pd.DataFrame(rows)
    out["padj_perm"] = _bh(out["p_perm"].to_numpy())
    return out[cols]


def contrast_terms(
    left_genes: Sequence[str],
    right_genes: Sequence[str],
    *,
    term_genes: Mapping[str, Sequence[str]],
    left: str = "local",
    right: str = "global",
    min_hits: int = 1,
) -> pd.DataFrame:
    """Fisher test of each term's hits in one selected list against the other.

    What the panel claims is that a program belongs to one scale, not only that it is enriched
    somewhere. Testing the two lists against each other states that directly, and the panel
    bias cancels: both lists come from the same panel under the same selection, so whatever the
    panel over-represents is over-represented on both sides of the table.

    Parameters
    ----------
    left_genes, right_genes
        The two selected lists, e.g. ``split["unique_local"]`` and ``split["unique_global"]``.
        They are the background of this test; the genes both decoders picked are in neither.
    term_genes
        ``{term: genes}``, cut down to the panel. The FDR is taken over the terms passed.
    left, right
        Names of the two lists, carried into ``side``.
    min_hits
        A term is tested only where the two lists hit it ``min_hits`` times together.

    Returns
    -------
    One row per tested term: ``term``, ``n_left`` / ``n_right`` (hits per list),
    ``odds_ratio`` (left over right), ``p_contrast`` (two-sided), ``padj_contrast``, and
    ``side``, the list the term leans to by hit rate (``"none"`` on a tie).
    """
    cols = ["term", "n_left", "n_right", "odds_ratio", "p_contrast", "padj_contrast", "side"]
    left_set, right_set = set(left_genes), set(right_genes)
    shared = left_set & right_set
    if shared:
        raise ValueError(
            f"the two lists share {len(shared)} gene(s), e.g. {sorted(shared)[:10]} -- this test reads them as "
            "the two halves of one background, so a gene in both would be counted twice."
        )
    n_l, n_r = len(left_set), len(right_set)

    rows = []
    for term, members in term_genes.items():
        term_set = set(members)
        a, c = len(left_set & term_set), len(right_set & term_set)
        if a + c < min_hits:
            continue
        res = fisher_exact([[a, n_l - a], [c, n_r - c]], alternative="two-sided")
        rate_l = a / n_l if n_l else 0.0
        rate_r = c / n_r if n_r else 0.0
        rows.append(
            {
                "term": term,
                "n_left": a,
                "n_right": c,
                "odds_ratio": float(res.statistic),
                "p_contrast": float(res.pvalue),
                "side": left if rate_l > rate_r else right if rate_r > rate_l else "none",
            }
        )

    if not rows:
        return pd.DataFrame({c: pd.Series(dtype=float) for c in cols}).astype({"term": object, "side": object})

    out = pd.DataFrame(rows)
    out["padj_contrast"] = _bh(out["p_contrast"].to_numpy())
    return out[cols]


def _bh(p) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values, in the order given."""
    p = np.asarray(p, dtype=float)
    if p.size == 0:
        return p
    return np.asarray(false_discovery_control(p, method="bh"), dtype=float)
