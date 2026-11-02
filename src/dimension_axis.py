"""Position between a latent dimension's two anchor poles, and gene profiles along it.

``4_b_decoder_interpretablity`` and ``4_d_communication_score`` both anchor on ONE pole of a
dimension and measure how far out a gene is still changing. That answers "how far does this
programme reach". It cannot answer "which end is which", because a one-pole radial coordinate
has no other end to run to.

A dimension is signed, and some dimensions have a focus of strongly NEGATIVE values and a
separate focus of strongly POSITIVE ones. Those two foci define an axis, and the genes loading
on the dimension should separate along it: positive loadings rising toward the positive pole,
negative loadings toward the negative one. That is a sharper statement than "this gene is
spatially autocorrelated", and it is what this module computes.

``interscale.tl.anchors`` supplies everything except the coordinate itself:
:func:`~interscale.tl.find_anchor_cells` already takes ``sign="+"`` / ``"-"``, and
:func:`~interscale.tl.profile_by_distance` takes an arbitrary ``(n_obs,)`` distance vector, so
it will bin against this axis with no modification. Only the two-pole coordinate is new.

**The one thing to be suspicious of.** An anchor is a per-sample QUANTILE tail, so both poles
always exist; what is not guaranteed is that they sit far enough apart for the axis between them
to mean anything. Every function here reports ``separated`` next to ``has_both``, and
:attr:`DimensionAxis.slides_with_both` requires both. Filter on that.

The poles are deliberately NOT required to straddle zero. A latent dimension carries an
arbitrary offset, so it can be negative over a whole slide and still have a clear low end and
high end; the gradient between those is exactly what this measures.

Layout
------
coordinate   :func:`dimension_axis`, :func:`scan_two_pole_dims`
profiling    :func:`z_within_slide`, :func:`axis_profile`, :func:`axis_profiles`,
             :func:`program_score_along_axis`, :func:`axis_gene_stats`
figures      :func:`axis_map`, :func:`plot_dimension_axis`

Import it with the repo root on ``sys.path``::

    import sys; sys.path.insert(0, BASE_DIR_REPO)
    from src.dimension_axis import dimension_axis, axis_profiles, plot_dimension_axis
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import issparse
from scipy.stats import spearmanr

from interscale.tl import anchor_signed_distance, find_anchor_cells, profile_by_distance

__all__ = [
    "POLE_COLORS",
    "DimensionAxis",
    "dimension_axis",
    "scan_two_pole_dims",
    "z_within_slide",
    "axis_profile",
    "axis_profiles",
    "program_score_along_axis",
    "axis_gene_stats",
    "axis_map",
    "plot_dimension_axis",
]

# The two ends of RdBu_r, so the pole colours agree with the diverging map the dimension
# itself is drawn with in plot_dim_gene_spatial. Negative pole blue, positive pole red.
POLE_COLORS = {"neg": "#2166AC", "pos": "#B2182B"}


# ------------------------------------------------------------------------------------------
# coordinate
# ------------------------------------------------------------------------------------------


@dataclass
class DimensionAxis:
    """The output of :func:`dimension_axis`. See there for what each field means."""

    t: np.ndarray
    d_pos: np.ndarray
    d_neg: np.ndarray
    sep: np.ndarray
    in_corridor: np.ndarray
    anchor_pos: np.ndarray
    anchor_neg: np.ndarray
    focus_pos: np.ndarray
    focus_neg: np.ndarray
    per_slide: pd.DataFrame
    emb_key: str
    dim: int
    corridor: float

    @property
    def slides_with_both(self) -> list:
        """Samples carrying a usable axis: two foci, far enough apart to mean something.

        "Far enough" is ``sep_min >= local_reach`` when a ``local_reach`` was given, and any
        separation otherwise. The poles are NOT required to straddle zero -- a latent
        dimension has an arbitrary offset, so a dimension that is negative everywhere still
        has a low end and a high end, and a gradient between them is exactly what this
        measures.
        """
        ps = self.per_slide
        return ps.loc[ps["has_both"] & ps["separated"], "sample"].tolist()

    def dist(self, *, corridor_only: bool = True) -> np.ndarray:
        """``t`` as a distance vector for :func:`~interscale.tl.profile_by_distance`.

        ``corridor_only`` blanks the cells outside the corridor to ``nan``, which is how they
        get excluded: ``profile_by_distance`` masks on ``isfinite(dist)``.
        """
        if not corridor_only:
            return self.t
        return np.where(self.in_corridor, self.t, np.nan)


def dimension_axis(
    adata,
    emb_key: str,
    dim: int,
    *,
    sample_key: str = "sample",
    spatial_key: str = "spatial",
    quantile: float = 0.90,
    link_radius: float = 400.0,
    min_cluster_size: int = 15,
    samples: Sequence[str] | None = None,
    corridor: float = np.inf,
    local_reach: float | None = None,
    key_added: str | None = None,
) -> DimensionAxis:
    """Normalised position between a dimension's negative and its positive anchor.

    Per sample, :func:`~interscale.tl.find_anchor_cells` is run twice -- once on each tail --
    and each anchor gets its own signed distance field. The coordinate is then

    .. code-block:: text

        dp, dn = max(d_pos, 0), max(d_neg, 0)     # clamp: inside a focus is 0, not negative
        t      = dn / (dn + dp)                   # 0 at the negative pole, 1 at the positive

    ``t`` is ``nan`` wherever a sample is missing one of the two poles -- which is a RESULT,
    not a failure: a dimension with one focus has no axis, and :attr:`DimensionAxis.per_slide`
    says which samples those are. Check it before reading any pooled curve.

    .. note::
       **A pole is a quantile tail, so one always exists**: ``find_anchor_cells`` cuts at
       ``quantile`` within each sample, and a tail is a tail whether or not the dimension
       changes sign. That is fine -- the low end and the high end of a graded dimension are
       what this axis runs between, and requiring a sign change would ask the embedding for
       something it never promised, since a latent dimension carries an arbitrary offset.
       What the tails must do is lie far enough APART: ``per_slide["separated"]`` checks
       ``sep_min >= local_reach``, because an axis shorter than one local neighbourhood
       cannot show anything the local component could not. :attr:`slides_with_both` applies
       it, so prefer that over filtering on ``has_both`` yourself.

    Parameters
    ----------
    emb_key, dim
        ``adata.obsm[emb_key][:, dim]``, e.g. ``f"{seed}_global_emb"`` and a dimension
        ``calculate_dim_importance`` kept.
    quantile, link_radius, min_cluster_size
        Passed to :func:`~interscale.tl.find_anchor_cells` for BOTH poles. 0.90 and 15 are
        what ``4_b_decoder_interpretablity`` settled on for this dataset: at 0.95 a ~1800-cell
        slide offers ~90 tail cells and the rarer pole often fails ``min_cluster_size``.
    corridor
        Tolerated detour, as a fraction of the sample's pole-to-pole separation. A cell
        perpendicular to the axis has ``dn ~ dp`` however far out it sits, so it lands near
        ``t = 0.5`` and flattens the profile with cells that are not on the axis at all.
        ``sep = dn + dp`` is that detour, minimised on the segment between the poles, so
        keeping ``sep <= (1 + corridor) * min(sep)`` keeps a band around the axis.
**The default ``np.inf`` keeps every cell**, which is what the anchor analysis in
        ``4_b`` does and what makes the spatial maps readable: a narrow corridor greys out
        most of the tissue and the figure stops looking like a map of the slide. Set a finite
        value only as a check -- if the profile changes a lot between ``inf`` and ``0.25``,
        the shape was being carried by cells that are not on the axis.

        How much it removes depends on the shape of the poles: with broad poles it keeps
        ~100% of cells, with compact foci it can cut most of the slide. ``frac_corridor``
        says which case you are in.
    local_reach
        :func:`~interscale.tl.local_reach_um` in um. Only used to report ``t_reach``, the
        fraction of the axis within the local component's reach of a pole -- the band a local
        model could have explained on its own. ``None`` leaves it ``nan``.
    key_added
        Writes ``obs[key_added]`` (``t``), ``obs[f"{key_added}_corridor"]`` (bool),
        ``obs[f"{key_added}_sep"]`` and ``uns[f"{key_added}_info"]``.

    Returns
    -------
    :class:`DimensionAxis`. ``per_slide`` carries ``sample, n_pos, n_neg, has_both,
    separated, z_neg, z_pos, z_span, z_med, n_axis, sep_min, t_reach, n_corridor,
    frac_corridor``; ``sep_min`` is border-to-border, not centroid-to-centroid, because the
    anchors are extended foci.

    .. warning::
       ``sign`` is passed explicitly here, never left at ``"auto"``.
       :func:`~interscale.tl.find_anchor_cells` picks the ``"auto"`` tail from a GLOBAL median
       and quantile but applies the threshold PER SAMPLE, so on a dataset mixing conditions it
       can choose the pole a given slide does not have. Naming both tails removes the question.

    Notes
    -----
    The two calls allocate focus ids independently, so ``focus_pos`` and ``focus_neg`` are
    separate id spaces -- id 0 appears in both and means different foci. They are kept apart
    rather than merged for exactly that reason.
    """
    if not np.isscalar(corridor) or corridor < 0:
        raise ValueError(f"corridor must be a non-negative number, got {corridor!r}")

    anchor_pos, focus_pos = find_anchor_cells(
        adata, emb_key, dim, sample_key=sample_key, spatial_key=spatial_key,
        quantile=quantile, sign="+", link_radius=link_radius,
        min_cluster_size=min_cluster_size, samples=samples,
    )
    anchor_neg, focus_neg = find_anchor_cells(
        adata, emb_key, dim, sample_key=sample_key, spatial_key=spatial_key,
        quantile=quantile, sign="-", link_radius=link_radius,
        min_cluster_size=min_cluster_size, samples=samples,
    )

    d_pos = anchor_signed_distance(
        adata, anchor_pos, sample_key=sample_key, spatial_key=spatial_key, samples=samples
    )
    d_neg = anchor_signed_distance(
        adata, anchor_neg, sample_key=sample_key, spatial_key=spatial_key, samples=samples
    )

    # Clamp, so a cell inside a focus sits AT its pole rather than past it. nan survives
    # np.maximum, which is what carries "this slide has no such pole" through to t.
    dp = np.maximum(d_pos, 0.0)
    dn = np.maximum(d_neg, 0.0)
    sep = dn + dp
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.where(sep > 0, dn / sep, np.nan)

    grp = adata.obs[sample_key].astype(str).to_numpy()
    todo = list(map(str, samples)) if samples is not None else list(pd.unique(grp))
    z = np.asarray(adata.obsm[emb_key], dtype=float)[:, int(dim)]

    in_corridor = np.zeros(adata.n_obs, dtype=bool)
    rows_out = []
    for g in todo:
        rows = np.where(grp == g)[0]
        n_pos = int(anchor_pos[rows].sum())
        n_neg = int(anchor_neg[rows].sum())
        ok = rows[np.isfinite(t[rows])]
        has_both = n_pos > 0 and n_neg > 0 and ok.size > 0

        # Is this axis worth measuring along? The test is SPATIAL, not a sign test.
        #
        # An earlier version here demanded the two poles straddle zero. That was wrong and it
        # silently threw away most slides: a latent dimension carries an arbitrary offset --
        # the decoder has a bias term -- so a dimension can be negative over an entire slide
        # and still have a perfectly good low end and high end. Requiring a sign change asks
        # the embedding for something it never promised.
        #
        # What does matter is that the two poles are far enough apart for the axis to say
        # something the local component could not have said on its own. An axis shorter than
        # one local neighbourhood is not a long-range gradient, whatever its endpoints do.
        z_med = float(np.nanmedian(z[rows])) if rows.size else np.nan
        z_neg = float(np.nanmean(z[rows][anchor_neg[rows]])) if n_neg else np.nan
        z_pos = float(np.nanmean(z[rows][anchor_pos[rows]])) if n_pos else np.nan
        z_span = z_pos - z_neg if (np.isfinite(z_neg) and np.isfinite(z_pos)) else np.nan

        sep_min = float(np.nanmin(sep[ok])) if has_both else np.nan
        # Without a local_reach there is nothing to judge the separation against, so any two
        # foci count. With one, the poles must be at least that far apart.
        separated = bool(has_both and (not local_reach or sep_min >= float(local_reach)))
        if has_both:
            keep = ok[sep[ok] <= (1.0 + corridor) * sep_min]
            in_corridor[keep] = True
            n_corr = int(keep.size)
        else:
            n_corr = 0

        rows_out.append({
            "sample": g,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "has_both": has_both,
            "separated": separated,
            "z_neg": z_neg,
            "z_pos": z_pos,
            "z_span": z_span,
            "z_med": z_med,
            "n_axis": int(ok.size),
            # Border-to-border, not centroid-to-centroid: anchors are extended foci, so this
            # is shorter than the distance between the two foci's middles.
            "sep_min": sep_min,
            # Fraction of the axis the local component could span from one pole. Both ends:
            # anything graded between t_reach and 1 - t_reach is out of local range of either.
            "t_reach": float(local_reach / sep_min) if (local_reach and has_both) else np.nan,
            "n_corridor": n_corr,
            "frac_corridor": float(n_corr / ok.size) if ok.size else np.nan,
        })

    per_slide = pd.DataFrame(rows_out)

    if key_added is not None:
        adata.obs[key_added] = t
        adata.obs[f"{key_added}_corridor"] = in_corridor
        adata.obs[f"{key_added}_sep"] = sep
        adata.uns[f"{key_added}_info"] = {
            "emb_key": emb_key, "dim": int(dim), "quantile": float(quantile),
            "link_radius": float(link_radius), "min_cluster_size": int(min_cluster_size),
            "corridor": float(corridor),
        }

    return DimensionAxis(
        t=t, d_pos=d_pos, d_neg=d_neg, sep=sep, in_corridor=in_corridor,
        anchor_pos=anchor_pos, anchor_neg=anchor_neg,
        focus_pos=focus_pos, focus_neg=focus_neg,
        per_slide=per_slide, emb_key=emb_key, dim=int(dim), corridor=float(corridor),
    )


def scan_two_pole_dims(
    adata,
    emb_key: str,
    dims: Sequence[int],
    *,
    quantiles: Sequence[float] = (0.90, 0.95),
    sample_key: str = "sample",
    samples: Sequence[str] | None = None,
    link_radius: float = 400.0,
    min_cluster_size: int = 15,
    verbose: bool = True,
) -> pd.DataFrame:
    """Which dimensions have BOTH poles, on how many samples, at which quantile.

    Run this BEFORE building a figure. A two-pole axis is not something a dimension is owed:
    most dimensions have one focus, or none, and for those this analysis does not apply. The
    returned table is the gate -- if a dimension reaches two poles on one slide only, it gets
    a single-slide figure, not a pooled curve over three slides that will look smooth because
    it is an average of almost nothing.

    ``n_slides_both`` counts the slides whose two poles are far enough apart (``separated``),
    not merely the ones where two foci were found. A quantile tail exists on every slide, so
    ``n_slides_two_foci`` is usually every slide; the gap between the two columns is how often
    the poles land within one local neighbourhood of each other.

    Returns
    -------
    One row per ``(dim, quantile)``: ``dim, quantile, n_slides_both, n_slides_two_foci,
    n_slides_any, median_sep_min, median_frac_corridor, slides_both``.
    """
    rows = []
    for dim in dims:
        for q in quantiles:
            ax = dimension_axis(
                adata, emb_key, int(dim), sample_key=sample_key, samples=samples,
                quantile=float(q), link_radius=link_radius,
                min_cluster_size=min_cluster_size,
            )
            ps = ax.per_slide
            # The medians describe the USABLE slides only -- averaging in a slide whose two
            # poles sit on top of each other would make a dimension look better than it is.
            both = ps[ps["has_both"] & ps["separated"]]
            rows.append({
                "dim": int(dim),
                "quantile": float(q),
                "n_slides_both": int(len(both)),
                "n_slides_two_foci": int(ps["has_both"].sum()),
                "n_slides_any": int(((ps["n_pos"] > 0) | (ps["n_neg"] > 0)).sum()),
                "median_sep_min": float(both["sep_min"].median()) if len(both) else np.nan,
                "median_frac_corridor": (
                    float(both["frac_corridor"].median()) if len(both) else np.nan
                ),
                "slides_both": both["sample"].tolist(),
            })
            if verbose:
                r = rows[-1]
                print(f"dim {dim:3d} q={q:.2f}: {r['n_slides_both']:2d} slides with both poles"
                      f"  (median separation {r['median_sep_min']:.0f} um)"
                      if np.isfinite(r["median_sep_min"]) else
                      f"dim {dim:3d} q={q:.2f}: {r['n_slides_both']:2d} slides with both poles")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------
# profiling
# ------------------------------------------------------------------------------------------


def z_within_slide(
    adata,
    layer_key: str = "log1p_norm",
    *,
    sample_key: str = "sample",
    key_added: str = "_z_within_slide",
):
    """Per-gene z-score computed WITHIN each sample, as a new layer.

    Slides differ in overall intensity, so pooling them on one axis in raw units lets the
    brightest slide set the curve. Z-scoring within the slide first removes that offset while
    keeping the shape along the axis, which is the quantity being compared. Raw units stay the
    right choice for a single-slide panel, where the actual expression range is the point.

    Returns the layer key, so it reads as ``layer=z_within_slide(adata)`` at the call site.
    """
    X = adata.layers[layer_key] if layer_key is not None else adata.X
    X = np.asarray(X.todense() if issparse(X) else X, dtype=float)
    Z = np.empty_like(X)
    grp = adata.obs[sample_key].astype(str).to_numpy()
    for g in pd.unique(grp):
        rows = np.where(grp == g)[0]
        block = X[rows]
        mu = block.mean(axis=0)
        sd = block.std(axis=0, ddof=1) if rows.size > 1 else np.ones(block.shape[1])
        # A gene constant within a slide carries no shape there; 0 is the honest value for it,
        # and dividing by its 0 sd would make it dominate every pooled curve with inf.
        sd = np.where(sd > 0, sd, 1.0)
        Z[rows] = (block - mu) / sd
    adata.layers[key_added] = Z
    return key_added


def axis_profile(
    adata,
    genes: Sequence[str],
    axis: DimensionAxis,
    *,
    layer: str | None = "log1p_norm",
    samples: Sequence[str] | None = None,
    sample_key: str = "sample",
    corridor_only: bool = True,
    n_bins: int = 12,
    min_cells: int = 15,
    binning: str = "equal",
) -> pd.DataFrame:
    """Binned mean +/- SEM of each gene against the axis, over the given samples.

    A thin wrapper over :func:`~interscale.tl.profile_by_distance`, which already does the
    binning, the SEM and the ``min_cells`` drop -- the axis is handed to it as an ordinary
    distance vector.

    ``binning="equal"`` is the default here, not ``"quantile"``: ``t`` is bounded on [0, 1]
    and what is being read off is the SHAPE against position, so equal-width bins are the
    honest choice. Quantile bins would put a comparable number of cells in each bin and make
    the error bars comparable instead, which is the better default on an unbounded distance.

    ``samples=None`` uses every sample with both poles.
    """
    if samples is None:
        samples = axis.slides_with_both
    samples = [str(s) for s in samples]
    if not samples:
        raise ValueError(
            "no sample has a usable axis, so there is nothing to profile against. Check "
            "axis.per_slide: `has_both` False means no second focus formed (lower `quantile` "
            "or `min_cluster_size`), while `has_both` True with `separated` False means the "
            "two poles sit closer together than the local component's reach -- a result about "
            "the dimension on that slide, not a parameter to tune."
        )
    mask = adata.obs[sample_key].astype(str).isin(samples).to_numpy()
    return profile_by_distance(
        adata, list(genes), axis.dist(corridor_only=corridor_only),
        layer=layer, mask=mask, n_bins=n_bins, min_cells=min_cells, binning=binning,
    )


def axis_profiles(
    adata,
    genes: Sequence[str],
    axis: DimensionAxis,
    *,
    layer: str | None = "log1p_norm",
    pooled_layer: str | None = None,
    samples: Sequence[str] | None = None,
    sample_key: str = "sample",
    **kwargs,
) -> tuple[dict, pd.DataFrame]:
    """Per-sample profiles in ``layer``, plus one pooled profile in ``pooled_layer``.

    Returns ``(profiles, pooled)`` -- a dict keyed by sample, and the pooled frame. The pooled
    one defaults to the z-within-slide layer (see :func:`z_within_slide`), because pooling
    slides in raw units lets the brightest slide set the curve; pass ``pooled_layer=layer`` to
    pool in raw units anyway. Samples that yield no surviving bin are skipped with a message
    rather than silently absent.
    """
    if samples is None:
        samples = axis.slides_with_both
    samples = [str(s) for s in samples]

    profiles = {}
    for s in samples:
        prof = axis_profile(
            adata, genes, axis, layer=layer, samples=[s], sample_key=sample_key, **kwargs
        )
        if prof.empty:
            print(f"{s}: every bin fell below min_cells -- nothing to profile")
            continue
        profiles[s] = prof

    if pooled_layer is None:
        pooled_layer = z_within_slide(adata, layer, sample_key=sample_key)
    pooled = axis_profile(
        adata, genes, axis, layer=pooled_layer, samples=samples, sample_key=sample_key, **kwargs
    )
    return profiles, pooled


def program_score_along_axis(prof: pd.DataFrame, weights: pd.Series) -> pd.DataFrame:
    """The dimension's genes combined into one curve, weighted by their SIGNED loadings.

    Averaging raw expression over a dimension's genes is meaningless when some load positively
    and some negatively: the two halves cancel and the result is a flat line that says nothing.
    Weighting by the signed, L1-normalised loading is the combination the loadings actually
    describe, and it is the same construction ``4_d_communication_score`` uses against
    ``dist_to_SHH``.

    Returns ``center, score``, one row per bin.
    """
    w = pd.Series(weights, dtype=float).dropna()
    have = [g for g in w.index if g in set(prof["gene"])]
    if not have:
        raise ValueError(f"none of {list(w.index)} is in the profile (genes: "
                         f"{sorted(set(prof['gene']))})")
    if len(have) < len(w):
        # Renormalise rather than carry a weight for a gene with no bins: the score would
        # otherwise be scaled down by the missing gene's share and look like a weaker program.
        warnings.warn(
            f"dropping {sorted(set(w.index) - set(have))} from the program score -- not in the "
            f"profile, so their bins fell below min_cells. Weights renormalised over the rest.",
            stacklevel=2,
        )
    w = w.loc[have]
    w = w / np.abs(w).sum()

    wide = prof.pivot(index="bin", columns="gene", values="mean")[w.index]
    centers = prof.groupby("bin")["center"].first()
    keep = wide.notna().all(axis=1)
    return pd.DataFrame({
        "center": centers.loc[wide.index[keep]].to_numpy(),
        "score": wide[keep].to_numpy() @ w.to_numpy(),
    })


def axis_gene_stats(
    adata,
    genes: Sequence[str],
    axis: DimensionAxis,
    weights: pd.Series,
    prof: pd.DataFrame | None = None,
    *,
    layer: str | None = "log1p_norm",
    samples: Sequence[str] | None = None,
    sample_key: str = "sample",
    corridor_only: bool = True,
) -> pd.DataFrame:
    """Per gene: its loading, its per-CELL rank correlation with the axis, and its binned slope.

    The Spearman is computed per cell, not on the binned means -- binning averages away the
    scatter and would report a correlation two to three times too high. The binned slope is a
    least-squares fit to ``prof``'s means and is there for the magnitude, in the layer's units
    per unit of ``t``.

    ``sign_agrees`` is whether the slope points the way the loading says it should: a positive
    loading should rise toward ``t = 1``. With a three-gene set this is a description of three
    genes, not a test -- read it as such.

    .. warning::
       **Ignore ``spearman_p``.** These profiles run over tens of thousands of cells -- 31 732
       over the eleven SHH slides -- and at that n a rank correlation of 0.03 comes back at
       ``p = 0``. The p-value measures the cell count, not the effect. Read ``spearman_r``,
       and read it against the other genes in the same table. Cells within a slide are also
       spatially autocorrelated, so the nominal n is not the effective n in any case.
    """
    if samples is None:
        samples = axis.slides_with_both
    samples = [str(s) for s in samples]

    t = axis.dist(corridor_only=corridor_only)
    in_samples = adata.obs[sample_key].astype(str).isin(samples).to_numpy()
    use = np.isfinite(t) & in_samples

    X = adata.layers[layer] if layer is not None else adata.X
    rows = []
    for g in genes:
        if g not in adata.var_names:
            raise KeyError(f"gene {g!r} not in adata.var_names")
        col = adata.var_names.get_loc(g)
        x = X[:, col]
        x = np.asarray(x.todense() if issparse(x) else x, dtype=float).ravel()
        ok = use & np.isfinite(x)
        if ok.sum() > 2 and np.std(x[ok]) > 0:
            rho, p = spearmanr(x[ok], t[ok])
        else:
            rho, p = np.nan, np.nan

        slope = np.nan
        if prof is not None:
            sub = prof[prof["gene"] == g].sort_values("center")
            if len(sub) >= 2:
                slope = float(np.polyfit(sub["center"], sub["mean"], 1)[0])

        load = float(weights.get(g, np.nan))
        rows.append({
            "gene": g,
            "loading": load,
            "spearman_r": float(rho),
            "spearman_p": float(p),
            "binned_slope": slope,
            "sign_agrees": (
                bool(np.sign(slope) == np.sign(load))
                if np.isfinite(slope) and np.isfinite(load) and slope != 0 and load != 0
                else None
            ),
            "n_cells": int(ok.sum()),
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------
# ------------------------------------------------------------------------------------------
# figures
# ------------------------------------------------------------------------------------------


def _bare(ax, title=None):
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.invert_yaxis()
    if title:
        ax.set_title(title, fontsize=9)


def _gene_colors(genes, weights):
    """One colour per gene: red family for positive loadings, blue for negative.

    Two genes of the same sign must not come out the same colour -- with three genes it is
    common for two to load the same way, and a legend that maps two identical red lines to
    two names is no legend. Within each sign the strongest loading gets the darkest shade,
    so the ordering in the figure matches the ordering in the gene table.
    """
    out = {}
    for sign, cmap_name in ((1, "Reds"), (-1, "Blues")):
        grp = [g for g in genes
               if np.isfinite(weights.get(g, np.nan))
               and (1 if float(weights[g]) >= 0 else -1) == sign]
        grp.sort(key=lambda g: -abs(float(weights[g])))
        cmap = plt.get_cmap(cmap_name)
        # 0.85 -> 0.45 keeps every shade dark enough to read on white; a single gene takes
        # the darkest end, which matches POLE_COLORS closely enough to read as "that pole".
        for g, v in zip(grp, np.linspace(0.85, 0.45, max(len(grp), 1))):
            out[g] = cmap(v)
    for g in genes:  # anything with a nan loading
        out.setdefault(g, "#777777")
    return out


def _slide_rows(adata, samples, sample_key):
    grp = adata.obs[sample_key].astype(str).to_numpy()
    return [(str(s), np.where(grp == str(s))[0]) for s in samples]


def _resolve_samples(axis, samples, *, require_usable=True):
    """``None`` -> every usable slide; a string -> one; otherwise the list as given."""
    if samples is None:
        return list(axis.slides_with_both)
    if isinstance(samples, str):
        samples = [samples]
    samples = [str(s) for s in samples]
    if require_usable:
        ps = axis.per_slide.set_index("sample")
        bad = []
        for s in samples:
            if s not in ps.index:
                bad.append(f"{s} (not in the axis -- pass it in `samples=` to dimension_axis)")
            elif not ps.loc[s, "has_both"]:
                bad.append(f"{s} (only one focus: n_pos={ps.loc[s, 'n_pos']}, "
                           f"n_neg={ps.loc[s, 'n_neg']})")
            elif not ps.loc[s, "separated"]:
                bad.append(f"{s} (poles only {ps.loc[s, 'sep_min']:.0f} um apart)")
        if bad:
            raise ValueError(
                "no usable axis on: " + "; ".join(bad)
                + f".\nUsable slides: {axis.slides_with_both}"
            )
    return samples


def axis_map(
    adata,
    axis: DimensionAxis,
    *,
    samples: Sequence[str] | str | None = None,
    sample_key: str = "sample",
    spatial_key: str = "spatial",
    cmap: str = "RdBu_r",
    show_anchors: bool = True,
    size: float = 6.0,
    ncols: int | None = None,
    panel_size: tuple[float, float] = (3.4, 3.0),
    titles: Sequence[str] | None = None,
    colorbar: bool = True,
    show: bool = True,
    save=None,
):
    """The axis in space: one panel per slide, **every cell coloured**, anchors ringed.

    The counterpart of :func:`interscale.pl.signed_distance_map`, which draws the one-pole
    signed distance the same way. Here the colour is ``t``: 0 at the negative pole, 1 at the
    positive one, so a slide reads as a gradient running between the two foci and the whole
    tissue is covered rather than a band through the middle of it.

    Cells with no coordinate -- a slide missing a pole -- are drawn first in pale grey, so an
    unusable slide looks like an unusable slide instead of an empty panel.

    ``samples=None`` draws every usable slide. Unusable ones are NOT silently skipped: name
    one and it raises, saying which of the two conditions it failed.
    """
    samples = _resolve_samples(axis, samples)
    if not samples:
        raise ValueError(
            "no slide has a usable axis -- check axis.per_slide (`has_both`, `separated`)"
        )
    rows = _slide_rows(adata, samples, sample_key)
    xy = np.asarray(adata.obsm[spatial_key], dtype=float)[:, :2]

    n = len(rows)
    ncols = ncols or n
    nrows = int(np.ceil(n / ncols))
    fig, axs = plt.subplots(nrows, ncols,
                            figsize=(ncols * panel_size[0], nrows * panel_size[1]),
                            squeeze=False)
    axs = axs.ravel()

    sc = None
    for k, (label, idx) in enumerate(rows):
        ax = axs[k]
        t = axis.t[idx]
        miss = ~np.isfinite(t)
        if miss.any():
            ax.scatter(xy[idx][miss, 0], xy[idx][miss, 1], c="#EFEFEF", s=size,
                       linewidths=0, rasterized=True)
        ok = ~miss
        # Draw the extremes last so the poles are not buried under the middle of the axis.
        order = np.argsort(np.abs(t[ok] - 0.5))
        sc = ax.scatter(xy[idx][ok][order, 0], xy[idx][ok][order, 1], c=t[ok][order],
                        cmap=cmap, vmin=0, vmax=1, s=size, linewidths=0, rasterized=True)
        if show_anchors:
            for mask, key in ((axis.anchor_neg[idx], "neg"), (axis.anchor_pos[idx], "pos")):
                if mask.any():
                    ax.scatter(xy[idx][mask, 0], xy[idx][mask, 1], s=size * 2.6,
                               facecolors="none", edgecolors=POLE_COLORS[key], linewidths=0.4)
        row = axis.per_slide.set_index("sample").loc[label]
        _bare(ax, (titles[k] if titles is not None else
                   f"{label}\npoles {row['sep_min']:.0f} um apart"))

    for ax in axs[n:]:
        ax.set_axis_off()

    if colorbar and sc is not None:
        cb = fig.colorbar(sc, ax=list(axs[:n]), fraction=0.025, pad=0.01, aspect=28)
        cb.set_ticks([0, 0.5, 1])
        cb.set_ticklabels(["negative pole", "0.5", "positive pole"], fontsize=7)
        cb.set_label(f"position along global dim {axis.dim}  (t)", fontsize=8)
        cb.outline.set_visible(False)
    else:
        fig.tight_layout()

    if save is not None:
        fig.savefig(save, bbox_inches="tight", dpi=300)
    if show:
        plt.show()
    return fig, list(axs[:n])


def plot_dimension_axis(
    adata,
    axis: DimensionAxis,
    profiles,
    weights: pd.Series,
    *,
    samples: Sequence[str] | str | None = None,
    local_reach_bands: bool = True,
    ylabel: str = "mean expression (log1p_norm)",
    panel_size: tuple[float, float] = (3.4, 2.6),
    title: str | None = None,
    caption: bool = True,
    show: bool = True,
    save=None,
):
    """Genes along the axis, and the loading-weighted program, one column per slide.

    Top row -- each gene's binned mean +/- SEM against ``t``, coloured by the sign of its
    loading. A positive loading should rise toward 1, a negative one toward 0.
    Bottom row -- the signed, L1-normalised combination of the same genes
    (:func:`program_score_along_axis`), which is what keeps opposite-loading genes from
    cancelling into a flat line.

    ``profiles`` is either one frame from :func:`axis_profile` (drawn in a single column) or
    the dict from :func:`axis_profiles`, in which case ``samples`` picks the columns.

    The shaded bands at either end are within the local component's reach of a pole
    (``t_reach``); the unshaded middle is the part of the axis no local model can span. They
    are per slide, because the pole separation is.

    Use :func:`axis_map` for the spatial panels.
    """
    if isinstance(profiles, pd.DataFrame):
        samples = _resolve_samples(axis, samples)
        key = samples[0] if len(samples) == 1 else None
        profiles = {key or "pooled": profiles}
        cols = list(profiles)
    else:
        cols = _resolve_samples(axis, samples)
        missing = [s for s in cols if s not in profiles]
        if missing:
            raise KeyError(f"no profile for {missing} (have {sorted(profiles)})")

    ps = axis.per_slide.set_index("sample")
    n = len(cols)
    fig, axs = plt.subplots(2, n, figsize=(n * panel_size[0], 2 * panel_size[1]),
                            squeeze=False)

    # A pooled frame has no slide of its own, so its reach band is the median over the slides
    # that went into it. Those have different pole separations, so the band is indicative
    # rather than exact -- which is the honest cost of pooling and is said in the caption.
    usable = ps.loc[ps["has_both"] & ps["separated"], "t_reach"]
    median_reach = float(usable.median()) if len(usable) else np.nan

    for j, label in enumerate(cols):
        prof = profiles[label]
        t_reach = float(ps.loc[label, "t_reach"]) if label in ps.index else median_reach

        def _bands(a):
            if local_reach_bands and np.isfinite(t_reach) and 0 < t_reach < 0.5:
                for lo, hi in ((0.0, t_reach), (1.0 - t_reach, 1.0)):
                    a.axvspan(lo, hi, color="0.88", zorder=0, lw=0)
            a.set_xlim(0, 1)
            a.spines[["top", "right"]].set_visible(False)
            a.tick_params(labelsize=7)

        ax = axs[0, j]
        colors = _gene_colors(sorted(set(prof["gene"])), weights)
        for g, sub in prof.groupby("gene"):
            sub = sub.sort_values("center")
            load = float(weights.get(g, np.nan))
            c = colors[g]
            ax.plot(sub["center"], sub["mean"], color=c, lw=1.4, label=f"{g} ({load:+.2f})")
            ax.fill_between(sub["center"], sub["mean"] - sub["sem"], sub["mean"] + sub["sem"],
                            color=c, alpha=0.18, lw=0)
        _bands(ax)
        ax.set_title(f"{label}", fontsize=9)
        if j == 0:
            ax.set_ylabel(ylabel, fontsize=8)
        ax.legend(fontsize=6.5, loc="best", framealpha=0.85, edgecolor="none")

        ax = axs[1, j]
        score = program_score_along_axis(prof, weights)
        ax.plot(score["center"], score["score"], color="#333333", lw=1.6)
        ax.axhline(0, color="0.7", lw=0.8, ls=":")
        _bands(ax)
        ax.set_xlabel("t   (0 = negative pole, 1 = positive pole)", fontsize=8)
        if j == 0:
            ax.set_ylabel("signed program score", fontsize=8)

    fig.suptitle(title or f"global dim {axis.dim}: genes along the negative -> positive axis",
                 fontsize=10)
    if caption:
        fig.text(
            0.5, 0.004,
            "t = d_neg / (d_neg + d_pos), the normalised position between the dimension's two "
            "anchors. Colour family = sign of the loading (red loads toward the positive pole, "
            "blue toward the negative); darker = stronger loading. The bottom row is the "
            "signed, L1-normalised combination of the same genes.\n"
            "Shaded bands are within the local component's reach of a pole -- the unshaded "
            "middle is the part of the axis no local model can span.",
            ha="center", va="bottom", fontsize=6.5, color="#52514e", linespacing=1.5,
        )
    fig.tight_layout(rect=(0, 0.06 if caption else 0, 1, 0.95))
    if save is not None:
        fig.savefig(save, bbox_inches="tight", dpi=300)
    if show:
        plt.show()
    return fig, axs
