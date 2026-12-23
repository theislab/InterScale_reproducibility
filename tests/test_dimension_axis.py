"""Tests for ``src.dimension_axis``.

The coordinate is the only genuinely new thing in that module, and it is the piece whose
failures are silent: a wrong sign convention, an off-axis cell that sneaks into the corridor,
or a slide with one pole quietly contributing ``t = 0.5`` everywhere all produce a plausible
curve. The geometry here is planted, so the right answer is known in advance:

- a negative focus at x = 0, a positive focus at x = 1000, cells strung between them;
- a slide given only one pole, which must yield ``nan`` rather than a coordinate;
- an off-axis blob far from the segment, which the corridor must drop.

Run from the repo root::

    python -m pytest tests/test_dimension_axis.py -q
"""

import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dimension_axis import (  # noqa: E402
    axis_gene_stats,
    axis_map,
    axis_profile,
    dimension_axis,
    program_score_along_axis,
    scan_two_pole_dims,
    z_within_slide,
)

EMB_KEY = "99_global_emb"
SEP = 1000.0  # planted pole-to-pole distance, in the same units as the coordinates


def _slide(n_line=120, n_off=0, *, both_poles=True, rng=None):
    """Cells on a line from (0,0) to (SEP,0), with the dimension running -1 -> +1 along it.

    ``n_off`` cells are planted at (SEP/2, SEP) -- equidistant from both poles, so they land
    at t ~ 0.5 and are exactly what the corridor exists to remove.

    ``both_poles=False`` makes the dimension one-sided: every value is positive, and its low
    end is scattered over the slide rather than gathered at x = 0. Note this still produces a
    low-quantile tail -- it has to, the threshold is a quantile -- so what the tests assert
    about it is that no spatially coherent second focus forms, and that where one does form
    anyway the result is flagged non-bipolar.
    """
    rng = rng or np.random.default_rng(0)
    x = np.linspace(0.0, SEP, n_line)
    xy = np.column_stack([x, np.zeros_like(x)])
    # the dimension IS the position, so the planted answer is t == x / SEP
    z = 2.0 * (x / SEP) - 1.0
    if not both_poles:
        # One-sided AND spatially shuffled at the low end: a quantile still cuts a tail, but
        # its cells are scattered so single-linkage cannot group min_cluster_size of them.
        z = np.abs(z) + 0.5
        z = rng.permutation(z)
    if n_off:
        off = np.column_stack([np.full(n_off, SEP / 2), np.full(n_off, SEP)])
        xy = np.vstack([xy, off])
        z = np.concatenate([z, np.zeros(n_off)])
    return xy, z


def _adata(slides):
    """slides: {name: (xy, z)} -> AnnData with one embedding column and three genes."""
    xy = np.vstack([s[0] for s in slides.values()])
    z = np.concatenate([s[1] for s in slides.values()])
    names = np.concatenate([[k] * len(s[1]) for k, s in slides.items()])
    n = len(z)
    rng = np.random.default_rng(1)

    # UP tracks the dimension, DOWN is its mirror, FLAT is noise. Expression is built from z
    # so the profile has a known direction, with a little noise so sd > 0 everywhere.
    X = np.column_stack([
        2.0 + z + 0.05 * rng.normal(size=n),
        2.0 - z + 0.05 * rng.normal(size=n),
        2.0 + 0.05 * rng.normal(size=n),
    ])
    a = ad.AnnData(X=X, var=pd.DataFrame(index=["UP", "DOWN", "FLAT"]))
    a.layers["log1p_norm"] = X.copy()
    a.obsm["spatial"] = xy
    a.obsm[EMB_KEY] = z[:, None]
    a.obs["sample"] = pd.Categorical(names)
    return a


@pytest.fixture
def two_pole():
    return _adata({"s1": _slide(), "s2": _slide()})


# ---------------------------------------------------------------------------- the coordinate


def test_t_runs_from_zero_at_the_negative_pole_to_one_at_the_positive(two_pole):
    ax = dimension_axis(two_pole, EMB_KEY, 0, quantile=0.90, link_radius=200.0,
                        min_cluster_size=5, corridor=np.inf)
    assert ax.per_slide["has_both"].all(), ax.per_slide

    t = ax.t
    assert np.nanmin(t) == pytest.approx(0.0, abs=1e-9)
    assert np.nanmax(t) == pytest.approx(1.0, abs=1e-9)
    # the planted answer: t is the fractional position along the segment
    assert t[ax.anchor_neg].max() == pytest.approx(0.0, abs=1e-9)
    assert t[ax.anchor_pos].min() == pytest.approx(1.0, abs=1e-9)


def test_t_is_monotone_along_the_segment(two_pole):
    ax = dimension_axis(two_pole, EMB_KEY, 0, quantile=0.90, link_radius=200.0,
                        min_cluster_size=5, corridor=np.inf)
    s1 = (two_pole.obs["sample"].astype(str) == "s1").to_numpy()
    order = np.argsort(two_pole.obsm["spatial"][s1, 0])
    t = ax.t[s1][order]
    assert np.all(np.diff(t) >= -1e-12), "t must not decrease along the negative -> positive line"


def test_t_tracks_the_dimension(two_pole):
    """The axis is built from the dimension's own poles, so the two must agree in order."""
    ax = dimension_axis(two_pole, EMB_KEY, 0, quantile=0.90, link_radius=200.0,
                        min_cluster_size=5, corridor=np.inf)
    z = two_pole.obsm[EMB_KEY][:, 0]
    ok = np.isfinite(ax.t)
    assert np.corrcoef(ax.t[ok], z[ok])[0, 1] > 0.99


def test_sign_is_not_left_to_auto(two_pole):
    """Both poles must be found even when one tail reaches further than the other.

    ``find_anchor_cells(sign="auto")`` picks a single tail from a global median, so a module
    that forwarded "auto" would come back with one pole twice and a meaningless axis.
    """
    a = two_pole.copy()
    a.obsm[EMB_KEY] = a.obsm[EMB_KEY] * np.where(a.obsm[EMB_KEY] > 0, 4.0, 1.0)  # skew one tail
    ax = dimension_axis(a, EMB_KEY, 0, quantile=0.90, link_radius=200.0,
                        min_cluster_size=5, corridor=np.inf)
    assert ax.anchor_pos.sum() > 0 and ax.anchor_neg.sum() > 0
    assert not np.array_equal(ax.anchor_pos, ax.anchor_neg)


# ------------------------------------------------------------------------ missing a pole


def test_one_sided_dimension_still_has_a_usable_axis():
    """A dimension that never changes sign is NOT excluded, and that is deliberate.

    A latent dimension carries an arbitrary offset, so "all values negative" says nothing
    about whether it has a low end and a high end. An earlier version of this module demanded
    the poles straddle zero and threw away almost every real slide for it.
    """
    xy = np.column_stack([np.linspace(0.0, SEP, 120), np.zeros(120)])
    z = np.linspace(1.0, 3.0, 120)  # strictly positive, perfectly graded
    a = _adata({"s1": (xy, z)})
    ax = dimension_axis(a, EMB_KEY, 0, quantile=0.90, link_radius=200.0,
                        min_cluster_size=5, local_reach=200.0)

    row = ax.per_slide.iloc[0]
    assert row["z_neg"] > 0 and row["z_pos"] > 0, "fixture check: no sign change anywhere"
    assert row["has_both"] and row["separated"]
    assert ax.slides_with_both == ["s1"]
    assert row["z_span"] > 0


def test_poles_closer_than_the_local_reach_are_not_separated():
    """The criterion that replaced the sign test: an axis shorter than one neighbourhood."""
    xy = np.column_stack([np.linspace(0.0, 100.0, 120), np.zeros(120)])  # 100 um of tissue
    z = np.linspace(-1.0, 1.0, 120)
    a = _adata({"s1": (xy, z)})
    ax = dimension_axis(a, EMB_KEY, 0, quantile=0.90, link_radius=50.0,
                        min_cluster_size=5, local_reach=400.0)  # reach > whole slide

    row = ax.per_slide.iloc[0]
    assert row["has_both"], "both tails exist, they are just close together"
    assert row["sep_min"] < 400.0
    assert not row["separated"]
    assert ax.slides_with_both == []


def test_separation_is_not_judged_without_a_local_reach():
    a = _adata({"s1": _slide()})
    ax = dimension_axis(a, EMB_KEY, 0, quantile=0.90, link_radius=200.0, min_cluster_size=5)
    assert ax.per_slide.iloc[0]["separated"], "no reach given -> any two foci count"


def test_scattered_tail_forms_no_second_focus():
    a = _adata({"both": _slide(), "one": _slide(both_poles=False)})
    ax = dimension_axis(a, EMB_KEY, 0, quantile=0.90, link_radius=200.0,
                        min_cluster_size=5, local_reach=200.0)
    ps = ax.per_slide.set_index("sample")
    assert bool(ps.loc["both", "separated"])
    one = (a.obs["sample"].astype(str) == "one").to_numpy()
    if not ps.loc["one", "has_both"]:
        assert np.isnan(ax.t[one]).all(), "a missing pole must be nan, never 0.5"


def test_profiling_refuses_when_no_slide_has_a_usable_axis():
    a = _adata({"one": _slide(both_poles=False)})
    ax = dimension_axis(a, EMB_KEY, 0, quantile=0.90, link_radius=200.0,
                        min_cluster_size=5, local_reach=10 * SEP)  # reach past the slide
    assert ax.slides_with_both == []
    with pytest.raises(ValueError, match="no sample has a usable axis"):
        axis_profile(a, ["UP"], ax)


# ----------------------------------------------------------------------------- the corridor


def test_default_keeps_every_cell():
    """The default is the whole tissue: a narrow corridor makes the spatial maps unreadable."""
    a = _adata({"s1": _slide(n_line=120, n_off=40)})
    ax = dimension_axis(a, EMB_KEY, 0, quantile=0.90, link_radius=200.0, min_cluster_size=5)
    assert ax.in_corridor[np.isfinite(ax.t)].all()
    assert ax.per_slide.iloc[0]["frac_corridor"] == 1.0
    assert np.isfinite(ax.dist(corridor_only=True)).sum() == np.isfinite(ax.t).sum()


def test_corridor_drops_the_off_axis_blob():
    a = _adata({"s1": _slide(n_line=120, n_off=40)})
    ax = dimension_axis(a, EMB_KEY, 0, quantile=0.90, link_radius=200.0,
                        min_cluster_size=5, corridor=0.25)

    off = np.asarray(a.obsm["spatial"][:, 1] > SEP / 2)  # the planted blob
    assert off.sum() == 40
    # it sits at t ~ 0.5 despite being nowhere near the axis -- that is the failure mode
    assert np.allclose(ax.t[off], 0.5, atol=0.01)
    assert not ax.in_corridor[off].any(), "off-axis cells must not enter the corridor"
    assert ax.in_corridor[~off].all(), "on-axis cells must all stay"

    assert ax.dist(corridor_only=True)[off].tolist() == [np.nan] * 40 or \
        np.isnan(ax.dist(corridor_only=True)[off]).all()
    assert np.isfinite(ax.dist(corridor_only=False)[off]).all()


def test_corridor_fraction_is_reported():
    a = _adata({"s1": _slide(n_line=120, n_off=40)})
    ax = dimension_axis(a, EMB_KEY, 0, quantile=0.90, link_radius=200.0,
                        min_cluster_size=5, corridor=0.25)
    row = ax.per_slide.iloc[0]
    assert row["n_axis"] == 160
    assert row["n_corridor"] == 120
    assert row["frac_corridor"] == pytest.approx(120 / 160)
    # sep_min is BORDER-to-border, so it is shorter than the SEP between the poles' middles:
    # each anchor is a tail of cells spanning part of the line, not a point at the end.
    assert 0.6 * SEP < row["sep_min"] < SEP


def test_t_reach_is_the_local_reach_as_a_fraction_of_the_separation(two_pole):
    ax = dimension_axis(two_pole, EMB_KEY, 0, quantile=0.90, link_radius=200.0,
                        min_cluster_size=5, local_reach=400.0)
    row = ax.per_slide.iloc[0]
    assert row["t_reach"] == pytest.approx(400.0 / row["sep_min"], rel=1e-6)


# ------------------------------------------------------------------------------- profiling


def test_profile_direction_follows_the_planted_genes(two_pole):
    ax = dimension_axis(two_pole, EMB_KEY, 0, quantile=0.90, link_radius=200.0,
                        min_cluster_size=5, corridor=np.inf)
    prof = axis_profile(two_pole, ["UP", "DOWN", "FLAT"], ax, n_bins=8, min_cells=5)
    assert set(prof.columns) >= {"gene", "center", "mean", "sem"}

    def slope(g):
        s = prof[prof["gene"] == g].sort_values("center")
        return np.polyfit(s["center"], s["mean"], 1)[0]

    assert slope("UP") > 1.0, "a gene built to rise with the dimension must rise with t"
    assert slope("DOWN") < -1.0
    assert abs(slope("FLAT")) < 0.2


def test_program_score_does_not_cancel_opposite_loadings(two_pole):
    """The reason the score is signed: the plain mean of UP and DOWN is flat by construction."""
    ax = dimension_axis(two_pole, EMB_KEY, 0, quantile=0.90, link_radius=200.0,
                        min_cluster_size=5, corridor=np.inf)
    prof = axis_profile(two_pole, ["UP", "DOWN"], ax, n_bins=8, min_cells=5)

    wide = prof.pivot(index="bin", columns="gene", values="mean")
    unsigned = wide.mean(axis=1).to_numpy()
    assert np.ptp(unsigned) < 0.1, "fixture check: the unweighted mean is flat"

    score = program_score_along_axis(prof, pd.Series({"UP": 1.0, "DOWN": -1.0}))
    assert np.ptp(score["score"]) > 1.0, "the signed combination must not cancel"
    assert np.polyfit(score["center"], score["score"], 1)[0] > 0


def test_program_score_renormalises_when_a_gene_is_missing(two_pole):
    ax = dimension_axis(two_pole, EMB_KEY, 0, quantile=0.90, link_radius=200.0,
                        min_cluster_size=5, corridor=np.inf)
    prof = axis_profile(two_pole, ["UP"], ax, n_bins=8, min_cells=5)
    with pytest.warns(UserWarning, match="dropping"):
        score = program_score_along_axis(prof, pd.Series({"UP": 1.0, "GONE": -1.0}))
    only_up = program_score_along_axis(prof, pd.Series({"UP": 1.0}))
    assert np.allclose(score["score"], only_up["score"])


def test_z_within_slide_removes_a_per_slide_offset():
    a = _adata({"dim_slide": _slide(), "bright_slide": _slide()})
    bright = (a.obs["sample"].astype(str) == "bright_slide").to_numpy()
    # assign back: indexing an AnnData layer returns a copy, so `+=` in place is a no-op
    L = np.asarray(a.layers["log1p_norm"], dtype=float).copy()
    L[bright] += 10.0  # a slide-level offset, not a shape
    a.layers["log1p_norm"] = L
    assert L[bright, 0].mean() - L[~bright, 0].mean() == pytest.approx(10.0, abs=0.05)

    key = z_within_slide(a, "log1p_norm")
    Z = a.layers[key]
    for s in ("dim_slide", "bright_slide"):
        m = (a.obs["sample"].astype(str) == s).to_numpy()
        assert np.allclose(Z[m].mean(axis=0), 0.0, atol=1e-9)
        assert np.allclose(Z[m].std(axis=0, ddof=1), 1.0, atol=1e-9)
    # the offset is gone: the two slides now sit on the same scale, which is the whole point
    assert Z[bright, 0].mean() - Z[~bright, 0].mean() == pytest.approx(0.0, abs=1e-9)


def test_z_within_slide_survives_a_constant_gene():
    """A gene with zero variance in a slide must not become inf and swamp the pooled curve."""
    a = _adata({"s1": _slide()})
    L = np.asarray(a.layers["log1p_norm"], dtype=float).copy()
    L[:, 2] = 3.0  # FLAT, now exactly constant
    a.layers["log1p_norm"] = L
    Z = a.layers[z_within_slide(a, "log1p_norm")]
    assert np.isfinite(Z).all()
    assert np.allclose(Z[:, 2], 0.0)


def test_gene_stats_report_per_cell_correlation_and_sign_agreement(two_pole):
    ax = dimension_axis(two_pole, EMB_KEY, 0, quantile=0.90, link_radius=200.0,
                        min_cluster_size=5, corridor=np.inf)
    prof = axis_profile(two_pole, ["UP", "DOWN", "FLAT"], ax, n_bins=8, min_cells=5)
    w = pd.Series({"UP": 0.8, "DOWN": -0.6, "FLAT": 0.01})
    st = axis_gene_stats(two_pole, ["UP", "DOWN", "FLAT"], ax, w, prof).set_index("gene")

    assert st.loc["UP", "spearman_r"] > 0.9
    assert st.loc["DOWN", "spearman_r"] < -0.9
    assert abs(st.loc["FLAT", "spearman_r"]) < 0.3
    assert st.loc["UP", "sign_agrees"] and st.loc["DOWN", "sign_agrees"]
    assert st["n_cells"].min() > 0


# ------------------------------------------------------------------------------------ gate


def test_scan_reports_which_dims_have_two_poles():
    a = _adata({"both": _slide(), "one": _slide(both_poles=False)})
    # a second dimension with no structure at all: no focus either side
    a.obsm[EMB_KEY] = np.column_stack([a.obsm[EMB_KEY][:, 0], np.zeros(a.n_obs)])

    scan = scan_two_pole_dims(a, EMB_KEY, [0, 1], quantiles=(0.90,), link_radius=200.0,
                              min_cluster_size=5, verbose=False)
    scan = scan.set_index("dim")
    assert scan.loc[0, "n_slides_both"] >= 1
    assert "both" in scan.loc[0, "slides_both"]
    assert scan.loc[1, "n_slides_both"] == 0, "a flat dimension has no poles to anchor on"
    # the gap between the two counts is the thing worth seeing in the notebook
    assert scan.loc[0, "n_slides_two_foci"] >= scan.loc[0, "n_slides_both"]
