"""Tests for ``intersection_null_test`` and ``size_matched_selection`` in ``src.loading_stability``.

Run from the repo root inside the container (see the pytest note in the repo memory)::

    python -m pytest tests/test_intersection_null.py -q
"""

import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.loading_stability import intersection_null_test, size_matched_selection  # noqa: E402

POOL = [f"g{i}" for i in range(50)]


def test_identical_sets_are_significant_and_observed_is_exact():
    sets = {s: POOL[:5] for s in range(5)}
    t = intersection_null_test(sets, POOL, n_draws=200, random_state=0)
    assert list(t["k"]) == [1, 2, 3, 4, 5]
    assert np.allclose(t["obs_mean"], 5.0)
    assert np.allclose(t["obs_sd"], 0.0)
    # 5 of 50 genes in all 5 sets is far beyond chance: every draw is below, so P hits its floor.
    assert t.loc[t.k == 5, "p"].item() == pytest.approx(1 / 201)


def test_uniform_null_mean_matches_the_hypergeometric_expectation():
    # Expected |A n B| for two random size-10 sets from 50 genes is 10 * 10 / 50 = 2.
    rng = np.random.default_rng(0)
    sets = {s: list(rng.choice(POOL, 10, replace=False)) for s in range(2)}
    t = intersection_null_test(sets, POOL, n_draws=4000, random_state=1)
    assert t.loc[t.k == 2, "null_mean"].item() == pytest.approx(2.0, abs=0.1)
    assert t.loc[t.k == 1, "null_mean"].item() == pytest.approx(10.0)


def test_weighted_null_favours_heavy_genes():
    # All weight on 10 genes: every size-10 draw is the same 10 genes, so the null intersection is 10.
    weights = np.r_[np.ones(10), np.full(40, 1e-12)]
    sets = {s: POOL[:10] for s in range(3)}
    t = intersection_null_test(sets, POOL, weights=weights, n_draws=50, random_state=0)
    assert t.loc[t.k == 3, "null_mean"].item() == pytest.approx(10.0)
    # The observed sets are exactly those genes, so the variance null explains them fully.
    assert t.loc[t.k == 3, "p"].item() == pytest.approx(1.0)


def test_bad_weights_raise():
    with pytest.raises(ValueError):
        intersection_null_test({0: POOL[:3]}, POOL, weights=np.ones(3))


def test_obs_sd_is_over_all_subsets():
    sets = {0: ["a", "b"], 1: ["a"], 2: ["c"]}
    t = intersection_null_test(sets, ["a", "b", "c", "d"], n_draws=10)
    pair_sizes = [1, 0, 0]  # {0,1}, {0,2}, {1,2}
    assert t.loc[t.k == 2, "obs_mean"].item() == pytest.approx(np.mean(pair_sizes))
    assert t.loc[t.k == 2, "obs_sd"].item() == pytest.approx(np.std(pair_sizes, ddof=1))
    assert comb(3, 2) == len(pair_sizes)


def _table(rows):
    return pd.DataFrame(rows, columns=["gene", "dim", "abs_loading", "q"])


def test_size_matched_selection_keeps_only_significant_pool_genes():
    t = _table(
        [
            ("a", 0, 0.9, 0.01),
            ("b", 0, 0.8, 0.01),
            ("c", 0, 0.7, 0.50),  # not significant
            ("d", 1, 0.9, 0.01),
            ("e", 1, 0.8, 0.01),  # outside the pool
        ]
    )
    sel = size_matched_selection(t, {"a", "b", "c", "d"}, target=10)
    assert sel == ["a", "b", "d"]


def test_size_matched_selection_grows_per_dimension_until_target():
    t = _table([("a", 0, 0.9, 0.0), ("b", 0, 0.5, 0.0), ("c", 1, 0.9, 0.0), ("d", 1, 0.5, 0.0)])
    # One gene per dimension gives {a, c}, which already reaches a target of 2.
    assert size_matched_selection(t, {"a", "b", "c", "d"}, target=2) == ["a", "c"]
    assert size_matched_selection(t, {"a", "b", "c", "d"}, target=3) == ["a", "b", "c", "d"]


def test_size_matched_selection_empty_table():
    assert size_matched_selection(_table([]), {"a"}, target=3) == []
