"""Three alternative per-window normalizations for the attention flow pipeline.

Each function here is a standalone copy of
``interscale.evaluation.net_streams.compute_hierarchical_net_flow``, changed in exactly one
place: how the denominator that rescales a window's flow matrix is chosen. The three are kept
separate rather than combined, so each can be read and run on its own and the three effects are
never mixed into one number.

This module lives in the reproducibility package, not in ``interscale``, because these are
exploratory variants for one question raised in review discussion -- whether the original
pipeline's ``/ max(abs(entries))`` per window is distorting the flow estimate -- not a change to
the method the paper reports. ``interscale`` is unmodified.

Background (see ``notebooks/melton_jimenez_25/Interaction_analysis.ipynb`` for the original):
the per-window directed flow (``compute_net=False``) and net flow (``compute_net=True``,
``agg.T - agg``) are each divided by that window's own largest absolute entry before windows are
averaged into one value per FOV and FOVs into one value per condition. Three properties of that
scheme motivate the variants below:

1. **max is sensitive to a single outlier pair.** Across the 596 ``sliding_window_square``
   windows of melton25 (seed 42, gene arm), the window's max is 2.5-8.9x (information flow) or
   1.65-5.8x (net flow) its off-diagonal standard deviation -- one pair routinely sets the scale
   for the other ~70. -> **std normalization**.
2. **The denominator is noisiest exactly where it is most consequential.** A single window's max
   (or std) is one number estimated from that window's own cells, and is itself most unstable in
   small windows -- measured: window-wide max is negatively correlated with window size
   (Spearman -0.65 for information flow, -0.48 for net flow), so smaller windows swing the
   denominator more. -> **FOV-pooled normalization**: the denominator is computed once from every
   window belonging to one FOV (6-11 windows, median 8), then applied to each of that FOV's
   windows before they are averaged.
3. **Each condition normalizes itself**, so a systematic difference in overall attention
   magnitude between ND and T1D is absorbed by each condition's own scale rather than showing up
   as a comparable number. -> **condition-pooled normalization**: the denominator is computed
   once from every window of a condition (or of "all_samples"), then applied to each window
   before FOV and condition averaging.

Signature difference from ``net_streams.compute_hierarchical_net_flow``: these take ``obs`` and
``attn`` directly instead of an ``AnnData``. The original function only ever reads
``adata.obs[...]`` and ``adata.obsm["_attn_matrix"]``; building a minimal AnnData just to hand it
those two objects back would needlessly load the rest of the (multi-GB) object and isn't needed
to answer a normalization question.

Runnable check against the three cached seed-40 flow CSVs (confirms this module reproduces the
original scheme when asked to, e.g. inside ``compute_hierarchical_net_flow_std_norm`` with
``ddof=0`` swapped for a max -- see the notebook's first section for the actual comparison):

    python -c "
    import h5py, numpy as np, pandas as pd
    from src.flow_normalization_variants import compute_hierarchical_net_flow_std_norm
    with h5py.File('/lustre/.../melton25_pp.h5ad', 'r') as f:
        ...
    "
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _window_cell_type_sums(obs, attn, window_key, cell_type_col, cell_types):
    """Shared first pass: per-window (totals, counts), summed over cell-type pairs.

    Not one of the three normalization approaches -- this is the part all three (and the
    original) do identically, so it is factored out to avoid three copies of the same
    O(n_cells) loop silently drifting apart. Returns ``{window: (totals, counts)}`` where
    ``totals[s, r]`` is the SUM (not yet divided by pair count) of attention sent by type ``s``
    to type ``r`` in that window, and ``counts[k]`` is the number of type-``k`` cells.
    """
    n_types = len(cell_types)
    window_groups = obs.groupby(window_key, observed=True).indices
    codes_all = pd.Categorical(obs[cell_type_col], categories=cell_types).codes.astype(np.intp)
    if not (codes_all >= 0).all():
        raise ValueError(f"{cell_type_col} has values outside `cell_types`")

    out = {}
    for win, rows in window_groups.items():
        rows = np.asarray(rows)
        n_win = len(rows)
        if n_win == 0:
            continue
        A = attn[rows][:, :n_win]
        codes = codes_all[rows]

        row_sums = np.zeros((n_types, n_win), dtype=np.float64)
        for k in range(n_types):
            mask = codes == k
            if mask.any():
                row_sums[k] = A[mask].sum(axis=0, dtype=np.float64)

        totals = np.zeros((n_types, n_types), dtype=np.float64)
        for k in range(n_types):
            mask = codes == k
            if mask.any():
                totals[:, k] = row_sums[:, mask].sum(axis=1)

        counts = np.bincount(codes, minlength=n_types).astype(np.float64)
        out[win] = (totals, counts)
    return out


def _agg_and_net(totals, counts, cell_types, compute_net):
    """``totals``/``counts`` -> (agg_matrix, net_matrix), unnormalized. Shared by all three."""
    denom = np.outer(counts, counts)
    agg_matrix = pd.DataFrame(
        np.divide(totals, denom, out=np.zeros_like(totals), where=denom > 0),
        index=cell_types,
        columns=cell_types,
    )
    if compute_net:
        net_matrix = agg_matrix.T - agg_matrix
    else:
        net_matrix = agg_matrix.T.copy()
        for ct_r in cell_types:
            net_matrix.loc[ct_r, ct_r] = 0
    return agg_matrix, net_matrix


def _sample_and_condition_aggregation(
    window_results, obs, window_key, sample_key, condition_key, cell_types, return_samples=False
):
    """Window -> FOV -> condition averaging, identical to the original function's steps 2-3.

    ``return_samples=True`` additionally attaches the per-FOV mean matrices under
    ``final_results[cond]["samples"]`` (``{fov: DataFrame}``) -- the original function discards
    these once the condition-level mean/std are taken. Needed to decompose a condition's flow
    into S and K *per FOV* (so their across-FOV std can be computed directly, rather than
    approximated from F's own std) rather than only at the already-averaged condition level.
    """
    sample_net_flows = {}
    sample_to_wins = obs.groupby(sample_key, observed=True)[window_key].unique()
    for s, win_ids in sample_to_wins.items():
        flows = [window_results[w].values for w in win_ids if w in window_results]
        if flows:
            sample_net_flows[s] = pd.DataFrame(
                np.nanmean(np.stack(flows), axis=0), index=cell_types, columns=cell_types
            )
    return _condition_aggregation(sample_net_flows, obs, sample_key, condition_key, cell_types, return_samples)


def _condition_aggregation(sample_net_flows, obs, sample_key, condition_key, cell_types, return_samples=False):
    """FOV -> condition mean and std, the original function's step 3."""
    final_results = {}
    if condition_key is not None:
        sample_to_cond = obs.groupby(sample_key, observed=True)[condition_key].first()
        for cond in obs[condition_key].unique():
            relevant_samples = [s for s in sample_to_cond[sample_to_cond == cond].index if s in sample_net_flows]
            flows = [sample_net_flows[s].values for s in relevant_samples]
            if flows:
                stacked = np.stack(flows)
                final_results[cond] = {
                    "mean": pd.DataFrame(np.nanmean(stacked, axis=0), index=cell_types, columns=cell_types),
                    "std": pd.DataFrame(np.nanstd(stacked, axis=0), index=cell_types, columns=cell_types),
                }
                if return_samples:
                    final_results[cond]["samples"] = {s: sample_net_flows[s] for s in relevant_samples}
    else:
        flows = [df.values for df in sample_net_flows.values()]
        if flows:
            stacked = np.stack(flows)
            final_results["all_samples"] = {
                "mean": pd.DataFrame(np.nanmean(stacked, axis=0), index=cell_types, columns=cell_types),
                "std": pd.DataFrame(np.nanstd(stacked, axis=0), index=cell_types, columns=cell_types),
            }
            if return_samples:
                final_results["all_samples"]["samples"] = dict(sample_net_flows)
    return final_results


# ---------------------------------------------------------------------------------------------
# Approach 1: std normalization
# ---------------------------------------------------------------------------------------------


def compute_hierarchical_net_flow_std_norm(
    obs,
    attn,
    window_key="sliding_window_assignment",
    sample_key="fov",
    condition_key=None,
    cell_type_col="cell_type_coarse",
    compute_net=True,
    return_samples=False,
):
    """Same pipeline as the original, but normalizes each window by STD instead of max.

    Divides each window's flow matrix by the standard deviation of its off-diagonal entries,
    instead of the largest absolute entry. The max pins one pair to +-1 and compresses the rest of the window into a fraction of that
    range; dividing by std spreads the bulk of the pairs out more evenly and is not set by a
    single outlier entry. Trade-off, stated rather than hidden: the result is no longer bounded
    in [-1, 1] (it behaves like a z-score), and std from <=72 off-diagonal entries (9 cell types)
    is itself a small-sample estimate -- noisy exactly where few cell types are present in a
    window.

    Parameters mirror ``interscale.evaluation.net_streams.compute_hierarchical_net_flow``,
    except ``adata`` is replaced by ``obs`` (its ``.obs``) and ``attn`` (its
    ``obsm["_attn_matrix"]``) -- see the module docstring for why.
    """
    cell_types = sorted(obs[cell_type_col].unique())
    n_types = len(cell_types)
    off_mask = ~np.eye(n_types, dtype=bool)

    per_window = _window_cell_type_sums(obs, attn, window_key, cell_type_col, cell_types)

    window_results = {}
    for win, (totals, counts) in per_window.items():
        _, net_matrix = _agg_and_net(totals, counts, cell_types, compute_net)
        denom = net_matrix.values[off_mask].std()
        if denom > 0:
            net_matrix = net_matrix / denom
        window_results[win] = net_matrix

    return _sample_and_condition_aggregation(
        window_results, obs, window_key, sample_key, condition_key, cell_types, return_samples=return_samples
    )


# ---------------------------------------------------------------------------------------------
# Baseline: the original per-window max normalization, copied (not just wrapped) for one reason
# only -- interscale.evaluation.net_streams.compute_hierarchical_net_flow does not expose its
# per-FOV intermediate matrices, so the already-cached flow_gene_*.csv baseline cannot be
# decomposed into S and K with a properly computed across-FOV std. This is not one of the three
# approaches under test; it is the unmodified original scheme, reproduced here only so the S/K
# panels can treat the baseline on the same footing as the three variants. Verified against the
# cached flow_gene_42.csv in the notebook before being trusted for that purpose.
# ---------------------------------------------------------------------------------------------


def compute_hierarchical_net_flow_max_norm(
    obs,
    attn,
    window_key="sliding_window_assignment",
    sample_key="fov",
    condition_key=None,
    cell_type_col="cell_type_coarse",
    compute_net=True,
    return_samples=False,
):
    """The original per-window max normalization.

    See the section banner above for why this copy exists alongside the three variants.
    """
    cell_types = sorted(obs[cell_type_col].unique())
    per_window = _window_cell_type_sums(obs, attn, window_key, cell_type_col, cell_types)

    window_results = {}
    for win, (totals, counts) in per_window.items():
        _, net_matrix = _agg_and_net(totals, counts, cell_types, compute_net)
        denom = np.max(np.abs(net_matrix.values))
        if denom > 0:
            net_matrix = net_matrix / denom
        window_results[win] = net_matrix

    return _sample_and_condition_aggregation(
        window_results, obs, window_key, sample_key, condition_key, cell_types, return_samples=return_samples
    )


# ---------------------------------------------------------------------------------------------
# Approach 2: FOV-pooled normalization
# ---------------------------------------------------------------------------------------------


def compute_hierarchical_net_flow_fov_norm(
    obs,
    attn,
    window_key="sliding_window_assignment",
    sample_key="fov",
    condition_key=None,
    cell_type_col="cell_type_coarse",
    compute_net=True,
    return_samples=False,
):
    """Same pipeline as the original, but pools the normalization denominator across one FOV.

    The max-abs denominator is computed once per FOV, from every window belonging to that FOV
    pooled together, and applied to each of that FOV's windows -- rather than each window
    picking its own max. melton25's 71 FOVs carry 6-11 ``sliding_window_square`` windows each (median 8); pooling that
    many windows' raw cell-type-pair sums before taking one max is a steadier estimate than any
    single window's own max, which is what made that denominator correlate with window size in
    the first place. Window-level and FOV-level AVERAGING are left exactly as in the original --
    only where the denominator comes from changes, so this isolates one variable.
    """
    cell_types = sorted(obs[cell_type_col].unique())
    per_window = _window_cell_type_sums(obs, attn, window_key, cell_type_col, cell_types)

    window_to_sample = obs.groupby(window_key, observed=True)[sample_key].first()

    # Pass 1: pool every window's raw (totals, counts) by FOV, to get one denominator per FOV.
    fov_totals = {}
    fov_counts = {}
    for win, (totals, counts) in per_window.items():
        s = window_to_sample.get(win)
        if s is None:
            continue
        if s not in fov_totals:
            fov_totals[s] = np.zeros_like(totals)
            fov_counts[s] = np.zeros_like(counts)
        fov_totals[s] += totals
        fov_counts[s] += counts

    fov_denom = {}
    for s in fov_totals:
        _, net_fov = _agg_and_net(fov_totals[s], fov_counts[s], cell_types, compute_net)
        fov_denom[s] = np.max(np.abs(net_fov.values))

    # Pass 2: each window's OWN agg/net matrix, normalized by its FOV's pooled denominator.
    window_results = {}
    for win, (totals, counts) in per_window.items():
        s = window_to_sample.get(win)
        _, net_matrix = _agg_and_net(totals, counts, cell_types, compute_net)
        denom = fov_denom.get(s, 0.0)
        if denom > 0:
            net_matrix = net_matrix / denom
        window_results[win] = net_matrix

    return _sample_and_condition_aggregation(
        window_results, obs, window_key, sample_key, condition_key, cell_types, return_samples=return_samples
    )


# ---------------------------------------------------------------------------------------------
# Approach 3: condition-pooled normalization
# ---------------------------------------------------------------------------------------------


def compute_hierarchical_net_flow_condition_norm(
    obs,
    attn,
    window_key="sliding_window_assignment",
    sample_key="fov",
    condition_key=None,
    cell_type_col="cell_type_coarse",
    compute_net=True,
    return_samples=False,
):
    """Same pipeline as the original, but pools the normalization denominator across a condition.

    The max-abs denominator is pooled across every window of a whole condition group (ND, T1D,
    or "all_samples" when ``condition_key`` is None), and that one denominator is applied to
    every window in the group. A step further than FOV-pooling: now ND and T1D no longer each
    normalize to their own scale,
    so a systematic difference in overall attention magnitude between conditions is no longer
    silently absorbed by each condition's own normalization. Whether that is desirable depends on
    the question -- it is a precondition for comparing MAGNITUDE between conditions, which this
    analysis otherwise argues against relying on; see the robustness summary in the notebook for
    whether it actually changes anything here.
    """
    cell_types = sorted(obs[cell_type_col].unique())

    per_window = _window_cell_type_sums(obs, attn, window_key, cell_type_col, cell_types)
    window_to_sample = obs.groupby(window_key, observed=True)[sample_key].first()

    if condition_key is not None:
        sample_to_cond = obs.groupby(sample_key, observed=True)[condition_key].first()
        window_to_group = window_to_sample.map(sample_to_cond)
    else:
        window_to_group = pd.Series("all_samples", index=window_to_sample.index)

    # Pass 1: pool every window's raw (totals, counts) by condition group.
    group_totals = {}
    group_counts = {}
    for win, (totals, counts) in per_window.items():
        g = window_to_group.get(win)
        if g is None:
            continue
        if g not in group_totals:
            group_totals[g] = np.zeros_like(totals)
            group_counts[g] = np.zeros_like(counts)
        group_totals[g] += totals
        group_counts[g] += counts

    group_denom = {}
    for g in group_totals:
        _, net_group = _agg_and_net(group_totals[g], group_counts[g], cell_types, compute_net)
        group_denom[g] = np.max(np.abs(net_group.values))

    # Pass 2: each window's OWN agg/net matrix, normalized by its condition group's denominator.
    window_results = {}
    for win, (totals, counts) in per_window.items():
        g = window_to_group.get(win)
        _, net_matrix = _agg_and_net(totals, counts, cell_types, compute_net)
        denom = group_denom.get(g, 0.0)
        if denom > 0:
            net_matrix = net_matrix / denom
        window_results[win] = net_matrix

    return _sample_and_condition_aggregation(
        window_results, obs, window_key, sample_key, condition_key, cell_types, return_samples=return_samples
    )


# ---------------------------------------------------------------------------------------------
# Approach 4: cell-count-weighted window -> FOV mean
# ---------------------------------------------------------------------------------------------


def compute_hierarchical_net_flow_cellweighted(
    obs,
    attn,
    window_key="sliding_window_assignment",
    sample_key="fov",
    condition_key=None,
    cell_type_col="cell_type_coarse",
    compute_net=True,
    return_samples=False,
):
    """Same pipeline as the original, but weights each window by its cell pairs when averaging.

    Each window keeps the original per-window max normalisation. Only the window -> FOV mean
    changes: entry ``(s, r)`` of a window enters with weight ``n_s * n_r``, the number of
    sender-receiver cell pairs it was averaged over, instead of every window counting once. A
    window holding one Alpha cell then no longer weighs as much, for the Alpha pairs, as one
    holding two hundred. The weight is symmetric in ``s`` and ``r``, so net flow stays
    antisymmetric. With equal counts in every window this reduces to the original.
    """
    cell_types = sorted(obs[cell_type_col].unique())
    per_window = _window_cell_type_sums(obs, attn, window_key, cell_type_col, cell_types)

    window_results, window_weights = {}, {}
    for win, (totals, counts) in per_window.items():
        _, net_matrix = _agg_and_net(totals, counts, cell_types, compute_net)
        denom = np.max(np.abs(net_matrix.values))
        if denom > 0:
            net_matrix = net_matrix / denom
        window_results[win] = net_matrix.values
        window_weights[win] = np.outer(counts, counts)

    sample_net_flows = {}
    sample_to_wins = obs.groupby(sample_key, observed=True)[window_key].unique()
    for s, win_ids in sample_to_wins.items():
        wins = [w for w in win_ids if w in window_results]
        if not wins:
            continue
        values = np.stack([window_results[w] for w in wins])
        weights = np.stack([window_weights[w] for w in wins])
        wsum = weights.sum(axis=0)
        mean = np.divide((values * weights).sum(axis=0), wsum, out=np.full(wsum.shape, np.nan), where=wsum > 0)
        sample_net_flows[s] = pd.DataFrame(mean, index=cell_types, columns=cell_types)

    return _condition_aggregation(sample_net_flows, obs, sample_key, condition_key, cell_types, return_samples)
