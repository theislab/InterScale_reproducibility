"""Within-window label permutation for the attention net flow, and its observed-vs-null panel.

The shuffle permutes the cell type labels inside each sliding window and recomputes the flow
from the same relevance matrix, so the attention never changes and only the mapping cell -> label
moves. See figures/SF_X_melton_flow_reproducibility/attn_matrix_ablation.qmd.
"""

from interscale.evaluation.net_streams import compute_hierarchical_net_flow

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns


def run_spatial_permutation_test(
    adata,
    n_permutations=100,
    window_key="sliding_window_assignment",
    sample_key="fov",
    condition_key=None,
    cell_type_col="cell_type_coarse",
    attn_matrix_key="_attn_matrix",
    compute_net=True,
    random_seed=42,
):
    """Performs a spatial permutation test to evaluate the statistical significance.

    of inferred sender-receiver net flows by shuffling cell type identities within
    each sliding window.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix containing attention matrices in .obsm['_attn_matrix'].
    n_permutations : int
        Number of null permutations to execute.
    window_key : str
        Obs column specifying sliding window assignments.
    sample_key : str
        Obs column specifying sample/FOV identifiers.
    condition_key : str or None
        Obs column specifying experimental conditions.
    cell_type_col : str
        Obs column containing categorical cell type labels.
    compute_net : bool
        Whether to calculate directional net flow (True) or raw incoming flow (False).
    random_seed : int
        Seed for numerical reproducibility.

    Returns
    -------
    results_dict : dict
        Contains 'observed', 'null_mean', 'null_std', 'z_scores', and 'p_values' DataFrames per condition.
    """
    np.random.seed(random_seed)

    # 1. Compute real observed flow hierarchy
    observed_results = compute_hierarchical_net_flow(
        adata,
        window_key=window_key,
        sample_key=sample_key,
        condition_key=condition_key,
        cell_type_col=cell_type_col,
        attn_matrix_key=attn_matrix_key,
        compute_net=compute_net,
    )

    cell_types = sorted(adata.obs[cell_type_col].unique())
    conditions = list(observed_results.keys())

    # Initialize storage for null distributions per condition
    null_distributions = {cond: np.zeros((n_permutations, len(cell_types), len(cell_types))) for cond in conditions}

    adata_permuted = adata.copy()

    # 2. Run permutation loop
    for p in range(n_permutations):
        # Permute cell types within each window to preserve local density/window size while breaking spatial topology
        permuted_types = adata.obs[cell_type_col].values.copy()

        for win in adata.obs[window_key].unique():
            win_idx = np.where(adata.obs[window_key] == win)[0]
            permuted_types[win_idx] = np.random.permutation(permuted_types[win_idx])

        adata_permuted.obs[cell_type_col] = pd.Categorical(permuted_types, categories=cell_types)

        # Re-compute net flow on permuted labels
        perm_results = compute_hierarchical_net_flow(
            adata_permuted,
            window_key=window_key,
            sample_key=sample_key,
            condition_key=condition_key,
            cell_type_col=cell_type_col,
            attn_matrix_key=attn_matrix_key,
            compute_net=compute_net,
        )

        for cond in conditions:
            null_distributions[cond][p, :, :] = perm_results[cond]["mean"].values

    # 3. Compute empirical P-values and Z-scores
    statistical_summary = {}

    for cond in conditions:
        obs_matrix = observed_results[cond]["mean"].values
        null_stack = null_distributions[cond]

        null_mean = np.nanmean(null_stack, axis=0)
        null_std = np.nanstd(null_stack, axis=0) + 1e-9

        # Calculate Z-score: (Observed - Mean_Null) / Std_Null
        z_scores = (obs_matrix - null_mean) / null_std

        # Empirical two-tailed p-value
        # Count how many null values are more extreme than the observed flow
        abs_obs = np.abs(obs_matrix)
        abs_null = np.abs(null_stack)
        p_values = (np.sum(abs_null >= abs_obs[np.newaxis, :, :], axis=0) + 1) / (n_permutations + 1)

        statistical_summary[cond] = {
            "observed": observed_results[cond]["mean"],
            "null_mean": pd.DataFrame(null_mean, index=cell_types, columns=cell_types),
            "null_std": pd.DataFrame(null_std, index=cell_types, columns=cell_types),
            "z_scores": pd.DataFrame(z_scores, index=cell_types, columns=cell_types),
            "p_values": pd.DataFrame(p_values, index=cell_types, columns=cell_types),
        }

    return statistical_summary


def plot_permutation_comparison(
    stat_summary,
    condition_name="all_samples",
    shared_scale=True,
    vlim_obs=None,
    vlim_null=None,
    figsize=(14, 6),
    cmap=None,
):
    """Plots side-by-side comparison of observed net flows versus null model net flows.

    with controlled colorbar limits to demonstrate spatial specificity for reviewers.

    Parameters
    ----------
    stat_summary : dict
        Output dictionary from `run_spatial_permutation_test`.
    condition_name : str
        Condition key to visualize (e.g., 'all_samples').
    shared_scale : bool
        If True, locks both heatmaps to the same color scale (derived from observed flows).
        If False, uses separate color scales for observed and null heatmaps.
    vlim_obs : float or tuple or None
        Symmetric limit for observed flow colorbar (e.g., 0.4 sets [-0.4, 0.4]).
        If None, automatically derived from maximum absolute observed flow.
    vlim_null : float or tuple or None
        Symmetric limit for null flow colorbar when shared_scale=False.
        If None and shared_scale=False, derived from maximum absolute null flow.
    figsize : tuple
        Dimensions of the output figure.
    cmap : str or Colormap or None
        Divergent colormap for both heatmaps. Pass ``cfg.style.attention_cmap`` so this figure
        and the GEX-shuffling grids read as one. ``None`` keeps the previous default.
    """
    cmap = cmap or "coolwarm"  # only for a caller that predates the argument
    obs_df = stat_summary[condition_name]["observed"]
    null_df = stat_summary[condition_name]["null_mean"]
    p_vals = stat_summary[condition_name]["p_values"]

    # Calculate symmetric limits for observed data
    if vlim_obs is None:
        max_obs = np.nanmax(np.abs(obs_df.values))
        vlim_obs = max_obs if max_obs > 0 else 1.0

    if isinstance(vlim_obs, (int, float)):
        vmin_obs, vmax_obs = -vlim_obs, vlim_obs
    else:
        vmin_obs, vmax_obs = vlim_obs

    # Determine limits for the null model based on user preference
    if shared_scale:
        vmin_null, vmax_null = vmin_obs, vmax_obs
    else:
        if vlim_null is None:
            max_null = np.nanmax(np.abs(null_df.values))
            vlim_null = max_null if max_null > 0 else 0.01

        if isinstance(vlim_null, (int, float)):
            vmin_null, vmax_null = -vlim_null, vlim_null
        else:
            vmin_null, vmax_null = vlim_null

    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)

    # 1. Visualizing Observed Flow
    # Using .map instead of deprecated .applymap for pandas compatibility
    annot_func = p_vals.map
    annot_labels = annot_func(lambda v: ("***" if v < 0.001 else ("**" if v < 0.01 else ("*" if v < 0.05 else "ns"))))

    sns.heatmap(
        obs_df,
        ax=axes[0],
        cmap=cmap,
        center=0,
        vmin=vmin_obs,
        vmax=vmax_obs,
        cbar_kws={"label": "Net Flow Intensity"},
        annot=annot_labels,
        fmt="",
    )
    axes[0].set_title(
        f"Observed Net Flow ({condition_name})\n(* p<0.05, ** p<0.01, *** p<0.001)",
        fontsize=11,
    )
    axes[0].set_xlabel("Receiver Cell Type")
    axes[0].set_ylabel("Sender Cell Type")

    # 2. Visualizing Null Flow (Permuted)
    sns.heatmap(
        null_df,
        ax=axes[1],
        cmap=cmap,
        center=0,
        vmin=vmin_null,
        vmax=vmax_null,
        cbar_kws={"label": "Net Flow Intensity" + (" (Shared Scale)" if shared_scale else "")},
    )

    axes[1].set_title(
        f"Null Permuted Model Net Flow ({condition_name})\n(Spatial Topology Shuffled)",
        fontsize=11,
    )
    axes[1].set_xlabel("Receiver Cell Type")

    plt.tight_layout()
    return fig, axes
