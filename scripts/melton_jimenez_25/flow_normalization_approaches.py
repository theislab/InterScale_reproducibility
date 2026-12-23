# %% [markdown]
# # Three alternative normalizations for the attention flow pipeline
#
# The pipeline in `Interaction_analysis.ipynb` divides every window's flow matrix by its own
# largest absolute entry before averaging windows into one value per FOV and FOVs into one value
# per condition. That choice came up in review discussion for three reasons:
#
# 1. The max is typically 2.5-8.9x the off-diagonal standard deviation, so one pair sets the
#    scale for the other ~70 -- **std normalization** instead of max.
# 2. A single window's max is noisiest exactly where it matters most: it is negatively
#    correlated with window size (Spearman -0.65 for information flow), so small windows swing
#    the denominator more -- **FOV-pooled normalization**: pool every window belonging to one
#    FOV before computing one denominator for all of them.
# 3. Each condition normalizes to its own scale, which could absorb a real magnitude difference
#    between ND and T1D -- **condition-pooled normalization**: pool every window of a whole
#    condition before computing its denominator.
#
# The three are implemented as **separate, standalone functions** in
# `src/flow_normalization_variants.py` (copied from
# `interscale.evaluation.net_streams.compute_hierarchical_net_flow`, `interscale` itself
# untouched) -- not combined, so each can be read and judged on its own. This notebook runs all
# three plus the original (loaded from the already-cached CSVs) side by side, for the gene arm's
# five seeds, and reports whether any of them changes the seed-to-seed reproducibility of
# information flow and net flow.
#
# **Scope.** Gene arm only (the arm the spatial claims rest on) -- its five seeds' raw relevance
# matrices are already cached as `attn_gene_{40..44}.npy` from the earlier permutation-null run,
# so no inference is re-run here. Runs on CPU; no GPU or model loading needed.

# %%
import sys
import time
import warnings
from itertools import combinations
from pathlib import Path

import h5py

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# %%
REPO = next((p for p in (Path.cwd(), *Path.cwd().parents) if (p / "figures" / "config.yml").is_file()), None)
if REPO is None:
    raise FileNotFoundError(f"no figures/config.yml at or above {Path.cwd()}")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

# Both trailing markers are needed. pyproject sets isort's float_to_top, which would hoist these
# imports above the sys.path block above, where src is not importable yet; the skip marker stops
# that, and the noqa silences ruff's module-level-import-not-at-top for the position that is
# correct here.
from interscale.evaluation import plot_global_directionality  # noqa: E402  # isort: skip

from src.flow_normalization_variants import (  # noqa: E402  # isort: skip
    compute_hierarchical_net_flow_cellweighted,
    compute_hierarchical_net_flow_condition_norm,
    compute_hierarchical_net_flow_fov_norm,
    compute_hierarchical_net_flow_max_norm,
    compute_hierarchical_net_flow_std_norm,
)
from src import load  # noqa: E402  # isort: skip

cfg = load(start=REPO)
st = cfg.style

DATASET = "melton25"
ARM = "gene"
SEEDS = [40, 41, 42, 43, 44]
RESULTS_DIR = cfg.results_root() / "analysis" / DATASET / "interaction_flow"
FIG_DIR = cfg.fig_dir(f"{DATASET}/interaction_flow_normalization_variants")

WINDOW_KEY = "sliding_window_square"
SAMPLE_KEY = "slide_fov"
CONDITION_KEY = "condition"
CELL_TYPE_COL = "cell_type_coarse"
H5AD = cfg.dataset_path(DATASET)

print(f"repo     {REPO}")
print(f"results  {RESULTS_DIR}")
print(f"figures  {FIG_DIR}")
print(f"h5ad     {H5AD}")

# %% [markdown]
# ## Load `obs` once (shared across seeds and approaches)
#
# Only the four columns the flow pipeline touches, read with `h5py` rather than `anndata` --
# none of these approaches need gene expression, so there is no reason to load it.


# %%
def _read_categorical(f, key):
    grp = f["obs"][key]
    codes = grp["codes"][:]
    cats = [c.decode() if isinstance(c, bytes) else c for c in grp["categories"][:]]
    return pd.Categorical.from_codes(codes, categories=cats)


with h5py.File(H5AD, "r") as f:
    obs = pd.DataFrame(
        {
            WINDOW_KEY: _read_categorical(f, WINDOW_KEY),
            CELL_TYPE_COL: _read_categorical(f, CELL_TYPE_COL),
            SAMPLE_KEY: _read_categorical(f, SAMPLE_KEY),
            CONDITION_KEY: _read_categorical(f, CONDITION_KEY),
        }
    )

CELL_TYPES = sorted(obs[CELL_TYPE_COL].unique())
print(f"{len(obs)} cells | {obs[WINDOW_KEY].nunique()} windows | {obs[SAMPLE_KEY].nunique()} FOVs")
print(f"cell types: {CELL_TYPES}")

# %% [markdown]
# ## Build the long-format `flow` frame for one approach
#
# Mirrors `extract_interaction_flow.net_flow_long`'s layout (`arm, seed, metric, condition,
# sender, receiver, flow, fov_std`) so the existing `seed_panels`/`cross_seed_panels` plotting
# code below can be reused unchanged against any of the four approaches.

# %%
METRICS = {"information_flow": False, "net_flow": True}


def build_flow_frame(approach_fn, seed, *, obs, attn):
    """One seed's flow, both metrics, every condition grouping -- for one normalization approach."""
    idx = pd.MultiIndex.from_product([CELL_TYPES, CELL_TYPES], names=["sender", "receiver"])
    frames = []
    for metric, compute_net in METRICS.items():
        for condition_key in (CONDITION_KEY, None):
            res = approach_fn(
                obs,
                attn,
                window_key=WINDOW_KEY,
                sample_key=SAMPLE_KEY,
                condition_key=condition_key,
                cell_type_col=CELL_TYPE_COL,
                compute_net=compute_net,
            )
            for condition, d in res.items():
                mean = d["mean"].reindex(index=CELL_TYPES, columns=CELL_TYPES)
                std = d["std"].reindex(index=CELL_TYPES, columns=CELL_TYPES)
                long = pd.DataFrame(
                    {"flow": mean.to_numpy().ravel(), "fov_std": std.to_numpy().ravel()}, index=idx
                ).reset_index()
                long.insert(0, "condition", condition)
                long.insert(0, "metric", metric)
                frames.append(long)
    out = pd.concat(frames, ignore_index=True)
    out.insert(0, "seed", int(seed))
    out.insert(0, "arm", ARM)
    return out


APPROACHES = {
    "std_norm": compute_hierarchical_net_flow_std_norm,
    "fov_norm": compute_hierarchical_net_flow_fov_norm,
    "condition_norm": compute_hierarchical_net_flow_condition_norm,
    "cellweighted": compute_hierarchical_net_flow_cellweighted,
}

# %% [markdown]
# ## Compute all three approaches, one seed at a time
#
# One `attn_gene_{seed}.npy` (~2.5 GB) is loaded fully into memory, used for all three
# approaches and both metrics, then dropped before the next seed -- the per-window sums are the
# expensive part only in the sense of touching the whole array; at ~3 s per approach per seed
# there is no need to keep more than one seed's attention matrix resident at a time.

# %%
CACHE = {name: RESULTS_DIR.parent / "normalization_variants" / f"flow_{name}.csv" for name in APPROACHES}
for p in CACHE.values():
    p.parent.mkdir(parents=True, exist_ok=True)

flow_by_approach = {}
for name, fn in APPROACHES.items():
    if CACHE[name].exists():
        flow_by_approach[name] = pd.read_csv(CACHE[name])
        print(f"{name}: reusing {CACHE[name]}")
        continue

    seed_frames = []
    for seed in SEEDS:
        t0 = time.time()
        attn = np.load(RESULTS_DIR / f"attn_{ARM}_{seed}.npy")
        seed_frames.append(build_flow_frame(fn, seed, obs=obs, attn=attn))
        del attn
        print(f"  {name} | seed {seed}: {time.time() - t0:.1f}s", flush=True)
    flow_by_approach[name] = pd.concat(seed_frames, ignore_index=True)
    flow_by_approach[name].to_csv(CACHE[name], index=False)
    print(f"{name}: wrote {CACHE[name]}")

# %% [markdown]
# ## The baseline: original per-window max normalization
#
# Read from the already-cached `flow_gene_{seed}.csv` files -- the output of the UNMODIFIED
# `interscale.evaluation.net_streams.compute_hierarchical_net_flow` used throughout the rest of
# this analysis. Not recomputed here.

# %%
flow_by_approach["baseline_max_norm"] = pd.concat(
    [pd.read_csv(RESULTS_DIR / f"flow_{ARM}_{seed}.csv") for seed in SEEDS], ignore_index=True
)

APPROACH_ORDER = ["baseline_max_norm", "std_norm", "fov_norm", "condition_norm", "cellweighted"]
for name in APPROACH_ORDER:
    df = flow_by_approach[name]
    print(
        f"{name:18s} {df.shape} | metrics {sorted(df['metric'].unique())} | conditions {sorted(df['condition'].unique())}"
    )

# %% [markdown]
# ## Plotting: `seed_panels`, one row per approach
#
# Adapted from `Interaction_analysis.ipynb`'s `seed_panels`: there, rows were the two training
# arms; here there is one arm (gene) and rows are instead the four normalization approaches, so
# all four are visible on one figure for a given (metric, condition) rather than four separate
# figures that would have to be flipped between.
#
# **Colour scale is shared across the 5 seeds of one row, not across rows.** The four approaches
# are not on comparable absolute scales by construction -- `baseline_max_norm` is bounded in
# [-1, 1], `std_norm` is an unbounded z-score-like quantity, and `condition_norm` pools raw
# attention across ~300 windows before normalizing, which (see the markdown after the robustness
# table) lands two orders of magnitude higher than the other three. A single colour scale across
# all four rows would make the first three rows uniformly pale and carry the whole figure's
# contrast in the fourth row alone -- true to the numbers, but it defeats the purpose of putting
# them side by side, which is to compare each approach's seed-to-seed agreement on its own terms.
# Each row's own scale (and its own max, annotated on the first panel) is reported instead.


# %%
def as_matrix(df, value="flow"):
    return df.pivot(index="sender", columns="receiver", values=value).reindex(index=CELL_TYPES, columns=CELL_TYPES)


def seed_panels(metric, condition, *, only_positive=True, save=None, source=None):
    """One row per normalization approach, one panel per seed; colour scale shared within a row."""
    source = flow_by_approach if source is None else source
    fig, axes = plt.subplots(
        len(APPROACH_ORDER), len(SEEDS), figsize=(3.6 * len(SEEDS), 3.4 * len(APPROACH_ORDER)), squeeze=False
    )

    for row, approach in enumerate(APPROACH_ORDER):
        sub = source[approach]
        sub = sub[(sub["metric"] == metric) & (sub["condition"] == condition)]
        row_vmax = float(sub["flow"].max() if only_positive else sub["flow"].abs().max())
        row_vmin = 0.0 if only_positive else -row_vmax
        vmax, vmin = row_vmax, row_vmin
        for col, seed in enumerate(SEEDS):
            ax = axes[row][col]
            one = sub[sub["seed"] == seed]
            plot_global_directionality(
                as_matrix(one, "flow"),
                as_matrix(one, "fov_std"),
                only_positive=only_positive,
                title=f"seed {seed}",
                ax=ax,
                vmin=vmin,
                vmax=vmax,
                order=CELL_TYPES,
            )
            if col < len(SEEDS) - 1 and ax.get_legend() is not None:
                ax.get_legend().remove()
            ax.set_xlabel("Receiver" if row == len(APPROACH_ORDER) - 1 else "")
            ax.set_ylabel(f"{approach}\n(row max {row_vmax:.3g})" if col == 0 else "")
            if col > 0:
                ax.set_yticklabels([])
    fig.suptitle(f"{metric.replace('_', ' ').capitalize()} -- {condition}", **st.title_kw)
    fig.tight_layout()
    if save:
        for ext in ("pdf", "png"):
            fig.savefig(FIG_DIR / f"{save}.{ext}", dpi=300, bbox_inches="tight")
    plt.show()
    return fig


# %% [markdown]
# ### Information flow

# %%
seed_panels("information_flow", "all_samples", save="information_flow_per_seed_all_samples", only_positive=False)

# %%
for condition in ("ND", "T1D"):
    seed_panels("information_flow", condition, save=f"information_flow_per_seed_{condition}")

# %% [markdown]
# ### Net flow

# %%
seed_panels("net_flow", "all_samples", save="net_flow_per_seed_all_samples", only_positive=False)

# %%
for condition in ("ND", "T1D"):
    seed_panels("net_flow", condition, save=f"net_flow_per_seed_{condition}", only_positive=True)

# %% [markdown]
# ## Consistency / robustness across seeds, by approach and condition
#
# Two numbers per (approach, metric, condition), matching the reproducibility table used
# throughout this analysis:
#
# - **seed-r**: mean Pearson correlation between every pair of the 5 seeds' flattened
#   off-diagonal flow vectors (10 pairs) -- how much one trained model's read-out predicts
#   another's.
# - **CV**: mean, over the 72 off-diagonal pairs, of (across-seed std) / (across-seed mean
#   absolute value) -- how noisy one pair's estimate is relative to its own size.
#
# A normalization that fixes a real problem should raise seed-r and lower CV relative to the
# baseline; a normalization that is doing nothing for reproducibility, or hurting it, will not.


# %%
def seed_reproducibility(flow_df, metric, condition):
    sub = flow_df[(flow_df["metric"] == metric) & (flow_df["condition"] == condition)]
    off = sub[sub["sender"] != sub["receiver"]]
    mats = {s: off[off["seed"] == s].set_index(["sender", "receiver"])["flow"] for s in SEEDS}
    common_idx = mats[SEEDS[0]].index
    vectors = {s: mats[s].reindex(common_idx).to_numpy() for s in SEEDS}

    rs = [pearsonr(vectors[a], vectors[b])[0] for a, b in combinations(SEEDS, 2)]
    stacked = np.stack([vectors[s] for s in SEEDS])
    mean = stacked.mean(axis=0)
    std = stacked.std(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        cv_per_pair = np.where(np.abs(mean) > 1e-12, std / np.abs(mean), np.nan)
    return {"seed_r": np.mean(rs), "cv": np.nanmean(cv_per_pair)}


rows = []
for approach in APPROACH_ORDER:
    for metric in METRICS:
        for condition in ("all_samples", "ND", "T1D"):
            r = seed_reproducibility(flow_by_approach[approach], metric, condition)
            rows.append(dict(approach=approach, metric=metric, condition=condition, **r))

robustness = pd.DataFrame(rows)
robustness["seed_r"] = robustness["seed_r"].round(3)
robustness["cv"] = robustness["cv"].round(3)
robustness_wide = robustness.pivot(index=["metric", "condition"], columns="approach", values=["seed_r", "cv"])
robustness_wide = robustness_wide.reindex(columns=APPROACH_ORDER, level=1)
robustness.to_csv(FIG_DIR / "normalization_variants_robustness.csv", index=False)
robustness_wide

# %% [markdown]
# ## Reading the table
#
# Fill in after running: which approach(es), if any, raise seed-r and lower CV relative to
# `baseline_max_norm`, for information flow and for net flow, and whether that holds in both
# conditions or only pooled. `condition_norm` pools raw (pre-normalization) attention sums across
# ~300 windows per condition before deriving one denominator -- if its magnitudes in the panels
# above are far outside the other three approaches' range, that is itself a finding: it means raw
# per-window attention is not on a comparable enough scale to pool directly across that many
# windows without first putting each window on its own footing, which is the condition the other
# three approaches avoid by normalizing no later than the FOV level.

# %% [markdown]
# ## S vs K: the symmetric and antisymmetric components, separately
#
# Information flow is `F = S + K` with `S = (F + F^T)/2` (symmetric: how much two types
# exchange, in either direction) and `K = (F - F^T)/2` (antisymmetric: which one leads). `S` is
# ~85-97% of `F`'s magnitude in this dataset, so a plot of `F` is read mostly as `S` whether or
# not the text is making a directional claim -- the reason to split them is that only `K` can
# ever carry directional information at all (`S` is symmetric by construction) and only `K`'s
# reproducibility actually distinguishes the gene arm from the broken cell-masking negative
# control (`K` seed-r +0.64 vs -0.19; `S` seed-r 0.82 vs 0.80, indistinguishable -- see the
# session's main analysis).
#
# **Per-FOV decomposition, not per-condition.** `S` and `K` are linear in `F`, so the
# *condition-level mean* of `S` equals `S` of the condition-level mean of `F` either way -- but
# their *std across FOVs* does not commute with the decomposition, so getting it right requires
# `S_fov`/`K_fov` computed separately for each FOV and then averaged, which needs the per-FOV
# matrices the approach functions normally discard. `return_samples=True` exposes them (see
# `src/flow_normalization_variants.py`); `compute_hierarchical_net_flow_max_norm` is a verified
# copy of the unmodified original scheme, added only so the baseline can be decomposed the same
# way as the three variants (checked against the cached `flow_gene_42.csv` before use: 0.0 max
# absolute difference).
#
# Only `information_flow` (`compute_net=False`) is decomposed -- `net_flow` is already (close to)
# `2K` by construction, computed through its own, separately normalized pipeline, so decomposing
# it again would mix two different normalizations rather than isolate S and K from one.

# %%
SK_APPROACH_FNS = {
    "baseline_max_norm": compute_hierarchical_net_flow_max_norm,
    "std_norm": compute_hierarchical_net_flow_std_norm,
    "fov_norm": compute_hierarchical_net_flow_fov_norm,
    "condition_norm": compute_hierarchical_net_flow_condition_norm,
    "cellweighted": compute_hierarchical_net_flow_cellweighted,
}


def build_sk_frame(approach_fn, seed, *, obs, attn):
    """One seed's S and K, from information_flow, every condition grouping, for one approach."""
    idx = pd.MultiIndex.from_product([CELL_TYPES, CELL_TYPES], names=["sender", "receiver"])
    frames = []
    for condition_key in (CONDITION_KEY, None):
        res = approach_fn(
            obs,
            attn,
            window_key=WINDOW_KEY,
            sample_key=SAMPLE_KEY,
            condition_key=condition_key,
            cell_type_col=CELL_TYPE_COL,
            compute_net=False,
            return_samples=True,
        )
        for condition, d in res.items():
            samples = d["samples"]
            S_fovs, K_fovs = [], []
            for fov_df in samples.values():
                F = fov_df.reindex(index=CELL_TYPES, columns=CELL_TYPES).to_numpy()
                S_fovs.append((F + F.T) / 2)
                K_fovs.append((F - F.T) / 2)
            S_stack, K_stack = np.stack(S_fovs), np.stack(K_fovs)
            for name, stack in (("S", S_stack), ("K", K_stack)):
                mean = pd.DataFrame(np.nanmean(stack, axis=0), index=CELL_TYPES, columns=CELL_TYPES)
                std = pd.DataFrame(np.nanstd(stack, axis=0), index=CELL_TYPES, columns=CELL_TYPES)
                long = pd.DataFrame(
                    {"flow": mean.to_numpy().ravel(), "fov_std": std.to_numpy().ravel()}, index=idx
                ).reset_index()
                long.insert(0, "condition", condition)
                long.insert(0, "metric", name)
                frames.append(long)
    out = pd.concat(frames, ignore_index=True)
    out.insert(0, "seed", int(seed))
    out.insert(0, "arm", ARM)
    return out


SK_CACHE = {name: RESULTS_DIR.parent / "normalization_variants" / f"sk_{name}.csv" for name in SK_APPROACH_FNS}

sk_by_approach = {}
for name, fn in SK_APPROACH_FNS.items():
    if SK_CACHE[name].exists():
        sk_by_approach[name] = pd.read_csv(SK_CACHE[name])
        print(f"{name}: reusing {SK_CACHE[name]}")
        continue

    seed_frames = []
    for seed in SEEDS:
        t0 = time.time()
        attn = np.load(RESULTS_DIR / f"attn_{ARM}_{seed}.npy")
        seed_frames.append(build_sk_frame(fn, seed, obs=obs, attn=attn))
        del attn
        print(f"  S/K | {name} | seed {seed}: {time.time() - t0:.1f}s", flush=True)
    sk_by_approach[name] = pd.concat(seed_frames, ignore_index=True)
    sk_by_approach[name].to_csv(SK_CACHE[name], index=False)
    print(f"{name}: wrote {SK_CACHE[name]}")

for name in APPROACH_ORDER:
    df = sk_by_approach[name]
    print(
        f"{name:18s} {df.shape} | metrics {sorted(df['metric'].unique())} | conditions {sorted(df['condition'].unique())}"
    )

# %% [markdown]
# ### S (symmetric: total exchange)

# %%
seed_panels("S", "all_samples", save="S_per_seed_all_samples", only_positive=True, source=sk_by_approach)

# %%
for condition in ("ND", "T1D"):
    seed_panels("S", condition, save=f"S_per_seed_{condition}", only_positive=True, source=sk_by_approach)

# %% [markdown]
# ### K (antisymmetric: direction)

# %%
seed_panels("K", "all_samples", save="K_per_seed_all_samples", only_positive=False, source=sk_by_approach)

# %%
for condition in ("ND", "T1D"):
    seed_panels("K", condition, save=f"K_per_seed_{condition}", only_positive=False, source=sk_by_approach)

# %% [markdown]
# ### S and K reproducibility across seeds, by approach and condition
#
# Same two numbers as the `information_flow`/`net_flow` table above, now computed on the
# properly per-FOV-decomposed `S` and `K` rather than on `F`.

# %%
rows = []
for approach in APPROACH_ORDER:
    for metric in ("S", "K"):
        for condition in ("all_samples", "ND", "T1D"):
            r = seed_reproducibility(sk_by_approach[approach], metric, condition)
            rows.append(dict(approach=approach, metric=metric, condition=condition, **r))

sk_robustness = pd.DataFrame(rows)
sk_robustness["seed_r"] = sk_robustness["seed_r"].round(3)
sk_robustness["cv"] = sk_robustness["cv"].round(3)
sk_robustness_wide = sk_robustness.pivot(index=["metric", "condition"], columns="approach", values=["seed_r", "cv"])
sk_robustness_wide = sk_robustness_wide.reindex(columns=APPROACH_ORDER, level=1)
sk_robustness.to_csv(FIG_DIR / "sk_robustness.csv", index=False)
sk_robustness_wide

# %% [markdown]
# ## Direction is invariant to the aggregation choice, magnitude is not
#
# The five variants make different, equally defensible processing choices (what divides a
# window, how much data the divisor is pooled from, whether windows are weighted by their cell
# pairs). If a read-out describes the tissue rather than the processing, it should not depend on
# which of them was used. For every seed and condition, and every pair of variants, over the 36
# upper-triangle net flow pairs:
#
# - **sign agreement**: fraction of pairs whose net flow has the same sign under both variants;
# - **magnitude agreement**: Spearman of |net flow| between the two variants.
#
# Averaged over the five seeds. The across-SEED values from `direction_vs_magnitude.py` (sign
# agreement 0.74, magnitude Spearman 0.18, gene arm, all samples) are the reference: a variant
# changing the result more than retraining does is the stronger effect.

# %%
iu = np.triu_indices(len(CELL_TYPES), k=1)


def net_upper(approach, seed, condition):
    sub = flow_by_approach[approach]
    sub = sub[(sub["metric"] == "net_flow") & (sub["seed"] == seed) & (sub["condition"] == condition)]
    return as_matrix(sub).to_numpy()[iu]


invariance_rows = []
for condition in ("all_samples", "ND", "T1D"):
    for a, b in combinations(APPROACH_ORDER, 2):
        sign, mag = [], []
        for seed in SEEDS:
            x, y = net_upper(a, seed, condition), net_upper(b, seed, condition)
            sign.append(np.mean(np.sign(x) == np.sign(y)))
            mag.append(spearmanr(np.abs(x), np.abs(y))[0])
        invariance_rows.append(
            {
                "condition": condition,
                "variant_a": a,
                "variant_b": b,
                "sign_agreement": np.mean(sign),
                "magnitude_rank_r": np.mean(mag),
            }
        )
invariance = pd.DataFrame(invariance_rows)
invariance.round(3).to_csv(FIG_DIR / "variant_invariance.csv", index=False)
print(invariance.groupby("condition")[["sign_agreement", "magnitude_rank_r"]].agg(["mean", "min"]).round(3))
invariance[invariance["condition"] == "all_samples"].round(3)

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
for ax, col, title, vmin in (
    (axes[0], "sign_agreement", "Sign agreement of net flow", 0.5),
    (axes[1], "magnitude_rank_r", "Spearman of |net flow|", -1.0),
):
    sub = invariance[invariance["condition"] == "all_samples"]
    mat = pd.DataFrame(np.eye(len(APPROACH_ORDER)), index=APPROACH_ORDER, columns=APPROACH_ORDER)
    for _, r in sub.iterrows():
        mat.loc[r["variant_a"], r["variant_b"]] = mat.loc[r["variant_b"], r["variant_a"]] = r[col]
    im = ax.imshow(mat.to_numpy(), vmin=vmin, vmax=1, cmap="viridis")
    for i in range(len(APPROACH_ORDER)):
        for j in range(len(APPROACH_ORDER)):
            ax.text(j, i, f"{mat.iat[i, j]:.2f}", ha="center", va="center", color="w", fontsize=8)
    ax.set_xticks(range(len(APPROACH_ORDER)), APPROACH_ORDER, rotation=45, ha="right")
    ax.set_yticks(range(len(APPROACH_ORDER)), APPROACH_ORDER)
    ax.set_title(f"{title}\nbetween variants (mean of 5 seeds, all samples)")
    fig.colorbar(im, ax=ax, shrink=0.8)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(FIG_DIR / f"variant_invariance.{ext}", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Does net flow magnitude depend on window size?
#
# Per FOV, the mean number of cells per window, against that FOV's |net flow| for each pair --
# Spearman across the 71 FOVs, then the median over the 36 pairs. Computed for the original
# (every window weighted equally) and the cell-weighted variant. A positive value means larger
# windows give larger magnitudes, i.e. part of the FOV-to-FOV spread -- what the dot size shows as
# consistency -- is window size rather than tissue.

# %%
window_sizes = obs.groupby(WINDOW_KEY, observed=True).size()
window_to_fov = obs.groupby(WINDOW_KEY, observed=True)[SAMPLE_KEY].first()
fov_mean_window = window_sizes.groupby(window_to_fov.reindex(window_sizes.index)).mean()

size_rows = []
for seed in SEEDS:
    attn = np.load(RESULTS_DIR / f"attn_{ARM}_{seed}.npy")
    for name, fn in (
        ("baseline_max_norm", compute_hierarchical_net_flow_max_norm),
        ("cellweighted", compute_hierarchical_net_flow_cellweighted),
    ):
        res = fn(
            obs,
            attn,
            window_key=WINDOW_KEY,
            sample_key=SAMPLE_KEY,
            condition_key=None,
            cell_type_col=CELL_TYPE_COL,
            compute_net=True,
            return_samples=True,
        )
        samples = res["all_samples"]["samples"]
        fovs = list(samples)
        stack = np.stack([samples[f].reindex(index=CELL_TYPES, columns=CELL_TYPES).to_numpy()[iu] for f in fovs])
        size = fov_mean_window.reindex(fovs).to_numpy()
        # The weighted variant leaves a pair NaN in a FOV that never holds both types; the
        # original writes 0 there. Each pair is correlated over the FOVs where it is defined.
        rs = []
        for k in range(stack.shape[1]):
            ok = np.isfinite(stack[:, k])
            if ok.sum() >= 10:
                rs.append(spearmanr(size[ok], np.abs(stack[ok, k]))[0])
        rs = np.array(rs)
        size_rows.append(
            {
                "variant": name,
                "seed": seed,
                "n_pairs": len(rs),
                "median_r": np.nanmedian(rs),
                "frac_pairs_r_pos": np.mean(rs[np.isfinite(rs)] > 0),
            }
        )
    del attn
size_dependence = pd.DataFrame(size_rows)
size_dependence.round(3).to_csv(FIG_DIR / "window_size_dependence.csv", index=False)
size_dependence.groupby("variant")[["median_r", "frac_pairs_r_pos"]].agg(["mean", "min", "max"]).round(3)
