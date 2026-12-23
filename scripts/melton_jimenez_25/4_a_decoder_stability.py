# %% [markdown]
# # Decoder loading stability across seeds — CosMx pancreas (Melton/Jimenez 2025)
#
# The counterpart of `notebooks/legnini_23/4_a_decoder_stability.ipynb`, run on the melton25
# gene-masking seed sweep **k0y6dgk6**. The selection code is the same module
# (`src/decoder_stability.py`), deliberately: the two datasets are only comparable if the gene
# selection is literally shared rather than reimplemented here.
#
# ---
#
# ## ⚠️ Read the sweep health check (first code section) before anything else
#
# `k0y6dgk6` (2026-10-31) retrains the earlier seed sweep `4ztsppu8` on the current data. The old
# checkpoints were trained on the 979-gene `melton25.h5ad` and cannot be loaded against
# `melton25_pp.h5ad` (678 genes). The retrain also switched the mask rate to 0.5, selects
# checkpoints on `val_r2`, and allows 200 epochs; the architecture is unchanged. Provenance:
# `interscale/records/melton25/node_genemask/RECORD.md`, Stage 2a.
#
# All five seeds finished, early-stopping at epochs 41–77, and none of them learned to
# reconstruct:
#
# | seed | val_r2 | val cosine | val mse | stop epoch |
# |---|---|---|---|---|
# | 40 | -0.0074 | 0.611 | 0.0291 | 41 |
# | 41 | -0.0056 | 0.613 | 0.0289 | 53 |
# | 42 | -0.0045 | 0.613 | 0.0290 | 60 |
# | 43 | -0.0037 | 0.614 | 0.0289 | 77 |
# | 44 | -0.0056 | 0.613 | 0.0290 | 52 |
# | **mean ± sd** | **-0.0054 ± 0.0014** | 0.613 | 0.0290 | |
#
# Against the bars measured on the same split and layer (RECORD.md):
#
# | predictor | val_r2 | cosine | mse |
# |---|---|---|---|
# | constant per-gene train mean | -0.0007 | 0.615 | 0.0288 |
# | per-cell-type mean | +0.0193 | 0.642 | 0.0273 |
# | within-cell conditional Gaussian (gene masking's proper bar) | +0.0285 | | |
#
# **Every seed is slightly *below* the constant per-gene mean.** The models converged onto the
# mean predictor, consistently across seeds. Everything below still runs and the numbers are
# real numbers about these checkpoints, but they are not a measurement of InterScale's loading
# stability: a decoder with no signal has arbitrary loadings, so near-chance cross-seed overlap
# is the *expected* result, and any dimension that looks structured is more likely reading
# tissue geometry or composition than a learned gene programme. `collect_gene_sets` is called
# with `allow_empty=True` for exactly this case.

# %%
import os
import sys
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import yaml
from scipy.sparse import issparse

import interscale

import warnings
warnings.filterwarnings("ignore")

# %%
# LRZ home
if os.path.exists("/dss/dsshome1/05/di93tig"):
    print("LRZ cluster")
    CLUSTER = "LRZ"
    BASE_DIR_REPO = "/dss/dsshome1/05/di93tig/1_projects"
    BASE_DIR_PROJECT = "/dss/dssfs03/tumdss/pn36po/pn36po-dss-0002/di93tig/Projects/A3_InterScale"
elif os.path.exists("/home/icb/francesca.drummer/"):
    print("HPC cluster")
    CLUSTER = "HPC"
    BASE_DIR_REPO = "/home/icb/francesca.drummer/1-Projects/A3_InterScale/InterScale_reproducibility/"
    BASE_DIR_PROJECT = "/lustre/groups/ml01/projects/2024_spatial_long_range_GT_francesca.drummer/"
else:
    print("unknown")
    CLUSTER = "unknown"
DATA = "melton25"

# %%
with open(os.path.join(BASE_DIR_REPO, "figures/config.yml"), "r") as f:
    config = yaml.safe_load(f)

PALETTE = config["palettes"]["continuous"]

# config.yml keys these by the condition NAME the paper uses; the obs column spells them
# "ND" and "T1D". 1_12 is the ND fov, 1_10 the T1D one.
slides = config["slide_examples"]["Melton_Jimenez"]
EXAMPLE_FOVS = [slides["Ctrl"], slides["T1D"]]
print("example fovs:", EXAMPLE_FOVS)

# %% [markdown]
# ## Load data

# %%
MELTON25 = f"{BASE_DIR_PROJECT}/data/{DATA}_pp.h5ad"
adata = sc.read_h5ad(MELTON25)
adata

# %%
# The keys this notebook leans on, named once so a change in the file shows up here and not
# twenty cells down.
SAMPLE_KEY = "slide_fov"            # the tissue section: 71 of them, the unit anchors live in
CONDITION_KEY = "condition"         # ND / T1D
LAYER_KEY = "log1p_norm"            # what node_reg trains against (see registry.yaml)

print(adata.obs[CONDITION_KEY].value_counts().to_string())
print(f"\n{adata.obs[SAMPLE_KEY].nunique()} {SAMPLE_KEY} sections, "
      f"median {int(adata.obs[SAMPLE_KEY].value_counts().median())} cells")
print("layers:", list(adata.layers))
print("zero-count cells:", int((adata.layers['counts'].sum(1) == 0).sum()))

# %% [markdown]
# ## Sweep and arm
#
# Only the **gene-masking** arm exists for melton25 so far (sweep `k0y6dgk6`, which supersedes
# `4ztsppu8`). The cell-masking
# entry is left in place but empty: fill in its sweep id and flip `MASKING` to run the same
# comparison legnini23 makes between the two arms.

# %%
project_root = Path(BASE_DIR_REPO)
sys.path.insert(0, str(project_root))

# interscale is a SIBLING of InterScale_reproducibility, not a subdirectory.
INTERSCALE_REPO = project_root.parent / "interscale"
REGISTRY = INTERSCALE_REPO / "config_files" / "registry.yaml"

DATASET = "melton25"

MASKING = "gene"   # "gene" | "cell"

ARMS = {
    "gene": {
        "task": "node_reg_genemask",
        # k0y6dgk6 retrains 4ztsppu8 on melton25_pp (678 genes); 4ztsppu8 was trained on the
        # 979-gene melton25.h5ad and cannot be loaded against it. The sweep pins
        # mask_percentage 0.5 itself, so SWEEP_OVERRIDES reapplies it -- no arm override.
        # See interscale/records/melton25/node_genemask/RECORD.md, Stage 2a.
        "sweep_id": "k0y6dgk6",
        "overrides": {},
    },
    "cell": {
        "task": "node_reg",
        "sweep_id": None,   # <- no cell-masking seed sweep for melton25 yet
        "overrides": {},
    },
}
ARM = ARMS[MASKING]
TASK, SWEEP_ID = ARM["task"], ARM["sweep_id"]
assert SWEEP_ID, (
    f"no sweep id recorded for the {MASKING!r} arm of melton25. Train one, or set "
    f"MASKING = 'gene' (sweep k0y6dgk6)."
)

ARTIFACT_DIR = Path(BASE_DIR_PROJECT) / "wandb_artifacts"
RESULTS_DIR = Path(BASE_DIR_PROJECT) / "results" / DATA / f"rec_seed_stablity_{MASKING}"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print(f"masking     {MASKING} (task {TASK}, sweep {SWEEP_ID})")
print(f"registry    {REGISTRY}\nartifacts   {ARTIFACT_DIR}\nresults     {RESULTS_DIR}")

# %%
import wandb

from src.wandb import Wandb_evaluation, sweep_checkpoint_loader

from src.decoder_stability import (
    build_cfg as _build_cfg,
    collect_gene_sets,
    dim_embedding_adata,
    dim_names,
    expected_intersection,
    local_global_split,
    overlap_matrix,
    plot_dim_gene_spatial,
    plot_intersection_by_k,
    plot_tail_prob_by_k,
    run_seed_inference,
    top_genes_per_dim,
)

wandb.login()

# %% [markdown]
# ### What the sweep pinned
#
# **This sweep is not a seeds-only sweep.** Unlike the legnini23 ones, `k0y6dgk6` pins a whole
# architecture that differs from the melton25 registry defaults — `model.n_embed` 128 against
# the registry's 16, `model.local_component.parameters.num_layers` 1 against 2, plus the loss,
# lr, widths, mask rate, monitor and arm name (`dataset.name: melton25_genemask_r5em1`).
# Rebuilding the config from the registry alone would produce a model of the
# wrong shape, and `sweep_checkpoint_loader(verify=True)` would refuse to load the weights
# into it.
#
# So the overrides are read from the sweep itself rather than copied by hand: every parameter
# the sweep fixed to a single value is reapplied, and only `optim.seed` (set per trial by
# `build_cfg`) and `model.save` (a training path; the checkpoints come from artifacts) are
# dropped. A future retrain with different hyperparameters needs no edit here.

# %%
_api = wandb.Api(timeout=60)
_sweep = _api.sweep(f"francesca-drummer/InterScale_hyperparameter_sweep/{SWEEP_ID}")

SKIP = {"optim.seed", "model.save"}
SWEEP_OVERRIDES, SWEPT = {}, {}
for _k, _spec in _sweep.config.get("parameters", {}).items():
    _vals = _spec.get("values", [_spec["value"]] if "value" in _spec else [])
    if _k in SKIP:
        SWEPT[_k] = _vals
        continue
    if len(_vals) == 1:
        SWEEP_OVERRIDES[_k] = _vals[0]
    else:
        SWEPT[_k] = _vals

print(f"{len(SWEEP_OVERRIDES)} parameters pinned by the sweep, reapplied to every config:")
for _k, _v in sorted(SWEEP_OVERRIDES.items()):
    print(f"  {_k:52s} {_v}")
if SWEPT:
    print("\nvaried across trials (or handled elsewhere):")
    for _k, _v in sorted(SWEPT.items()):
        print(f"  {_k:52s} {_v}")

# %% [markdown]
# ### Sweep health check
#
# <mark>This is the gate. Everything below is conditional on it.</mark>
#
# `val_r2` is what `k0y6dgk6` optimised and selected checkpoints on. Its zero is the constant
# per-gene mean, so a model has to clear that before its decoder carries anything; the
# cell-type and within-cell bars (RECORD.md) are what it would have to clear before a loading
# could be read as *spatial*. The loadings of a decoder that cannot reconstruct are arbitrary,
# and their cross-seed overlap measures nothing about the method.

# %%
sweep_eval = Wandb_evaluation(
    "InterScale",
    SWEEP_ID,
    local_component=True,
    global_component=True,
    sweep_goal="robustness",
    classes=[None],
)
sweep_df = sweep_eval.get_dataframe()
sweep_df.head()

# %%
# Read off the run summaries: Wandb_evaluation's dataframe does not carry the val_ metrics.
# Bars measured on split_fov / val / log1p_norm (interscale/records/melton25/node_genemask/RECORD.md).
R2_BARS = {
    "constant per-gene mean": -0.0007,
    "per-cell-type mean": 0.0193,
    "within-cell conditional Gaussian": 0.0285,   # gene masking's proper, non-spatial bar
}
MIN_VAL_R2 = R2_BARS["constant per-gene mean"]   # at or below this the decoder carries nothing

health = []
for _r in _sweep.runs:
    _s = _r.summary
    health.append({
        "seed": _r.config.get("optim.seed"),
        "state": _r.state,
        "epochs": _s.get("epoch"),
        "val_r2": _s.get("val_r2"),
        "val_cosine": _s.get("val_cosine_similarity"),
        "val_mse": _s.get("val_mse"),
        "val_concordance_corr": _s.get("val_concordance_corr"),
        "test_r2": _s.get("test_r2"),
    })
health = pd.DataFrame(health).sort_values("seed").reset_index(drop=True)
print(health.round(4).to_string(index=False))

vals = pd.to_numeric(health["val_r2"], errors="coerce")
med = float(vals.median())
print(f"\nval_r2 {vals.mean():+.4f} +/- {vals.std():.4f} (median {med:+.4f})")
for _name, _bar in R2_BARS.items():
    print(f"  dR2 vs {_name:34s} ({_bar:+.4f}): {med - _bar:+.4f}")

HEALTHY = med > MIN_VAL_R2
if not HEALTHY:
    print(
        "\n" + "=" * 88
        + "\n!! THE MODELS IN THIS SWEEP DID NOT LEARN TO RECONSTRUCT."
        + f"\n!! median val_r2 = {med:+.4f}, at or below the constant per-gene mean ({MIN_VAL_R2:+.4f})."
        + "\n!!"
        "\n!! Everything below still runs and the numbers are real, but they describe THESE"
        "\n!! CHECKPOINTS, not InterScale's loading stability. Near-chance cross-seed overlap"
        "\n!! is the expected outcome of arbitrary loadings and is not evidence about the"
        "\n!! method.\n"
        + "=" * 88
    )
elif med <= R2_BARS["within-cell conditional Gaussian"]:
    print("\nabove the constant mean but below the within-cell bar: the decoders carry signal,"
          "\nbut not demonstrably spatial signal -- read the loadings as co-expression.")
else:
    print("\nsweep clears the within-cell bar -- the analysis below is interpretable.")


# %% [markdown]
# ## Model inference
#
# Loads each seed's checkpoint from its wandb artifact and writes
# `obsm[f"{seed}_{{local,global}}_emb"]` plus `layers[f"{seed}_y_pred_*"]` into `adata`.
#
# **This is the expensive cell**: 386k cells against five models. Run it on a compute node.

# %%
# `optim.n_epochs` is 100 in the melton25 configs; every run early-stopped at epoch 40.
# Reapplying 100 reproduces the config each trial was launched with, which is what
# get_model_filename_prefix is checked against before the weights are touched.
# SWEEP_OVERRIDES carries everything the sweep pinned (n_embed 128, local num_layers 1, the
# loss, the widths); ARM["overrides"] is applied last so an arm-specific value wins.
build_cfg = partial(
    _build_cfg,
    DATASET,
    TASK,
    REGISTRY,
    models_dir=ARTIFACT_DIR,
    overrides={"optim.n_epochs": 100, **SWEEP_OVERRIDES, **ARM["overrides"]},
)

# %%
from interscale.tl import remove_zero_expression_cells

# Training filtered zero-expression cells, so inference has to filter identically or the
# per-window graphs handed to the model are not the graphs it was trained on.
#
# melton25_pp.h5ad keeps raw counts in `counts` (legnini23 calls the same layer `raw`), and
# .X is NOT log1p_norm here -- the registry comment records .X running to 4.39 against
# log1p_norm's 2.55. Restoring counts first makes this cell order-independent.
adata.X = adata.layers["counts"]
adata = remove_zero_expression_cells(adata)

SEEDS = sorted(sweep_df["seed"].astype(int))
print("seeds:", SEEDS)

cfg0 = build_cfg(SEEDS[0])
window_key = cfg0.dataset.sample_key[0]     # sliding_window_square
assert cfg0.model.decoder.dual_decoder, (
    "cfg has no local decoder, so there is nothing to compare against the global one"
)

sizes = adata.obs[window_key].value_counts()
sizes = sizes[sizes > 0]
assert sizes.max() <= cfg0.model.global_component.parameters.max_seq_len, (
    f"largest {window_key} graph is {sizes.max()} cells but max_seq_len is "
    f"{cfg0.model.global_component.parameters.max_seq_len}"
)
print(f"{len(sizes)} graphs over '{window_key}', largest {sizes.max()} cells "
      f"(max_seq_len {cfg0.model.global_component.parameters.max_seq_len})")
print(f"layer_key {cfg0.dataset.layer_key} | n_embed {cfg0.model.n_embed} | "
      f"radius {cfg0.dataset.spatial_neigbors_kwargs.radius}")

_y_true = adata.layers[cfg0.dataset.layer_key]
y_true = np.asarray(_y_true.todense() if issparse(_y_true) else _y_true, dtype=np.float64)

# %%
load_from_sweep = sweep_checkpoint_loader(
    SWEEP_ID,
    ARTIFACT_DIR,
    run_ids=dict(zip(sweep_df["seed"].astype(int), sweep_df["id"])),
)

# %%
adata, models, local_emb, global_emb, performance = run_seed_inference(
    adata,
    SEEDS,
    build_cfg,
    None,            # checkpoints come from wandb, not a local directory
    RESULTS_DIR,
    load_model=load_from_sweep,
    y_true=y_true,
    repro_seed=40,
)

# %% [markdown]
# ## Gene loadings
#
# **`dims="all"` is wrong for this dataset.** melton25 trains `n_embed = 128` against a
# 678-gene panel, so scoring every dimension at `n_top=3` can select up to 384 genes — 57% of
# the panel — and seeds would then agree largely because each set is half the panel. This is
# the exact case `collect_gene_sets`' `dims` docstring warns about, and the published CosMx
# figure reads its loadings off a handful of dimensions instead. So: `dims=None` with a
# cumulative importance cutoff.

# %%
from interscale.evaluation import calculate_dim_importance, gene_loadings, get_genes_dim

SEED = SEEDS[-2]
CUMULATIVE_CUTOFF = 0.6
print(f"seed {SEED} | panel {adata.n_vars} genes | n_embed {cfg0.model.n_embed}")

# %%
df_local_list, df_global_list, dims_used = collect_gene_sets(
    adata,
    models,
    SEEDS,
    layer_key=LAYER_KEY,
    n_embed=cfg0.model.n_embed,
    dims=None,                 # read the stored selection, NOT every dimension
    n_top=3,
    rank_by="loading_x_sd",
    min_frac=0.2,
    enforce_specificity=True,
    specificity_min=1.5,
    cumulative_cutoff=CUMULATIVE_CUTOFF,
    spacing=2,
    # A decoder with no signal has no dimension-specific programme, and get_genes_dim raises
    # "No genes passed specificity filter" when none exists. On this sweep that is the
    # EXPECTED outcome, not a crash to work around: allow_empty turns it into an empty set
    # per (seed, component) with a named warning, so one failure does not discard the others.
    allow_empty=True,
    plot=True,
)

# %%
sizes = pd.DataFrame({
    "seed": SEEDS,
    "n_local": [len(d) for d in df_local_list],
    "n_global": [len(d) for d in df_global_list],
    "dims_local": [len(dims_used["local"][s]) for s in SEEDS],
    "dims_global": [len(dims_used["global"][s]) for s in SEEDS],
})
print(sizes.to_string(index=False))
if sizes[["n_local", "n_global"]].to_numpy().sum() == 0:
    print("\n!! every (seed, component) selection came back EMPTY -- no dimension carries a\n"
          "!! gene programme in these checkpoints. That is the health check's prediction, and\n"
          "!! nothing below this point has anything to measure.")

# %% [markdown]
# ## Cross-seed stability
#
# No published melton25 gene list exists to score recall against — legnini23's
# `plot_membership` panels have no counterpart here — so the read-out is cross-seed agreement
# alone, against the overlap a random selection of the same set sizes would already produce.

# %%
exp_intersection = {}
for df_list, component in [(df_local_list, "local"), (df_global_list, "global")]:
    exp_intersection[component] = expected_intersection(
        [len(df.index) for df in df_list], pool=adata.n_vars
    )
exp_intersection

# %%
POOL = adata.n_vars   # 678; min_frac=0.2 filters this down, so this is the permissive bound
plot_intersection_by_k({"local": df_local_list, "global": df_global_list}, pool=POOL, log=True)

# %%
plot_tail_prob_by_k({"local": df_local_list, "global": df_global_list}, pool=POOL)

# %%
for name, df_list in [("local", df_local_list), ("global", df_global_list)]:
    overlap, common = overlap_matrix(df_list, labels=SEEDS)
    print(f"--- {name} ---")
    print(overlap)
    print(f"{len(common)} genes in all {len(df_list)} seeds:", sorted(common)[:10], "\n")

# %%
# Which genes both decoders pick up, for one seed. The local/global split is only
# interpretable per model, never pooled over seeds.
i_seed = SEEDS.index(SEED)
for k, v in local_global_split(df_local_list[i_seed], df_global_list[i_seed]).items():
    print(f"  {k:14s} ({len(v):3d}): {v[:12]}")

# %% [markdown]
# ## Multi-scale Moran's I: which dimensions are local, which are global
#
# The embedding dimensions are handed to `interscale.tl.moran_scale` as features, so they are
# ranked on the same footing as genes. `local_index = slope_local - slope_global` is positive
# for a dimension that loses its autocorrelation inside small neighbourhoods and negative for
# one that holds it to tissue scale.

# %%
import interscale as isc

CONDITION = "T1D"
N_TOP = 5

# Subset FIRST, then build the embedding object: dim_embedding_adata materialises
# n_cells x 2*n_embed float64, which over all 386k cells and n_embed 128 is ~790 MB.
adata_cond = adata[adata.obs[CONDITION_KEY] == CONDITION].copy()
adata_emb = dim_embedding_adata(adata_cond, SEED, spatial_key="spatial")
print(adata_emb.shape, "| dims:", adata_emb.var["emb_type"].value_counts().to_dict())

local_dims = dim_names("local", dims_used["local"][SEED])
global_dims = dim_names("global", dims_used["global"][SEED])
print("local ", local_dims)
print("global", global_dims)

# %%
# `genes=` restricts the Moran computation to the kept dimensions. Without it this is 256
# features over ~190k cells at five neighbourhood sizes, which is not worth the wall clock.
isc.tl.moran_scale(
    adata_emb,
    library_key=SAMPLE_KEY,
    genes=local_dims + global_dims,
)
isc.pl.moran_auc(adata_emb, n_top=N_TOP)

# %%
isc.pl.moran_curves(adata_emb, genes=local_dims + global_dims, n_top=N_TOP)

# %% [markdown]
# ## Does a dimension look like the genes it loads on?
#
# One row per dimension the local index calls most local or most global: the dimension itself
# on the left, the three genes at the top of its loadings to the right, same cells. Each gene
# panel carries the Pearson r between that gene and the dimension over the cells drawn, which
# is the unsmoothed number behind the visual impression.

# %%
top_local, top_global = isc.pl.top_local_global(
    adata_emb, n_top=N_TOP, features=local_dims + global_dims
)
print("most local :", top_local)
print("most global:", top_global)

# %%
N_PANEL = 3
dfs_seed = {"local": df_local_list[i_seed], "global": df_global_list[i_seed]}
panels = top_local[:N_PANEL] + top_global[:N_PANEL]

T1D_FOV = slides["T1D"]
fig, dim_gene_table = plot_dim_gene_spatial(
    adata,
    panels,
    dfs_seed,
    SEED,
    n_genes=3,
    layer_key=LAYER_KEY,
    sample=T1D_FOV,
    sample_key=SAMPLE_KEY,
    stats=adata_emb.uns["moran_scale"]["stats"],
    size=4,
    save=RESULTS_DIR / f"dim_vs_top_genes_seed{SEED}_{T1D_FOV}.pdf",
)
plt.show()

# %%
dim_gene_table.sort_values(["which", "dim", "rank"]).round(3)

# %%
# The same dimensions on the ND fov. These were ranked on T1D, so this is the
# out-of-condition look at them, not a second measurement.
fig, _ = plot_dim_gene_spatial(
    adata, panels, dfs_seed, SEED,
    n_genes=3, layer_key=LAYER_KEY,
    sample=slides["Ctrl"], sample_key=SAMPLE_KEY,
    stats=adata_emb.uns["moran_scale"]["stats"], size=4,
)
plt.show()

# %% [markdown]
# ## The negative → positive anchor axis
#
# `t = d_neg / (d_neg + d_pos)`: 0 at a dimension's negative pole, 1 at its positive one, built
# from two `find_anchor_cells` calls per section. Genes with a positive loading should rise
# toward 1 and negative ones toward 0.
#
# The local component reaches `radius x num_layers` here, which with this sweep's
# `local_component.num_layers = 1` is **110 x 1 = 110 units** against legnini23's 400 — so the
# shaded end-bands on the profile panels are much narrower, and correspondingly more of the
# axis lies beyond what a local model could carry. `REACH` is read off `cfg0`, so it follows
# the sweep rather than this comment.

# %%
from interscale.tl import local_reach_um

from src.dimension_axis import (
    axis_gene_stats,
    axis_map,
    axis_profiles,
    dimension_axis,
    plot_dimension_axis,
    scan_two_pole_dims,
    z_within_slide,
)

REACH = local_reach_um(cfg0)
AXIS_FIG_DIR = Path(BASE_DIR_REPO) / "figures" / DATA / f"dimension_axis_{MASKING}"
AXIS_FIG_DIR.mkdir(parents=True, exist_ok=True)

COND_FOVS = sorted(adata_cond.obs[SAMPLE_KEY].astype(str).unique())
print(f"local reach {REACH:g} | {len(COND_FOVS)} {CONDITION} sections | example {EXAMPLE_FOVS}")
print(f"figures -> {AXIS_FIG_DIR}")

# %% [markdown]
# **The gate.** Per dimension, on how many sections do the two poles end up far enough apart
# to be worth measuring between? `n_slides_two_foci` is usually every section — a quantile
# tail always exists — while `n_slides_both` additionally requires the poles to be at least
# `REACH` apart.

# %%
GLOBAL_DIMS = [int(d) for d in dims_used["global"][SEED]]

gate = scan_two_pole_dims(
    adata_cond,
    f"{SEED}_global_emb",
    GLOBAL_DIMS,
    quantiles=(0.90, 0.95),
    sample_key=SAMPLE_KEY,
    samples=COND_FOVS,
    link_radius=REACH,
    min_cluster_size=15,
    verbose=False,
)
gate.sort_values(["n_slides_both", "median_sep_min"], ascending=False).round(3)

# %%
best = gate.sort_values(["n_slides_both", "median_sep_min"], ascending=False).iloc[0]
AXIS_DIM, AXIS_Q = int(best["dim"]), float(best["quantile"])
print(f"axis on global dim {AXIS_DIM} at quantile {AXIS_Q:.2f}: "
      f"{int(best['n_slides_both'])}/{len(COND_FOVS)} sections usable "
      f"({int(best['n_slides_two_foci'])} had two foci at all), "
      f"median separation {best['median_sep_min']:.0f}")

# %%
axis = dimension_axis(
    adata_cond,
    f"{SEED}_global_emb",
    AXIS_DIM,
    sample_key=SAMPLE_KEY,
    samples=COND_FOVS,
    quantile=AXIS_Q,
    link_radius=REACH,
    min_cluster_size=15,
    local_reach=REACH,
    key_added=f"{SEED}_axis_dim{AXIS_DIM}",
)
print("usable sections:", len(axis.slides_with_both))
axis.per_slide.round(3).head(12)

# %%
# The axis in space, drawn the way signed_distance_map draws the one-pole distance: every cell
# coloured, both anchors ringed.
AXIS_FOVS = [s for s in EXAMPLE_FOVS if s in axis.slides_with_both] or axis.slides_with_both[:2]
print("drawing:", AXIS_FOVS)

fig, _ = axis_map(
    adata_cond,
    axis,
    samples=AXIS_FOVS,
    sample_key=SAMPLE_KEY,
    size=4,
    save=AXIS_FIG_DIR / f"dim{AXIS_DIM}_axis_map.pdf",
)

# %%
WEIGHTS = top_genes_per_dim(dfs_seed["global"], AXIS_DIM, 3)
print(WEIGHTS.round(3).to_string())

profiles, pooled = axis_profiles(
    adata_cond,
    list(WEIGHTS.index),
    axis,
    layer=LAYER_KEY,
    sample_key=SAMPLE_KEY,
    samples=axis.slides_with_both,
    n_bins=12,
    min_cells=15,
)
print("profiled:", len(profiles), "sections")

# %%
fig, _ = plot_dimension_axis(
    adata_cond, axis, profiles, WEIGHTS,
    samples=AXIS_FOVS,
    save=AXIS_FIG_DIR / f"dim{AXIS_DIM}_axis_examples.pdf",
)

# %%
# Pooled over every usable section, on the z-within-section layer: sections differ in overall
# intensity, so pooling raw would let the brightest one set the curve.
fig, _ = plot_dimension_axis(
    adata_cond, axis, pooled, WEIGHTS,
    samples=None,
    ylabel="expression (z within section)",
    title=f"global dim {AXIS_DIM}: pooled over {len(axis.slides_with_both)} {CONDITION} sections",
    save=AXIS_FIG_DIR / f"dim{AXIS_DIM}_axis_pooled.pdf",
)

# %%
# Ignore `spearman_p`: at this cell count a rank correlation of 0.01 returns p = 0, so the
# p-value is reporting n, not an effect. Read `spearman_r` against the other genes.
stats_axis = axis_gene_stats(
    adata_cond, list(WEIGHTS.index), axis, WEIGHTS, pooled,
    layer=LAYER_KEY, sample_key=SAMPLE_KEY, samples=axis.slides_with_both,
)
stats_axis.to_csv(AXIS_FIG_DIR / f"dim{AXIS_DIM}_axis_gene_stats.csv", index=False)
stats_axis.round(3)

# %% [markdown]
# ## What this notebook does and does not show
#
# It runs the legnini23 stability pipeline end to end on melton25, sharing the selection code
# rather than reimplementing it, so the two datasets stay comparable.
#
# What it cannot show, on sweep `k0y6dgk6`, is whether InterScale's gene loadings are stable:
# all five checkpoints reconstruct slightly below the constant per-gene mean (val_r2
# -0.0054 +/- 0.0014), so their decoders carry no programme to be stable about. The same holds
# for the superseded `4ztsppu8`. The retrain changed data, mask rate, monitor and schedule but
# kept sweep sio2fsjm's architecture, which was selected on the old 979-gene data; the next step
# is a stage-1 search on the current data (`hyperparameters_melton25_genemask.yaml`, ranked on
# `val_r2`), and a seed sweep of its winner. Re-read the health check cell after that retrain:
# once the median clears the within-cell bar, every number below it becomes interpretable without
# any other change to this notebook.
#
# **What the run produced (2026-11-01, seeds 40–44).** No gene is selected in all five seeds,
# for either decoder (0 local, 0 global), and none in any four; three-seed intersections are
# 0.2 (local) and 0.0 (global) on average. Pairs share 1.9 local / 1.0 global genes against
# ~0.18 expected by chance. That pairwise excess is not evidence of stability here: the
# `loading_x_sd` ranking favours high-variance genes, and the genes that recur (REG1A,
# SERPINA3, PRSS2, HLA-C, VIM) are the panel's most variable acinar and inflammatory genes, which
# a decoder at the mean predictor still ranks high because the score multiplies by sd. Per seed, each decoder's
# median per-gene test r2 is between -0.37 and -1.73.
