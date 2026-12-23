# %% [markdown]
# # Ablation study for sliding windows
#
# This tutorials shows how to set up an multiple slide molecular cartography dataset used from [Legnini et al., 2023](https://doi.org/10.1038/s41592-023-01986-w). To follow along with this and the following tutorials, please execute the following steps first:
#
# - Set up InterScale environment (see instructions in ReadMe)
# - Download the sample data from the original publication from [Zenodo](https://doi.org/10.5281/zenodo.6143560) under the accession no. 6143561

# %%
import scanpy as sc
import squidpy as sq
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse import issparse
import seaborn as sns
from scipy.sparse import csr_array, csr_matrix, issparse
import interscale

from pathlib import Path

import warnings
warnings.filterwarnings('ignore')

# %%
import os

# LRZ home
if os.path.exists("/dss/dsshome1/05/di93tig"):
    print('LRZ cluster')
    CLUSTER = 'LRZ'
    BASE_DIR_REPO = "/dss/dsshome1/05/di93tig/1_projects" 
    BASE_DIR_PROJECT = "/dss/dssfs03/tumdss/pn36po/pn36po-dss-0002/di93tig/Projects/A3_InterScale"
elif os.path.exists("/home/icb/francesca.drummer/"):
    print('HPC cluster')
    CLUSTER = 'HPC'
    BASE_DIR_REPO = "/home/icb/francesca.drummer/1-Projects/A3_InterScale/InterScale_reproducibility/"
    BASE_DIR_PROJECT = "/lustre/groups/ml01/projects/2024_spatial_long_range_GT_francesca.drummer/"
else:
    print('unkown')
    CLUSTER = 'unknown'
DATA = "legnini23"

# %%
import yaml
with open(os.path.join(BASE_DIR_REPO, "figures/config.yml"), "r") as f:
    config = yaml.safe_load(f)

PALETTE = config["palettes"]["continuous"]
#CELL_TYPE_COLORS = config["palettes"][DATA]

slides = config["slide_examples"]["legnini23"]

# %% [markdown]
# <mark>TODO: Change data path</mark>

# %%
LRZ_LEGNINI23 = f'{BASE_DIR_PROJECT}/data/{DATA}.h5ad'  

# %% [markdown]
# ## Load data

# %%
adata = sc.read_h5ad(LRZ_LEGNINI23)
adata

# %%
print('Zero count cells: ', (adata.X.sum(1) ==0).sum())

# %%
# only needed when re-running on an adata that already carries the zones
adata.obs.drop(columns=["SHH_zone"], errors="ignore", inplace=True)

# %%
from interscale.tl import clustering

# The last edge is open-ended on purpose. create_spatial_cluster_distance bins
# dist_to_SHH with pd.cut, so any cell beyond the last edge becomes NaN in
# SHH_zone. With a closed edge at 6000 that silently dropped 685 cells of
# slide1_C2-2 (dist_to_SHH 6000-8034, the only slide reaching that far), and the
# NaN propagated into sliding_window_low -> scvi's CategoricalObsField assigns
# code -1 and register_fields dies with
#   ValueError: Making .obs["sliding_window_low"] categorical failed.
# np.inf puts that tail into 'far', where it belongs, and keeps 4 rings.
ring_edges  = [0, 200, 2000, 3000, np.inf]
ring_labels = ['SHH', 'near', 'medium', 'far']

clustering.create_spatial_cluster_distance(
    adata, 'SHH', 'sample',
    distance_bins=ring_edges,
    bin_labels=ring_labels,
    threshold=95,
)

# %%
sq.pl.spatial_scatter(
    adata[adata.obs['sample'].isin([slides["Ctrl"], slides["SSH"]])],
    spatial_key = 'spatial',
    library_key='sample', 
    #library_id = [839, 6],
    color="SHH_zone", #cell_type_coarse",
    shape= None,
    size = 10,
)

# %%
sq.pl.spatial_scatter(
    adata[adata.obs['sample'].isin([slides["Ctrl"], slides["SSH"]])],
    spatial_key = 'spatial',
    library_key='sample', 
    #library_id = [839, 6],
    color="dist_to_SHH", #cell_type_coarse",
    shape= None,
    size = 10,
)

# %% [markdown]
# Check that no NaN's exists in the data.

# %%
# dropna=False: a plain groupby().size() hides exactly the NaNs this checks for
print(adata.obs["SHH_zone"].value_counts(dropna=False))
assert adata.obs["SHH_zone"].isna().sum() == 0, (
    "cells outside every ring - widen ring_edges (the last edge must cover max(dist_to_SHH))"
)

# %% [markdown]
# ## Load trained models

# %%
import sys

project_root = Path(BASE_DIR_REPO)  # InterScale_reproducibility, for `from src.wandb import ...`
sys.path.insert(0, str(project_root))

# The interscale package is a SIBLING of InterScale_reproducibility, not a subdirectory of it, so
# `Path(BASE_DIR_REPO) / "interscale"` points at nothing here. It only resolved in
# 3_sliding_window_ablation.ipynb, where BASE_DIR_REPO is the A3_InterScale root.
INTERSCALE_REPO = project_root.parent / "interscale"
REGISTRY = INTERSCALE_REPO / "config_files" / "registry.yaml"

DATASET = "legnini23"

# ---------------------------------------------------------------------------------------------
# WHICH MASKING ARM TO LOAD.  Flip this and re-run from here; nothing below is arm-specific.
#
#   "cell"  whole cells are blanked and all G genes of them are scored  (mask_strategy "node")
#   "gene"  individual (cell, gene) entries are blanked and only those are scored
#
# The two sweeps below are matched: same five seeds, same 300 epochs, same architecture, and both
# trained with MASK_VALUE = -1. They differ only in masking granularity and its rate, so a
# difference in how stable the gene loadings are across seeds is attributable to that.
#
# The rate is not the same number in the two arms because it is not the same quantity: 0.30 of
# the CELLS vs 0.25 of every cell's GENES. 0.25 is where gene masking measurably wins
# (val_concordance_corr 0.1947 +/- 0.0041 against cell 0.30's 0.1634 +/- 0.0084, 3 seeds).
#
# NOTE these are NOT the published seed_stability/ models. Those were trained at the old 100-epoch
# default with MASK_VALUE = 0 and are left untouched in `.../legnini23_revision/seed_stability/`.
# 300 epochs because at 100 no trial on this dataset ever early-stops (optim.min_delta is 0.0, so
# only the n_epochs cap stops a run) and 100 -> 300 moves val_concordance_corr by +200% to +286%;
# seed spread is 2-18% at 100 and 1-4% at 300, so a stability analysis at 100 would largely be
# measuring undertraining.
# ---------------------------------------------------------------------------------------------
MASKING = "cell"  # "cell" | "gene"

ARMS = {
    "cell": {
        "task": "node_reg",
        "sweep_id": "ze40fzaz",  # config_files/sweeps/seed_cell_masking.yaml
        # Nothing to override: node_reg's registry defaults are what the sweep trained with.
        "overrides": {},
    },
    "gene": {
        "task": "node_reg_genemask",
        "sweep_id": "dty3dlk3",  # config_files/sweeps/seed_gene_masking.yaml
        # The sweep pinned the rate below the task file's 0.5; build_cfg has to reapply it or the
        # config recorded here is not the one that trained. (It changes no tensor shape, so
        # loading would succeed either way -- which is exactly why it would go unnoticed.)
        "overrides": {"dataset.mask_percentage": 0.25},
    },
}
assert MASKING in ARMS, f"MASKING must be one of {sorted(ARMS)}"
ARM = ARMS[MASKING]
TASK, SWEEP_ID = ARM["task"], ARM["sweep_id"]

# The checkpoints come from the SWEEP, not from a path. Each run of these two sweeps uploaded its
# best checkpoint as the wandb artifact `model-<run_id>:best` (one file, `model.ckpt`), and that
# upload is now the only copy: the `model.save` trees the runs wrote to --
# results/legnini23_revision/seed_stability_{cell,gene}/ -- no longer exist on lustre. SWEEP_ID is
# therefore the one identifier this notebook needs to name a set of trained models, and it is the
# same id that `sweep_df` below is built from, so the models and the reported metrics cannot
# come from different runs.
#
# ARTIFACT_DIR is only a download cache, one subdirectory per run id (the layout
# 3_sliding_window_ablation.ipynb already writes). wandb re-uses a file whose digest matches, so
# re-running this notebook costs an API call per seed rather than a download.
ARTIFACT_DIR = Path(BASE_DIR_PROJECT) / "wandb_artifacts"
# Per-arm, so the two arms' per-gene CSVs can sit side by side instead of overwriting each other.
RESULTS_DIR = Path(BASE_DIR_PROJECT) / "results" / DATA / f"rec_seed_stablity_{MASKING}"

assert REGISTRY.exists(), f"registry not found: {REGISTRY}"
print(f"masking     {MASKING} (task {TASK}, sweep {SWEEP_ID})")
print(f"registry    {REGISTRY}\nartifacts   {ARTIFACT_DIR}\nresults     {RESULTS_DIR}")
print(
    f"retrain with:  SWEEP_ID={SWEEP_ID} sbatch scripts/run.sh {DATASET} {TASK} "
    f"--sweep_cfg config_files/sweeps/seed_{MASKING}_masking.yaml --sweep_goal robustness --count 5"
)


# %%
import os
from pathlib import Path

import wandb

from interscale.evaluation import plot_global_directionality
from interscale.evaluation.net_streams import compute_hierarchical_net_flow
from interscale.tl.utils import set_full_reproducibility
from src.wandb import Wandb_evaluation, plot_f1_across_seeds, sweep_checkpoint_loader

# Everything that used to be defined inline in this notebook now lives in
# src/decoder_stability.py, so that notebooks/Cosmx/4_decoder_stability_cosmx.ipynb runs the
# SAME selection code rather than a copy of it. The two notebooks are meant to be a
# like-for-like comparison of loading stability across two datasets, and that only holds if
# the gene-selection code is literally shared.
#
# `expected_intersection` used to be imported from interscale.tl.utils, where it does not
# exist -- it lives in src/utils.py, now next to `intersection_tail_probability`, which
# `tail_prob_by_k` needs and which this notebook previously relied on being left in the
# kernel by a cell that has since been deleted. Both are re-exported here.
from src.decoder_stability import (
    GROUP_COLORS,
    build_cfg as _build_cfg,
    collect_gene_sets,
    dim_embedding_adata,
    dim_names,
    plot_dim_gene_spatial,
    expected_intersection,
    intersection_by_k,
    intersection_tail_probability,
    local_global_split,
    overlap_matrix,
    per_gene_metrics,
    plot_intersection_by_k,
    plot_membership,
    plot_tail_prob_by_k,
    run_seed_inference,
    tail_prob_by_k,
    top_genes_per_dim,
)

wandb.login()

# %% [markdown]
# ## Load WandB sweep

# %% [markdown]
# Load sweep from WandB (5 seeds, all the same model parameters)

# %%
# NOT `wandb = ...`: that name is the wandb module, imported two cells up, and rebinding it is
# what made `wandb.Api(timeout=60)` raise AttributeError further down.
#
# SWEEP_ID comes from the MASKING switch above. The first argument is only a label --
# Wandb_evaluation hardcodes entity/project to francesca-drummer/InterScale_hyperparameter_sweep.
sweep_eval = Wandb_evaluation(
    "InterScale",
    SWEEP_ID,
    local_component=True,
    global_component=True,
    sweep_goal="robustness",
    classes=[None],
)


# %%
sweep_df = sweep_eval.get_dataframe()
sweep_df.head()

# %% [markdown]
# ## Model inference
#
# Load each of the five seed models, run inference, and keep
#
# - `local_emb[seed]` / `global_emb[seed]` &mdash; the two embeddings, `(n_cells, n_embed)`
# - `models[seed]` &mdash; the loaded `CombinedModel`, for the gene-loading section below
# - `performance[seed]` &mdash; per-gene reconstruction scores, also written to
#   `results/legnini23/rec_seed_stablity/model_{seed}_performance.csv`
#
# The models are loaded from the sweep's **wandb artifacts** rather than from disk. Every run of
# these sweeps uploaded its best checkpoint as `model-<run_id>:best` (a single `model.ckpt`), and
# the `model.save` directories they also wrote to &mdash;
# `legnini23_revision/seed_stability_{cell,gene}/` &mdash; have since been cleaned up, so the
# artifacts are the surviving copy. It also means `SWEEP_ID` alone identifies the models, the
# metrics and the configs together.
#
# **The seed cannot be read off `run.config['optim']['seed']`.** `main_sweep.py` calls
# `wandb.init(config=cfg)` *before* `apply_sweep_config`, so the nested config wandb stored is the
# base config &mdash; seed 44 for all five runs, which is also why every run is named `..._44_...`.
# Only the flattened `run.config['optim.seed']` (what `sweep_df["seed"]` reads) carries the trial's
# actual value, and it is what `build_cfg` applies below.

# %%
from functools import partial

# `config_files/sweeps/seed_{cell,gene}_masking.yaml` declare optim.seed over [40..44], a fixed
# optim.n_epochs and model.save, and -- for the gene arm only -- a fixed
# dataset.mask_percentage. Reapplying those on top of the resolved (DATASET, TASK) pair
# reproduces the config each trial trained with; everything else (radius 200, n_embed 16,
# dual_decoder) comes from the registry, unchanged.
#
# optim.seed is still not cosmetic, even though the artifact is called `model.ckpt` and no
# longer names the seed: get_model_filename_prefix(cfg) is compared against the trial's own
# `run.summary["checkpoint_prefix"]` before each load, so a seed -> run_id mix-up raises instead
# of quietly analysing the same model five times. The prefix also carries dataset.name, which the
# registry sets to legnini23_genemask for the gene arm, so it separates the two arms as well.
build_cfg = partial(
    _build_cfg,
    DATASET,
    TASK,
    REGISTRY,
    # cfg.model.save is where the TRAINING job wrote. Nothing here reads it -- the checkpoint
    # comes from the run's artifact -- but build_cfg requires a path, so it gets the cache.
    models_dir=ARTIFACT_DIR,
    overrides={"optim.n_epochs": 300, **ARM["overrides"]},
)

# per_gene_metrics is imported from src.decoder_stability; run_seed_inference calls it.

# %%
from interscale.tl import remove_zero_expression_cells

# Training ran on the zero-expression-filtered adata (43762 -> 43114 cells here). Inference has to
# filter identically, or the per-sample graphs handed to the model are not the graphs it was
# trained on.
#
# remove_zero_expression_cells reads adata.X, and a cell further down repoints adata.X at
# log1p_norm -- where no cell sums to zero, so re-running this cell after that one would silently
# keep all 43762. layers['raw'] is the same matrix X holds on load (identical nnz, identical 648
# zero rows), so restoring it first makes this cell order-independent.
adata.X = adata.layers["raw"]
adata = remove_zero_expression_cells(adata)

SEEDS = sorted(sweep_df["seed"].astype(int))
print("seeds:", SEEDS)

cfg0 = build_cfg(SEEDS[0])
window_key = cfg0.dataset.sample_key[0]
assert cfg0.model.decoder.dual_decoder, (
    "cfg has no local decoder, so there is nothing to compare against the global one"
)

# Below max_seq_len, tl/padding.py random-subsamples each graph every call instead of erroring,
# so the predictions would come from a graph the model never saw.
sizes = adata.obs[window_key].value_counts()
sizes = sizes[sizes > 0]
assert sizes.max() <= cfg0.model.global_component.parameters.max_seq_len, (
    f"largest {window_key} graph is {sizes.max()} cells but max_seq_len is "
    f"{cfg0.model.global_component.parameters.max_seq_len}"
)
print(f"{len(sizes)} graphs over '{window_key}', largest {sizes.max()} cells "
      f"(max_seq_len {cfg0.model.global_component.parameters.max_seq_len})")

# Ground truth is the layer the decoders were trained to reconstruct, NOT .X -- this h5ad keeps
# counts in X (max ~120) against log1p-scale predictions (max ~4.8).
_y_true = adata.layers[cfg0.dataset.layer_key]
y_true = np.asarray(_y_true.todense() if issparse(_y_true) else _y_true, dtype=np.float64)

DECODERS = {"local": "_y_pred_local", "global": "_y_pred_global"}
# 'all' first so the csv leads with the number over every cell; the three real splits follow so
# the test rows stay comparable to the sweep's `test_r2` / `test_pearson_corr` columns.
SPLITS = ["all", "train", "val", "test"]

# %%
# seed -> wandb run id, taken from the dataframe already built for SWEEP_ID, so the checkpoints
# and the sweep metrics plotted elsewhere in this notebook are the same five runs by
# construction. Each load downloads `model-<run_id>:best` into ARTIFACT_DIR/<run_id> (cached
# after the first time) and checks the cfg against that run before touching the weights.
load_from_sweep = sweep_checkpoint_loader(
    SWEEP_ID,
    ARTIFACT_DIR,
    run_ids=dict(zip(sweep_df["seed"].astype(int), sweep_df["id"])),
)

# %%
# Writes obsm[f"{seed}_local_emb"] / obsm[f"{seed}_global_emb"] and
# layers[f"{seed}_y_pred_local"] / layers[f"{seed}_y_pred_global"] into adata, plus one
# per-gene csv per seed under RESULTS_DIR. The seed prefix is what lets the gene-loading
# section below revisit any seed, not only the last one inferred.
adata, models, local_emb, global_emb, performance = run_seed_inference(
    adata,
    SEEDS,
    build_cfg,
    None,  # no local checkpoint directory -- the models come from wandb, see load_model below
    RESULTS_DIR,
    load_model=load_from_sweep,
    y_true=y_true,
    # 40 for every model, which is what this notebook has always done. Nothing stochastic
    # happens between the load and the forward pass, so it does not change the predictions --
    # but it is stated here rather than inherited from whatever was last in scope.
    repro_seed=40,
)

# %% [markdown]
# ## Gene loadings

# %%
from interscale.evaluation import (
    gene_loadings,
    calculate_gene_ranks,
    latent_rank_report,
    get_genes_dim,
    calculate_dim_importance,
)

# %%
adata

# %%
print(SEEDS, models)

# %%
SEED = SEEDS[-2]

# %%
TRUE_LOCAL_GENES = ['DBX2', 'AGO2', 'CUX2', 'FOS', 'GLI1', 'PAX6', 'TUBB3', 'SATB2', 'DBX1', 'NKX6.1', 'ISL1', 'JUNB']
TRUE_GLOBAL_GENES = ["AC129492.1", "TBP", "VAMP2", "FOXO6", "NEUROD1", "NEUROG2", "OLIG2", "PAX7", "DBX1", "HHIP", "PER3", "POLR1B", "PROM1", "ZNF609"]

# %%
# NOTE this now standardizes the LOCAL loadings by the local embedding's std. The loop this
# replaces passed f"{SEED}_global_emb" as `local_latent_key`, i.e. it rescaled every local
# dimension by the wrong constant -- which changes the dimension ranking and therefore which
# genes are selected. The local gene sets below will not reproduce the previous run's.
df_local_list, df_global_list, dims_used = collect_gene_sets(
    adata,
    models,
    SEEDS,
    layer_key="log1p_norm",
    n_embed=cfg0.model.n_embed,
    # Every dimension, as before. n_embed is 16 here and the panel is 88 genes, so
    # scoring all of them is not the near-whole-panel selection it would be on CosMx
    # (n_embed 128, 979 genes) -- see collect_gene_sets' `dims` docstring.
    dims="all",
    n_top=3,
    rank_by="loading_x_sd",
    min_frac=0.0,
    enforce_specificity=False,
    specificity_min=1.5,
    cumulative_cutoff=None,
    spacing=2,
    plot=True,
)

# %%
plot_membership(TRUE_LOCAL_GENES, df_local_list, labels=SEEDS, only_truth = False)

# %%
plot_membership(TRUE_LOCAL_GENES, df_local_list, labels=SEEDS, only_truth = True)

# %%
plot_membership(TRUE_GLOBAL_GENES, df_global_list, labels=SEEDS, only_truth = False)

# %%
plot_membership(TRUE_GLOBAL_GENES, df_global_list, labels=SEEDS, only_truth = True)

# %%
global_sizes = []
for df in df_global_list:
    global_sizes.append(len(df.index))

# %%
exp_intersection = {}
for df_list, component in [(df_local_list, 'local'), (df_global_list, 'global')]:
    sizes = []
    for df in df_list:
        sizes.append(len(df.index))
    exp_intersection[component] = expected_intersection(sizes, pool = len(adata.var_names))

# %%
exp_intersection

# %%
plot_intersection_by_k({"local": df_local_list, "global": df_global_list},
                       pool=88, log=True)

# %%
plot_tail_prob_by_k({"local": df_local_list, "global": df_global_list}, pool=88)

# %%
for name, df_list in [("local", df_local_list), ("global", df_global_list)]:
    overlap, common = overlap_matrix(df_list, labels=SEEDS)
    print(f"--- {name} ---")
    print(overlap)
    print(f"{len(common)} genes in all {len(df_list)} seeds:", sorted(common)[:10], "\n")

# %%
# The last seed's two sets. Which genes both decoders pick up is the read-out here -- the
# local/global split is only interpretable per model, not pooled over seeds.
for name, split in [(f"seed {SEEDS[-1]}", local_global_split(df_local_list[-1], df_global_list[-1]))]:
    print(name)
    for k, v in split.items():
        print(f"  {k:14s} ({len(v):2d}): {v}")

# %% [markdown]
# ## Stability test

# %%
DIMS = None # "all" or None

# %%
df_local_list, df_global_list, dims_used = collect_gene_sets(
    adata,
    models,
    SEEDS,
    dims=DIMS,
    layer_key="log1p_norm",
    n_embed=cfg0.model.n_embed,
    n_top=3,
    rank_by="loading_x_sd",
    min_frac=0.2,
    enforce_specificity=True,
    specificity_min=1.5,
    cumulative_cutoff=0.6,
    spacing=2,
    plot=True,
)

# %%
import numpy as np

SEED = 43

# dim_embedding_adata names the columns dim_{which}_{i} with i the 0-BASED latent index. The
# loop this replaces numbered them from 1 (`range(1, n_embed + 1)`) while `dims_used` -- and
# the column labels of the gene-set frames -- are 0-based, so every name here was off by one
# against the dimension whose genes we look up below, and dim_*_0 was missing from the object
# altogether. The Moran ranking is only comparable to the loadings if the two agree.
adata_emb = dim_embedding_adata(adata, SEED)

# %%
local_dims = dim_names('local', dims_used['local'][SEED])
global_dims = dim_names('global', dims_used['global'][SEED])
print('local ', local_dims)
print('global', global_dims)

# %%
import interscale as isc
CONDITION = 'SHH'
N_TOP = 5
adata_cond = adata_emb[adata_emb.obs["condition"] == CONDITION].copy()
isc.tl.moran_scale(adata_cond, library_key='sample')
isc.pl.moran_auc(adata_cond, n_top=N_TOP)  

# %%
isc.pl.moran_curves(adata_cond,  genes = local_dims + global_dims, n_top=N_TOP)

# %%
sq.pl.spatial_scatter(
    adata_emb[adata.obs['sample'].isin([slides["Ctrl"], slides["SSH"]])],
    color=local_dims + global_dims, #cell_type_coarse",
    library_key = 'sample',
    shape= None,
    size = 10,
)

# %% [markdown]
# ### Does a dimension look like the genes it loads on?
#
# The Moran curves rank *dimensions*; `collect_gene_sets` ranks *genes*. This puts the two
# next to each other in space: one row per dimension the local index calls most local or most
# global, the dimension itself on the left and the three genes at the top of its loadings to
# its right, all on the same slide and the same cells.
#
# It is the visual check on the smoothing question. The dimensions already sit well below the
# genes on the Moran curves; if a dimension is a smoothed version of its genes it will show
# the genes' pattern with the texture taken out, and if it is reading something else it will
# not look like them at all. Each gene panel carries the Pearson r between that gene and the
# dimension over the cells drawn, so the impression the picture gives has a number beside it
# -- the r is computed per cell and is therefore *not* smoothed, which is why a dimension can
# look like a gene and still correlate weakly with it.
#
# The genes come from the frames built in the stability section above (`DIMS = None`,
# `n_top=3`, cumulative cutoff 0.60), i.e. the same selection `dims_used` came from.

# %%
# The local index ranks across BOTH components on purpose: the question is which dimensions
# carry local and which carry tissue-scale structure, and the answer is not required to line
# up with which decoder they belong to. `top_local_global` is the same ranking the colours in
# `moran_auc` and the curves above come from.
top_local, top_global = isc.pl.top_local_global(
    adata_cond, n_top=N_TOP, features=local_dims + global_dims
)
print('most local :', top_local)
print('most global:', top_global)

# %%
# Three rows per group keeps the figure readable; raise N_PANEL to see the rest of N_TOP.
N_PANEL = 3
i_seed = SEEDS.index(SEED)
dfs_seed = {'local': df_local_list[i_seed], 'global': df_global_list[i_seed]}
panels = top_local[:N_PANEL] + top_global[:N_PANEL]

fig, dim_gene_table = plot_dim_gene_spatial(
    adata,
    panels,
    dfs_seed,
    SEED,
    n_genes=3,
    layer_key='log1p_norm',
    sample=slides['SSH'],
    stats=adata_cond.uns['moran_scale']['stats'],
    size=4,
    save=RESULTS_DIR / f'dim_vs_top_genes_seed{SEED}_{slides["SSH"]}.pdf',
)
plt.show()

# %%
# Loading against correlation, for the rows above. A gene with a large loading and an r near
# zero is the case to be suspicious of: the decoder weights it heavily but the dimension does
# not track it cell by cell.
dim_gene_table.sort_values(['which', 'dim', 'rank']).round(3)

# %%
# The same dimensions on the control slide. These dimensions were ranked on the SHH condition,
# so this is the out-of-condition look at them, not a second measurement.
fig, _ = plot_dim_gene_spatial(
    adata,
    panels,
    dfs_seed,
    SEED,
    n_genes=3,
    layer_key='log1p_norm',
    sample=slides['Ctrl'],
    stats=adata_cond.uns['moran_scale']['stats'],
    size=4,
)
plt.show()

# %% [markdown]
# ### From panel-by-panel reading to an axis: the two poles of a dimension
#
# Reading `plot_dim_gene_spatial` panel by panel works but says nothing about *ranges and
# scales*: a dimension is strongly negative over there, some genes look like they follow, and
# that is as far as the eye gets. Several of these dimensions have **two** foci — one of
# strongly negative values and one of strongly positive. Those two define an axis, and the
# genes can be profiled along it.
#
# The coordinate is
#
# > `t = d_neg / (d_neg + d_pos)`,  0 at the negative pole, 1 at the positive one,
#
# built from two `find_anchor_cells` calls (`sign="-"` and `sign="+"`) and their signed
# distance fields. It is unitless, so slides with different pole separations pool onto one
# curve. A gene with a positive loading should rise toward 1 and one with a negative loading
# toward 0 — that is the claim the figure either supports or does not.
#
# Everything except the coordinate is reused: `interscale.tl.profile_by_distance` takes `t`
# as an ordinary distance vector, and the loading-weighted program score is the construction
# `4_d_communication_score` already applies against `dist_to_SHH`.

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

# num_layers hops over a radius-`radius` graph: the hard bound on how far a cell's own
# expression travels through the local component. 2 x 200 um here.
REACH = local_reach_um(cfg0)

AXIS_FIG_DIR = Path(BASE_DIR_REPO) / "figures" / DATA / f"dimension_axis_{MASKING}"
AXIS_FIG_DIR.mkdir(parents=True, exist_ok=True)

# Both example slides, as the 4_b anchor section does -- the Ctrl slide is the comparison,
# not a slide to drop. ALL_SLIDES is what the axis is built over, so the gate below reports
# on the whole dataset and the pooled curve has every slide available to it.
EXAMPLE_SLIDES = [slides["Ctrl"], slides["SSH"]]
ALL_SLIDES = sorted(adata.obs["sample"].astype(str).unique())
print(f"local reach {REACH:g} um | {len(ALL_SLIDES)} slides | example {EXAMPLE_SLIDES}")
print(f"figures -> {AXIS_FIG_DIR}")

# %% [markdown]
# **The gate.** Run this before building anything: per dimension, on how many slides do the
# two poles end up far enough apart to be worth measuring between?
#
# `find_anchor_cells` cuts at a per-sample **quantile**, so both tails exist on every slide —
# `n_slides_two_foci` is usually every slide. What is not guaranteed is *separation*, and
# `n_slides_both` adds that: the poles must be at least `REACH` apart, because an axis
# shorter than one local neighbourhood cannot show anything the local component could not.
#
# The poles are deliberately **not** required to straddle zero. A latent dimension carries an
# arbitrary offset, so dim 5 can sit below zero across a whole slide and still have a clear
# low end and high end — which is exactly the gradient being measured.

# %%
GLOBAL_DIMS = [int(d) for d in dims_used['global'][SEED]]

gate = scan_two_pole_dims(
    adata,
    f"{SEED}_global_emb",
    GLOBAL_DIMS,
    quantiles=(0.90, 0.95),
    samples=ALL_SLIDES,
    link_radius=REACH,
    min_cluster_size=15,
    verbose=False,
)
gate.sort_values(["n_slides_both", "median_frac_corridor"], ascending=False).round(3)

# %%
# Pick the dimension with the most bipolar slides, breaking ties on how much of a slide
# survives the corridor filter -- a wide corridor means the poles really are two ends of the
# tissue rather than two spots off to one side.
#
# NOT hardcoded: 4_b pins `DIM = 5` over its own data-driven choice and then reports on a
# dimension the selection never picked. Pin it here only deliberately, e.g.
#   AXIS_DIM, AXIS_Q = 5, 0.90
best = gate.sort_values(["n_slides_both", "median_sep_min"], ascending=False).iloc[0]
AXIS_DIM, AXIS_Q = int(best["dim"]), float(best["quantile"])
print(f"axis on global dim {AXIS_DIM} at quantile {AXIS_Q:.2f}: "
      f"{int(best['n_slides_both'])}/{len(ALL_SLIDES)} slides usable "
      f"({int(best['n_slides_two_foci'])} had two foci at all), "
      f"median separation {best['median_sep_min']:.0f} um")

# %%
axis = dimension_axis(
    adata,
    f"{SEED}_global_emb",
    AXIS_DIM,
    samples=ALL_SLIDES,
    quantile=AXIS_Q,
    link_radius=REACH,
    # corridor defaults to inf -- every cell keeps a coordinate, which is what makes the map
    # below cover the whole tissue the way the 4_b anchor maps do. Set corridor=0.25 as a
    # check: if the profiles move a lot, their shape was carried by off-axis cells.
    min_cluster_size=15,
    local_reach=REACH,
    key_added=f"{SEED}_axis_dim{AXIS_DIM}",
)
print("usable slides:", axis.slides_with_both)
print("example slides usable:",
      [s for s in EXAMPLE_SLIDES if s in axis.slides_with_both])
axis.per_slide.round(3)

# %% [markdown]
# **The axis in space**, drawn the way `signed_distance_map` draws the one-pole distance in
# `4_b`: every cell coloured, both anchors ringed. `t` runs 0 at the negative pole to 1 at the
# positive one, so a slide reads as the gradient between the two foci.

# %%
fig, _ = axis_map(
    adata,
    axis,
    samples=EXAMPLE_SLIDES,
    titles=[f"{s}\n{adata.obs.loc[adata.obs['sample'] == s, 'condition'].iloc[0]}"
            for s in EXAMPLE_SLIDES],
    size=10,
    save=AXIS_FIG_DIR / f"dim{AXIS_DIM}_axis_map.pdf",
)

# %%
# The same three genes the spatial figure draws, with their signed loadings as the weights.
WEIGHTS = top_genes_per_dim(dfs_seed['global'], AXIS_DIM, 3)
print(WEIGHTS.round(3).to_string())

profiles, pooled = axis_profiles(
    adata,
    list(WEIGHTS.index),
    axis,
    layer='log1p_norm',
    samples=axis.slides_with_both,
    n_bins=12,
    min_cells=15,
)
print("profiled:", sorted(profiles))

# %%
# Both example slides side by side, in raw log1p_norm units -- the panel that shows the actual
# expression range, which a z-scored curve hides. Ctrl on the left, SHH on the right, so the
# gradient can be read against a slide that has no graft.
fig, _ = plot_dimension_axis(
    adata,
    axis,
    profiles,
    WEIGHTS,
    samples=EXAMPLE_SLIDES,
    save=AXIS_FIG_DIR / f"dim{AXIS_DIM}_axis_examples.pdf",
)

# %%
# Pooled over every bipolar slide, on the z-within-slide layer. Slides differ in overall
# intensity, so pooling in raw units would let the brightest slide set the curve; z-scoring
# within the slide first removes the offset and keeps the shape, which is what is compared.
fig, _ = plot_dimension_axis(
    adata,
    axis,
    pooled,
    WEIGHTS,
    samples=None,            # one "pooled" column; the frame already averages the slides
    ylabel="expression (z within slide)",
    title=f"global dim {AXIS_DIM}: pooled over {len(axis.slides_with_both)} usable slides",
    save=AXIS_FIG_DIR / f"dim{AXIS_DIM}_axis_pooled.pdf",
)

# %%
# Per gene: loading, per-CELL rank correlation with t, and the binned slope. The Spearman is
# per cell on purpose -- computed on the binned means it would come out two to three times
# too high, because binning averages the scatter away.
#
# `sign_agrees` asks whether the gene moves the way its loading says it should. With three
# genes this describes three genes; it is not a test.
#
# Ignore `spearman_p`. These profiles run over ~30k cells, where a rank correlation of 0.03
# returns p = 0 -- the p-value is reporting the cell count, not an effect. Read `spearman_r`
# against the other genes in the same table.
stats_axis = axis_gene_stats(
    adata, list(WEIGHTS.index), axis, WEIGHTS, pooled,
    layer='log1p_norm', samples=axis.slides_with_both,
)
stats_axis.to_csv(AXIS_FIG_DIR / f"dim{AXIS_DIM}_axis_gene_stats.csv", index=False)
stats_axis.round(3)

# %% [markdown]
# **Is this axis just the SHH gradient?** `dist_to_SHH` was computed at the top of this
# notebook from the SHH+ cells themselves, so it is an annotation-derived axis with no model
# in it. If `t` reproduces it, the dimension has found the known gradient -- which is a
# result, and the cheapest sanity check available. If it does not, the dimension is reading
# something else, which is a different and more interesting result.

# %%
from scipy.stats import spearmanr

ok = np.isfinite(axis.t) & np.isfinite(adata.obs['dist_to_SHH'].to_numpy())
rows = []
for s in axis.slides_with_both:
    m = ok & (adata.obs['sample'].astype(str) == s).to_numpy()
    if m.sum() < 10:
        continue
    rho, p = spearmanr(axis.t[m], adata.obs['dist_to_SHH'].to_numpy()[m])
    rows.append({'sample': s, 'n': int(m.sum()), 'spearman_t_vs_dist_to_SHH': rho, 'p': p})
pd.DataFrame(rows).round(3)

# %%
from statsmodels.stats.multitest import multipletests

def perm_q_corr(Z, X, dims, B=1000, seed=0):
    rng = np.random.default_rng(seed); N, F = X.shape
    Xc = (X - X.mean(0))/(X.std(0)+1e-9)
    Q = np.ones((F, len(dims)))
    for j, e in enumerate(dims):
        z = (Z[:,e]-Z[:,e].mean())/(Z[:,e].std()+1e-9)
        obs = np.abs(Xc.T @ z / N)                      # [F]
        ge = np.zeros(F)
        for _ in range(B):
            ge += (np.abs(Xc.T @ z[rng.permutation(N)] / N) >= obs)
        p = (1+ge)/(B+1)
        Q[:,j] = multipletests(p, method='fdr_bh')[1]   # BH per dimension
    return Q


# %%
adata.uns[f"{SEED}_local_dim_importance"]

# %%
import scipy.sparse as sparse

Z_local  = adata.obsm[f"{SEED}_local_emb"]     # [N, E]
Z_global = adata.obsm[f"{SEED}_global_emb"]    # [N, E]
X        = adata.layers["log1p_norm"]         # [N, F]  -- same layer as the loadings
if DIMS == "all":
    dims_local = adata.uns[f"{SEED}_local_dim_importance"]['dims_sorted']
    dims_global = adata.uns[f"{SEED}_global_dim_importance"]['dims_sorted']
else:
    dims_local = adata.uns[f"{SEED}_local_dim_importance"]['dims_left']
    dims_global = adata.uns[f"{SEED}_global_dim_importance"]['dims_left']
    
X = np.asarray(X.todense()) if sparse.issparse(X) else np.asarray(X)

Q_local  = perm_q_corr(Z_local,  X, dims_local)
Q_global = perm_q_corr(Z_global, X, dims_global)

# %%
gene_names = adata.var_names
gene_sig_local = (Q_local < 0.005).any(axis=1)   # [F] boolean, per gene
stable_local_genes = gene_names[gene_sig_local]

# %%
gene_sig_global = (Q_global < 0.005).any(axis=1)   # [F] boolean, per gene
stable_global_genes = gene_names[gene_sig_global]

# %%
len(stable_local_genes)

# %%
plot_membership(stable_local_genes, df_local_list, labels=SEEDS, only_truth = True)

# %%
plot_membership(stable_global_genes, df_global_list, labels=SEEDS, only_truth = True)

# %%
adata

# %%
import numpy as np, pandas as pd

def coherence_prune(X, genes, loadings, keep_thresh=0.3):
    """
    X:        [N, F] log-norm expression (same layer as your loadings)
    genes:    indices (or names) of the dimension's top-k genes
    loadings: standardized loadings for those genes, same order  [k]
    Returns the genes coherent with the program, plus their scores.
    """
    Xg = X[:, genes]                                  # [N, k]
    w  = loadings / (np.abs(loadings).sum() + 1e-9)   # wmean weights

    coh = np.zeros(len(genes))
    for i in range(len(genes)):
        # leave-one-out module score: weighted mean of the OTHER genes
        mask = np.ones(len(genes), bool); mask[i] = False
        m = Xg[:, mask] @ w[mask] / (np.abs(w[mask]).sum() + 1e-9)   # [N]
        xg = Xg[:, i]
        if xg.std() < 1e-9 or m.std() < 1e-9:
            coh[i] = 0.0
        else:
            coh[i] = np.corrcoef(xg, m)[0, 1]         # coherence with the rest
    keep = coh >= keep_thresh
    return np.asarray(genes)[keep], coh


# %%
import numpy as np
from scipy import sparse

s, comp = '40', 'local'

# --- X: [N, 88] log-norm expression, same layer as the loadings ---
X = adata.layers['log1p_norm']
X = np.asarray(X.todense()) if sparse.issparse(X) else np.asarray(X)

# --- loadings source for this seed+component: [88 genes, E dims] ---
S = np.asarray(adata.varm[f'{s}_{comp}_std_gene_loadings'])

# --- pick the dimension's top-k genes ---
e = dims_local[0]                                  # one informative dim index (from dim_importance)
K = 15
topk = np.argsort(-np.abs(S[:, e]))[:K]      # integer gene indices into X's columns

# --- the three function arguments ---
genes    = topk                              # gene indices  [K]
loadings = S[topk, e]                        # their loadings for dim e, same order  [K]
# X is X above

kept, coh = coherence_prune(X, genes, loadings, keep_thresh=-np.inf)  # keep all, just get scores
print(np.round(np.sort(coh), 3))
print('range', coh.min().round(3), coh.max().round(3), '| n<0:', (coh<0).sum())

# %%
gene_names[kept]

# %%
keep = coh >= np.quantile(coh, 0.25)  

# %%
gene_names[kept][keep]

# %%
import numpy as np


def coherence_prune(X, genes, loadings, keep_quantile=0.75):
    """
    Prune genes from a dimension's top-k set that are not coherent with the
    rest of the program (i.e. not stable with respect to the other genes).

    Coherence for gene i = sign(loading_i) * corr(x_i, m_{-i}), where m_{-i} is
    the leave-one-out weighted module score of the OTHER genes in the set.
    The sign term orients each gene by the direction its own loading predicts,
    so correctly anti-correlated negative-loading genes score high rather than
    being wrongly dropped.

    Parameters
    ----------
    X : np.ndarray [N, F]
        Log-norm expression (same layer used for the standardized loadings).
    genes : array-like [k]
        Integer column indices into X for this dimension's top-k genes.
    loadings : array-like [k]
        Standardized loadings of those genes on this dimension, same order.
    keep_quantile : float
        Keep genes whose coherence is >= this quantile of the coherence
        distribution. 0.75 keeps the upper quartile.

    Returns
    -------
    kept_genes : np.ndarray
        Subset of `genes` retained (upper-quartile coherence).
    coh : np.ndarray [k]
        Coherence score per input gene, aligned with `genes`.
    """
    genes = np.asarray(genes)
    loadings = np.asarray(loadings, dtype=float)
    Xg = X[:, genes]                                  # [N, k]
    w = loadings / (np.abs(loadings).sum() + 1e-9)    # signed wmean weights

    k = len(genes)
    coh = np.zeros(k)
    for i in range(k):
        mask = np.ones(k, bool)
        mask[i] = False
        # leave-one-out signed module score of the other genes
        denom = np.abs(w[mask]).sum() + 1e-9
        m = Xg[:, mask] @ w[mask] / denom             # [N]
        xg = Xg[:, i]
        if xg.std() < 1e-9 or m.std() < 1e-9:
            coh[i] = 0.0
        else:
            r = np.corrcoef(xg, m)[0, 1]
            coh[i] = np.sign(loadings[i]) * r          # orient by loading sign

    thresh = np.quantile(coh, keep_quantile)
    keep = coh >= thresh
    return genes[keep], coh


# %%
len(genes)

# %%
kept, coh = coherence_prune(X, genes, loadings)
for g, c in sorted(zip(adata.var_names[genes], coh), key=lambda t: t[1]):
    print(f"{c:+.3f}  {g}")

# %%
gene_names[kept]

# %%
