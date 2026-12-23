"""Shared machinery for the decoder-loading stability notebooks.

Every function here was originally defined inline in
``notebooks/legnini_23/4_a_decoder_stability.ipynb``. It now lives in one module so that the
CosMx counterpart (``notebooks/Cosmx/4_decoder_stability_cosmx.ipynb``) runs *the same code*
rather than a copy that drifts: the two notebooks are meant to be a like-for-like comparison
of how stable the gene loadings are across seeds, and that claim is only as good as the
selection code being identical on both sides.

Import it with the repo root on ``sys.path``::

    import sys; sys.path.insert(0, BASE_DIR_REPO)
    from src.decoder_stability import build_cfg, run_seed_inference, collect_gene_sets

Do NOT put ``InterScale_reproducibility/src`` itself on ``sys.path`` -- ``src/wandb.py`` would
then shadow the real ``wandb`` package. The repo root is the level to add.

Layout
------
config          :func:`build_cfg`, :func:`target_layer`
inference       :func:`per_gene_metrics`, :func:`run_seed_inference`
gene selection  :func:`collect_gene_sets`
comparison      :func:`plot_membership`, :func:`intersection_by_k`,
                :func:`plot_intersection_by_k`, :func:`tail_prob_by_k`,
                :func:`plot_tail_prob_by_k`, :func:`overlap_matrix`,
                :func:`local_global_split`
dim vs. gene    :func:`dim_embedding_adata`, :func:`dim_names`, :func:`parse_dim_names`,
                :func:`top_genes_per_dim`, :func:`plot_dim_gene_spatial`,
                :func:`plot_dim_top_genes_spatial`
dim as anchor   :func:`normalize_dim`, :func:`plot_dim_var_by_distance`
"""

from __future__ import annotations

import itertools
import os
from functools import reduce
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import interscale
from interscale.config.registry import resolve_config
from interscale.config.sweep import apply_sweep_config
from interscale.evaluation import calculate_dim_importance, gene_loadings, get_genes_dim
from interscale.tl.utils import set_full_reproducibility

import numpy as np
import pandas as pd
from scipy.sparse import issparse

import matplotlib.pyplot as plt
import seaborn as sns

# Re-exported so a notebook needs one import line, not two. `expected_intersection` is the
# closed-form null mean; `intersection_tail_probability` turns it into a p-value.
from src.utils import expected_intersection, intersection_tail_probability

__all__ = [
    "build_cfg",
    "target_layer",
    "per_gene_metrics",
    "run_seed_inference",
    "collect_gene_sets",
    "plot_membership",
    "intersection_by_k",
    "plot_intersection_by_k",
    "tail_prob_by_k",
    "plot_tail_prob_by_k",
    "overlap_matrix",
    "local_global_split",
    "dim_embedding_adata",
    "dim_names",
    "parse_dim_names",
    "top_genes_per_dim",
    "plot_dim_gene_spatial",
    "plot_dim_top_genes_spatial",
    "plot_dims_spatial",
    "plot_moran_auc_selected",
    "normalize_dim",
    "plot_dim_var_by_distance",
    "expected_intersection",
    "intersection_tail_probability",
    "GROUP_COLORS",
    "DOT_COVERAGE",
    "SPLITS",
]

# Matches figures/config.yml's local/global pair. Kept as a module constant because four
# different plots below colour the same two groups and they must agree.
GROUP_COLORS = {"local": "#EE9B00", "global": "#27828E"}

# Fraction of a spatial panel covered by dots when `plot_dim_top_genes_spatial` is left to
# choose the size. Calibrated on legnini23's slide4_B2-2 (1.8k cells on a 2.4 inch panel), where
# it reproduces the size=6 those panels were read at.
DOT_COVERAGE = 0.3

# 'all' first so a per-gene csv leads with the number over every cell; the three real splits
# follow so the test rows stay comparable to a sweep's `test_r2` / `test_pearson_corr`.
SPLITS = ["all", "train", "val", "test"]


# ------------------------------------------------------------------------------------------
# config
# ------------------------------------------------------------------------------------------


def build_cfg(
    dataset: str,
    task: str,
    registry_path: str | Path,
    seed: int,
    models_dir: str | Path,
    *,
    overrides: Mapping[str, Any] | None = None,
    sweep_overrides: Mapping[str, Any] | None = None,
    model_type: str = "CombinedModel",
):
    """Registry config for ``(dataset, task)`` pinned to one trial of a seed sweep.

    A seed sweep's yaml declares ``optim.seed``, ``model.save`` and whatever else it holds
    fixed. Reapplying those on top of the resolved pair reproduces the config each trial
    trained with; everything else comes from the registry, unchanged.

    ``optim.seed`` is not cosmetic: :func:`interscale.tl.utils.get_model_filename_prefix` puts
    it in the checkpoint name, which is what makes the seeds separable when ``load()`` picks
    the file. The same prefix carries ``dataset.name``, which the registry sets to
    ``<dataset>_genemask`` for a gene-masking arm -- so the two arms' checkpoints are
    distinguishable even before the directory split.

    Parameters
    ----------
    dataset, task
        A registered pair, e.g. ``("melton25", "node_reg_genemask")``.
    registry_path
        ``interscale/config_files/registry.yaml``.
    seed
        The trial's ``optim.seed``.
    models_dir
        The sweep's ``model.save``. A trailing separator is appended here because
        ``train/_training.py`` builds the checkpoint path by string concatenation.
    overrides
        Dotted keys written directly onto the config (``{"optim.n_epochs": 300}``). Use this
        for plain scalars a sweep pinned.
    sweep_overrides
        Dotted keys routed through :func:`interscale.config.sweep.apply_sweep_config` instead.
        Use this for a whole hyperparameter block that a *hyperparameter* sweep selected --
        it is the same code path the training run took, so component keys the model type lacks
        are dropped exactly as they were then, rather than raising here.
    model_type
        Only consulted by ``apply_sweep_config``, to decide which component keys to drop.

    Notes
    -----
    **The seed cannot be read off** ``run.config['optim']['seed']``. ``main_sweep.py`` calls
    ``wandb.init(config=cfg)`` *before* ``apply_sweep_config``, so the nested config wandb
    stored is the base config -- seed 44 for every run of the sweep, which is also why every
    run is named ``..._44_...``. Only the flattened ``run.config['optim.seed']`` (what
    ``sweep_df["seed"]`` reads) carries the trial's actual value.
    """
    cfg = resolve_config(dataset, task, registry_path=str(registry_path))

    if sweep_overrides:
        cfg, _ = apply_sweep_config(
            cfg,
            "hyperparmeter",  # sic -- misspelled in config/sweep.py::SWEEP_GOALS
            dict(sweep_overrides),
            model_type=model_type,
            sweep_params=list(sweep_overrides),
        )

    cfg.defrost()
    cfg.optim.seed = int(seed)
    cfg.model.save = str(models_dir).rstrip(os.sep) + os.sep
    for dotted, value in (overrides or {}).items():
        node, *rest = str(dotted).split(".")
        target = cfg[node]
        for part in rest[:-1]:
            target = target[part]
        target[rest[-1]] = value
    cfg.freeze()
    return cfg


def target_layer(adata, cfg) -> str:
    """Name of the layer holding what the decoders reconstruct, materialising it if needed.

    ``cfg.dataset.layer_key`` is the ground truth for this, but it is ``None`` on melton25 --
    that dataset keeps the reconstruction target in ``.X`` and raw counts in ``layers``, the
    opposite of legnini23. :func:`gene_loadings` and :func:`get_genes_dim` both take a layer
    *name* and raise on ``None``, so ``.X`` is exposed under an explicit key here instead of
    branching at every call site.
    """
    if cfg.dataset.layer_key:
        return cfg.dataset.layer_key
    if "_target" not in adata.layers:
        adata.layers["_target"] = adata.X.copy()
    return "_target"


# ------------------------------------------------------------------------------------------
# inference
# ------------------------------------------------------------------------------------------


def per_gene_metrics(y_true: np.ndarray, y_pred: np.ndarray, min_cells: int = 3) -> dict:
    """Per-gene reconstruction scores over the cells finite in both truth and prediction.

    ``get_model_output`` leaves a cell's prediction as NaN across *all* genes when it was never
    assigned to a graph, so the finite mask is taken per cell rather than per gene -- that keeps
    every gene scored on the same cells, which is what makes the rows comparable to each other.

    Beyond the four requested scores this returns offset-corrected R2 and the first two moments
    of truth and prediction, because raw R2 on this model is dominated by a systematic mean
    offset and by variance shrinkage: the raw number alone (and especially its mean over genes,
    which low-variance genes drive to -1e2) describes the miscalibration rather than the
    covariation structure the decoder loadings are read from.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    ok = np.isfinite(y_true).all(axis=1) & np.isfinite(y_pred).all(axis=1)
    t, p = y_true[ok], y_pred[ok]
    n_cells, n_genes = t.shape
    if n_cells < min_cells:
        raise ValueError(f"only {n_cells} cells are finite in both truth and prediction")

    resid = t - p
    t_mu, p_mu = t.mean(axis=0), p.mean(axis=0)
    t_c, p_c = t - t_mu, p - p_mu
    ss_tot = (t_c**2).sum(axis=0)

    # A gene that is constant over these cells has ss_tot == 0 (R2 undefined) or zero predicted
    # sd (r undefined); errstate keeps those from printing, and the NaNs below are deliberate.
    with np.errstate(invalid="ignore", divide="ignore"):
        r2 = 1.0 - (resid**2).sum(axis=0) / ss_tot
        # Same R2 after removing the constant offset between the two means.
        r2_offset_corrected = 1.0 - ((t_c - p_c) ** 2).sum(axis=0) / ss_tot
        pearson = (t_c * p_c).sum(axis=0) / np.sqrt(ss_tot * (p_c**2).sum(axis=0))
        # Uncentered, i.e. over the raw expression vectors -- the centered cosine IS Pearson, so
        # centering here would just duplicate the previous column.
        cosine_sim = (t * p).sum(axis=0) / (np.linalg.norm(t, axis=0) * np.linalg.norm(p, axis=0))

    constant = ss_tot == 0
    r2[constant] = np.nan
    r2_offset_corrected[constant] = np.nan

    return {
        "n_cells": np.full(n_genes, n_cells),
        "r2": r2,
        "mse": (resid**2).mean(axis=0),
        "pearson": pearson,
        "cosine_sim": cosine_sim,
        "r2_offset_corrected": r2_offset_corrected,
        "true_mean": t_mu,
        "true_std": t.std(axis=0),
        "pred_mean": p_mu,
        "pred_std": p.std(axis=0),
    }


def run_seed_inference(
    adata,
    seeds: Sequence[int],
    cfg_for,
    models_dir: str | Path | None,
    results_dir: str | Path,
    *,
    load_model=None,
    y_true: np.ndarray | None = None,
    layer_key: str | None = None,
    repro_seed: int | None = None,
    drop_attn: bool = True,
    verbose: bool = True,
):
    """Load every seed model, run inference, and score the reconstruction per gene.

    Returns ``(adata, models, local_emb, global_emb, performance)``. ``adata`` is returned
    because ``get_model_output`` may hand back a new object.

    Everything is keyed by seed and written with a ``f"{seed}_"`` prefix into ``adata``:
    ``obsm[f"{seed}_local_emb"]`` / ``obsm[f"{seed}_global_emb"]`` and
    ``layers[f"{seed}_y_pred_local"]`` / ``layers[f"{seed}_y_pred_global"]``. The prefix is
    what makes :func:`collect_gene_sets` able to revisit any seed afterwards -- with
    ``prefix=""`` every seed writes the same keys and only the last one survives the loop.

    Parameters
    ----------
    cfg_for
        ``seed -> cfg`` callable, normally ``functools.partial`` over :func:`build_cfg`.
    models_dir
        Directory holding the checkpoints, read by the default loader. Pass ``None`` together
        with ``load_model`` when the models do not come from a local directory.
    load_model
        ``(adata, cfg, seed) -> model`` callable, overriding the default
        ``CombinedModel.load(models_dir, ...)``. Use
        :func:`src.wandb.sweep_checkpoint_loader` to read the checkpoints out of the sweep's
        wandb artifacts instead of off disk -- which is the only route left once a run's
        ``model.save`` directory has been cleaned up. ``_setup_anndata`` and
        :func:`set_full_reproducibility` have already run when it is called, so a loader only
        has to produce the model.
    y_true
        Dense ground truth, ``(n_cells, n_genes)``. Computed from ``layer_key`` when omitted.
    layer_key
        Layer holding the reconstruction target; see :func:`target_layer`. Only used to derive
        ``y_true``, and only when that is not passed in.
    repro_seed
        Seed handed to :func:`set_full_reproducibility` before each load. ``None`` uses the
        model's own seed. Note the legnini notebook pinned this to 40 for every model, which
        is fine -- nothing stochastic happens between here and the forward pass -- but it must
        be *stated* rather than left to whichever value was last in scope.
    drop_attn
        Pop ``obsm["_attn_matrix"]`` after each seed. It is (n_cells x max_seq_len) float32 --
        ~750 MB on legnini23, ~2.5 GB on melton25 -- and unused by anything downstream here.
    """
    if load_model is None and models_dir is None:
        raise ValueError("pass either models_dir or a load_model callable")
    models_dir = Path(models_dir) if models_dir is not None else None
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    if y_true is None:
        if layer_key is None:
            raise ValueError("pass either y_true or layer_key")
        _t = adata.layers[layer_key]
        y_true = np.asarray(_t.todense() if issparse(_t) else _t, dtype=np.float64)

    models, local_emb, global_emb, performance = {}, {}, {}, {}

    for seed in seeds:
        cfg = cfg_for(seed)

        interscale.model.CombinedModel._setup_anndata(
            adata=adata,
            prediction_task=cfg.dataset.prediction_task,
            layer_key=cfg.dataset.layer_key,
            sample_key_list=cfg.dataset.sample_key,
            prediction_obs=cfg.dataset.prediction_obs,
            view_registry=False,
        )
        set_full_reproducibility(cfg.optim.seed if repro_seed is None else repro_seed)

        if load_model is not None:
            models[seed] = load_model(adata, cfg, seed)
        else:
            # model_name is left at None so the filename comes from cfg via
            # get_model_filename_prefix, i.e.
            # dual_<dataset>_regr_node_<seed>_GCN_self-attn-transformer_model.pt. load() is a
            # classmethod that builds the model itself; note it uses strict=False, so read the
            # missing/unexpected-key warnings it prints -- a silent mismatch is a garbage model,
            # which is exactly what happens if a hyperparameter block the sweep pinned (melton25's
            # n_embed=128) is not reapplied in build_cfg.
            models[seed] = interscale.model.CombinedModel.load(
                str(models_dir), adata, cfg, local_component=True, global_component=True
            )

        adata = models[seed].get_model_output(adata, prefix=f"{seed}")
        if drop_attn:
            adata.obsm.pop("_attn_matrix", None)

        local_emb[seed] = np.asarray(adata.obsm[f"{seed}_local_emb"], dtype=np.float32)
        global_emb[seed] = np.asarray(adata.obsm[f"{seed}_global_emb"], dtype=np.float32)

        decoders = {"local": f"{seed}_y_pred_local", "global": f"{seed}_y_pred_global"}
        y_pred = {d: np.asarray(adata.layers[k], dtype=np.float64) for d, k in decoders.items()}

        rows = []
        for split in SPLITS:
            cells = slice(None) if split == "all" else (adata.obs[cfg.dataset.split_key] == split).to_numpy()
            for decoder in decoders:
                rows.append(
                    pd.DataFrame(
                        {
                            "gene": adata.var_names,
                            "decoder": decoder,
                            "split": split,
                            **per_gene_metrics(y_true[cells], y_pred[decoder][cells]),
                        }
                    )
                )

        performance[seed] = pd.concat(rows, ignore_index=True)
        csv_path = results_dir / f"model_{seed}_performance.csv"
        performance[seed].to_csv(csv_path, index=False)
        del y_pred

        if verbose:
            # Medians, not means: a handful of low-variance genes drive mean R2 to -1e2 and
            # make it useless as a sanity check.
            test_median = (
                performance[seed]
                .query("split == 'test'")
                .groupby("decoder")[["r2", "mse", "pearson", "cosine_sim"]]
                .median()
            )
            print(
                f"\nseed {seed}: wrote {csv_path.name} ({len(performance[seed])} rows)\n"
                f"  per-gene medians on the test split:\n{test_median.to_string()}"
            )

    if verbose and seeds:
        s0 = seeds[0]
        print(f"\nembeddings: local {local_emb[s0].shape}, global {global_emb[s0].shape} per seed")
    return adata, models, local_emb, global_emb, performance


# ------------------------------------------------------------------------------------------
# gene selection
# ------------------------------------------------------------------------------------------


def collect_gene_sets(
    adata,
    models: Mapping[int, Any],
    seeds: Sequence[int],
    layer_key: str,
    n_embed: int | None = None,
    *,
    dims: str | Sequence[int] | None = "all",
    n_top: int = 3,
    rank_by: str = "loading_x_sd",
    min_frac: float = 0.0,
    enforce_specificity: bool = False,
    specificity_min: float = 1.5,
    cumulative_cutoff: float | None = None,
    spacing: int = 2,
    repro_seed: int = 40,
    allow_empty: bool = False,
    standardize_local_by: str = "local",
    plot: bool = True,
    figsize: tuple = (3.3, 5),
    verbose: bool = True,
):
    """Top-loading gene set per seed, for the local and the global decoder.

    Returns ``(df_local_list, df_global_list, dims_used)``, one DataFrame per seed in ``seeds``
    order indexed by gene -- exactly what :func:`plot_membership` and :func:`intersection_by_k`
    consume -- plus ``dims_used[which][seed]``, the dimensions each set was read off.

    Requires that :func:`run_seed_inference` has already written the ``f"{seed}_"``-prefixed
    embeddings into ``adata``: :func:`gene_loadings` reads the latent from ``adata``, not from
    the model, so the prefix is what lets this revisit a seed other than the last one inferred.

    Parameters
    ----------
    n_embed
        Latent width. Only needed when ``dims="all"``.
    dims
        ``"all"`` scores every one of the ``n_embed`` dimensions -- the legnini23 setting.
        ``None`` instead uses the dimension selection :func:`calculate_dim_importance` stored,
        which is what ``cumulative_cutoff`` is for. An explicit sequence pins the dimensions.

        **This choice dominates the size of the gene sets, and therefore every overlap
        statistic downstream.** At ``n_embed=128`` and ``n_top=3``, ``"all"`` can return up to
        384 genes out of a 979-gene panel -- 39% of it -- so seeds would agree largely because
        each set is nearly half the panel, and the published 25-gene list would be "recovered"
        almost by construction. The published CosMx figure reads its loadings off a handful of
        dimensions (7 local, 5 global), i.e. ``dims=None`` with a cumulative cutoff. Use that
        to compare against it, and always read the observed overlap against the matching
        ``expected_intersection``, which scales with the set sizes.
    cumulative_cutoff
        Fraction of cumulative dimension importance to keep. ``None`` keeps everything, which
        only makes sense together with ``dims="all"``.
    allow_empty
        With ``enforce_specificity=True``, :func:`get_genes_dim` *raises* "No genes passed
        specificity filter" when no dimension has any gene ``specificity_min`` times more
        specific to it than to the others -- the signature of noise loadings. By default that
        propagates, because on a model that is supposed to work it is a real error.

        Set it True for an arm that may legitimately have no program (melton25's gene-masking
        arm), and the offending ``(seed, component)`` yields an EMPTY DataFrame instead, named
        in a warning. Failures are handled per seed and per component on purpose: one seed
        raising must not discard the other four, which is what an all-or-nothing catch at the
        call site does -- it reports zeros everywhere and hides that some seeds did produce
        sets. Read the returned sizes, do not assume uniformity.

        This never fabricates genes. Lowering ``specificity_min`` until something comes back
        would return the top of a noise ranking in the same format as a real program, which is
        worse than an empty result.

    standardize_local_by
        Which embedding's per-dimension std standardizes the LOCAL loadings -- see the warning
        below. ``"local"`` (the default) is correct. ``"global"`` exists only to reproduce the
        published ``Gene_loadings_analysis.ipynb`` bit-for-bit, and is not a defensible
        analysis setting on its own.

    .. warning::
       ``local_latent_key`` is ``f"{seed}_local_emb"``, not ``_global_emb``.
       ``DualDecoderCombinedModule.predict_local`` decodes the LOCAL embedding through the
       local decoder, so standardizing those loadings by the global embedding's std rescales
       every local dimension by the wrong constant -- which changes the dimension ranking and
       therefore which genes get selected. The legnini notebook passed the global key on both
       sides; that is fixed here (and reachable again only through
       ``standardize_local_by="global"``), so its local gene sets will not reproduce
       cell-for-cell under the default.
    """
    if standardize_local_by not in ("local", "global"):
        raise ValueError(f'standardize_local_by must be "local" or "global", not {standardize_local_by!r}')
    if dims == "all":
        if n_embed is None:
            raise ValueError('dims="all" needs n_embed')
        dims_arg = list(range(int(n_embed)))
    else:
        dims_arg = None if dims is None else list(dims)
    if dims_arg is None and cumulative_cutoff is None and n_top is None:
        raise ValueError(
            "dims=None reads the stored dimension selection, so give calculate_dim_importance "
            "something to select with -- a cumulative_cutoff (the published CosMx figure used "
            "0.60) or an n_top."
        )

    df_local_list, df_global_list = [], []
    dims_used = {"local": {}, "global": {}}
    empty: list[tuple[int, str]] = []

    for seed in seeds:
        set_full_reproducibility(repro_seed)
        gene_loadings(
            adata,
            models[seed],
            local_latent_key=f"{seed}_{standardize_local_by}_emb",
            global_latent_key=f"{seed}_global_emb",
            local_varm_key=f"{seed}_local_std_gene_loadings",
            global_varm_key=f"{seed}_global_std_gene_loadings",
            layer_key=layer_key,
        )

        importance = {}
        for which in ("local", "global"):
            importance[which] = calculate_dim_importance(
                adata,
                which=which,
                prefix=seed,
                mode="full",
                use_ratio=True,
                cumulative_cutoff=cumulative_cutoff,
                spacing=spacing,
            )

        if plot:
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            for ax, which in zip(axes, ("local", "global")):
                interscale.pl.dim_importance_elbow(
                    importance[which],
                    title=f"seed {seed}: {which} dim importance elbow",
                    ax=ax,
                )
            plt.show()

        dfs = {}
        for which in ("local", "global"):
            if dims_arg is not None:
                dims_used[which][seed] = dims_arg
            else:
                # calculate_dim_importance returns dims_left=None when nothing selected, and
                # get_genes_dim(dims=None) would then silently fall back to every dimension --
                # the near-whole-panel selection this branch exists to avoid.
                left = importance[which]["dims_left"]
                if left is None:
                    raise ValueError(
                        f"no dimension selection stored for {which} (seed {seed}): "
                        f"cumulative_cutoff={cumulative_cutoff}, n_top={n_top}"
                    )
                dims_used[which][seed] = list(left)
            try:
                # get_genes_dim returns `df if not plot else (df, ax)`, so the shape of its
                # return depends on `plot`. Unpacking a 2-tuple unconditionally worked only
                # because every caller so far passed plot=True.
                res = get_genes_dim(
                    adata,
                    which=which,
                    dims=dims_arg,
                    prefix=seed,
                    n_top=n_top,
                    X_layer=layer_key,
                    min_frac=min_frac,
                    rank_by=rank_by,
                    enforce_specificity=enforce_specificity,
                    specificity_min=specificity_min,
                    plot=plot,
                    figsize=figsize,
                )
                dfs[which] = res[0] if isinstance(res, tuple) else res
            except ValueError as exc:
                if not (allow_empty and "specificity" in str(exc).lower()):
                    raise
                dfs[which] = pd.DataFrame(index=pd.Index([], name="gene"))
                empty.append((seed, which))
                print(f"  seed {seed} {which}: NO PROGRAM -- {exc}")

        df_local_list.append(dfs["local"])
        df_global_list.append(dfs["global"])
        if verbose:
            for which in ("local", "global"):
                d = dims_used[which][seed]
                print(
                    f"seed {seed} {which:6s}: {len(dfs[which]):3d} genes off "
                    f"{len(d)} dims {sorted(d)[:12]}{' ...' if len(d) > 12 else ''}"
                )

    if empty:
        print(
            f"\n{len(empty)} of {2 * len(seeds)} (seed, component) selections produced NO "
            f"program: {sorted(empty)}\nThose are empty sets, not zero-overlap results -- the "
            f"loadings carry no dimension-specific signal. Check the arm's own "
            f"val_concordance_corr before reading anything below."
        )
    return df_local_list, df_global_list, dims_used


# ------------------------------------------------------------------------------------------
# cross-seed comparison
# ------------------------------------------------------------------------------------------


def plot_membership(
    true_genes: Iterable[str],
    dfs: Sequence[pd.DataFrame],
    labels: Sequence | None = None,
    ax=None,
    truth_label: str = "truth",
    only_truth: bool = False,
):
    """Which seeds recovered which of the published genes.

    Rows are genes, columns are the published set followed by one column per seed. Genes are
    ordered by how many seeds recovered them, then by whether they are in the published set --
    so the top-left block is "reproducible AND published" and the bottom-right is seed noise.

    ``only_truth=True`` restricts the rows to the published genes, which is the recall view;
    the default keeps the union, which also shows what the model found that the paper did not.
    """
    truth = set(map(str, true_genes))
    sets = {(str(labels[i]) if labels is not None else str(i)): set(map(str, df.index)) for i, df in enumerate(dfs)}
    genes = set.union(truth, *sets.values())
    if only_truth:
        genes &= truth
    genes = sorted(genes, key=lambda g: (-sum(g in s for s in sets.values()), g not in truth, g))
    M = pd.DataFrame({s: [g in sets[s] for g in genes] for s in sets}, index=genes)
    M.insert(0, truth_label, [g in truth for g in genes])

    ax = sns.heatmap(
        M.astype(int),
        cmap="Greens",
        cbar=False,
        ax=ax,
        vmin=0,
        vmax=1,
        linewidths=0.4,
        linecolor="white",
    )
    ax.axvline(1, color="black", lw=2)
    runs = M.drop(columns=truth_label)
    n_missed = int((~runs.any(axis=1) & M[truth_label]).sum())
    scope = "true genes" if only_truth else "in the union"
    ax.set_title(
        f"{len(genes)} {scope}, {int(runs.all(axis=1).sum())} in all "
        f"{runs.shape[1]} seeds, {n_missed}/{len(truth)} true genes never recovered",
        fontsize=10,
    )
    ax.set_xlabel("seed")
    ax.tick_params(axis="y", labelsize=6)
    return M


def intersection_by_k(dfs: Sequence[pd.DataFrame], pool: int, ks=None) -> pd.DataFrame:
    """Observed and chance-expected intersection size over all k-subsets of the seed sets.

    For each k, every one of the ``C(n, k)`` subsets of seeds is intersected and the sizes are
    summarised. The comparison that matters is ``obs_mean`` against ``exp_mean``, not against
    zero: :func:`expected_intersection` is the size a random selection of the same set sizes
    from the same pool would already produce, and on an 88-gene panel with 25-gene sets that is
    not negligible at k=2.

    ``pool`` is the number of genes the selection could have drawn from -- the panel size when
    ``min_frac`` is 0, and the number of genes passing the filter otherwise. Getting it wrong
    moves only the dashed null, but it moves it a lot.

    Columns: ``k``, ``n_subsets``, ``obs_mean``, ``obs_sd``, ``obs_min``, ``obs_max``,
    ``exp_mean``, ``fold_mean``.
    """
    sets = [set(map(str, df.index)) for df in dfs]
    sizes = np.array([len(s) for s in sets], dtype=int)
    n = len(sets)
    ks = range(2, n + 1) if ks is None else ks

    rows = []
    for k in ks:
        obs, exp = [], []
        for c in combinations(range(n), k):
            obs.append(len(set.intersection(*(sets[i] for i in c))))
            exp.append(expected_intersection(sizes[list(c)], pool))
        obs = np.asarray(obs, dtype=float)
        exp = np.asarray(exp, dtype=float)
        rows.append(
            {
                "k": k,
                "n_subsets": len(obs),
                "obs_mean": obs.mean(),
                "obs_sd": obs.std(ddof=1) if len(obs) > 1 else 0.0,
                "obs_min": obs.min(),
                "obs_max": obs.max(),
                "exp_mean": exp.mean(),
                "fold_mean": float(obs.mean() / exp.mean()) if exp.mean() > 0 else np.inf,
            }
        )
    return pd.DataFrame(rows)


def plot_intersection_by_k(groups, pool, ax=None, log=False, colors=None):
    """Intersection size vs. number of seeds, observed against its random expectation.

    ``groups``: ``{"local": [df, ...], "global": [df, ...]}``.
    ``pool``: scalar, or ``{"local": P_local, "global": P_global}`` when the two components
    were filtered to different gene pools.
    """
    colors = GROUP_COLORS if colors is None else colors
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 4))

    out = {}
    for name, dfs in groups.items():
        P = pool if np.isscalar(pool) else pool[name]
        col = colors.get(name, "#666666") if isinstance(colors, dict) else colors[len(out)]
        t = intersection_by_k(dfs, P)
        out[name] = t

        lo = np.clip(t.obs_mean - t.obs_sd, 0, None)
        ax.plot(t.k, t.obs_mean, "-o", color=col, lw=2, ms=5, label=f"{name} observed", zorder=3)
        ax.fill_between(t.k, lo, t.obs_mean + t.obs_sd, color=col, alpha=0.2, lw=0, zorder=2)
        ax.plot(t.k, t.exp_mean, "--", color=col, lw=1.5, label=f"{name} expected (P={P})", zorder=3)

    ax.set_xticks(sorted({k for t in out.values() for k in t.k}))
    ax.set_xlabel("number of seeds in the intersection (k)")
    ax.set_ylabel("|∩| (genes)")
    ax.set_title(
        "Intersection size vs. number of seeds\n"
        "solid = observed (mean ± SD over subsets), dashed = random expectation",
        fontsize=9,
    )
    if log:
        ax.set_yscale("symlog", linthresh=0.1)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return pd.concat(out, names=["group"]).reset_index(level=0)


def tail_prob_by_k(dfs, pool, ks=None, alternative="greater", n_iter=20_000, seed=0):
    """Tail probability over all k-subsets of the seed sets, k = 2..n."""
    sets = [set(map(str, df.index)) for df in dfs]
    sizes = np.array([len(s) for s in sets], dtype=int)
    n = len(sets)
    ks = range(2, n + 1) if ks is None else ks

    rows = []
    for k in ks:
        recs = []
        for c in combinations(range(n), k):
            obs = len(set.intersection(*(sets[i] for i in c)))
            recs.append(
                intersection_tail_probability(
                    sizes[list(c)],
                    pool,
                    obs,
                    alternative=alternative,
                    n_iter=n_iter,
                    seed=seed,
                )
            )
        p = np.array([r["p_value"] for r in recs], float)
        fc = np.array([r["fold_change"] for r in recs], float)
        rows.append(
            {
                "k": k,
                "n_subsets": len(recs),
                "p_mean": p.mean(),
                "p_median": np.median(p),
                "p_sd": p.std(ddof=1) if len(p) > 1 else 0.0,
                "p_min": p.min(),
                "p_max": p.max(),
                "obs_mean": np.mean([r["observed"] for r in recs]),
                "exp_mean": np.mean([r["expected"] for r in recs]),
                "fold_mean": np.mean(fc[np.isfinite(fc)]) if np.isfinite(fc).any() else np.inf,
                "method": recs[0]["method"],
                "n_iter": recs[0]["n_iter"],
            }
        )
    return pd.DataFrame(rows)


def plot_tail_prob_by_k(
    groups, pool, ax=None, alpha=0.05, colors=None, alternative="greater", n_iter=20_000, seed=0, show_points=True
):
    """p-value of the observed intersection under random selection, vs. number of seeds."""
    colors = GROUP_COLORS if colors is None else colors
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 4))

    out, floors = {}, set()
    for name, dfs in groups.items():
        P = pool if np.isscalar(pool) else pool[name]
        col = colors.get(name, "#666666")
        t = tail_prob_by_k(dfs, P, alternative=alternative, n_iter=n_iter, seed=seed)
        out[name] = t
        floors.update(1 / (1 + r) for r in t.n_iter[t.method == "monte-carlo"])

        lo = np.clip(t.p_mean - t.p_sd, 1e-12, None)
        ax.plot(t.k, t.p_mean, "-o", color=col, lw=2, ms=5, label=f"{name} observed", zorder=3)
        ax.fill_between(t.k, lo, t.p_mean + t.p_sd, color=col, alpha=0.2, lw=0, zorder=2)
        if show_points:
            ax.scatter(
                np.repeat(t.k, 2),
                np.r_[t.p_min, t.p_max].reshape(2, -1).T.ravel(),
                color=col,
                s=10,
                marker="_",
                zorder=4,
            )

    ax.axhline(alpha, color="black", ls="--", lw=1.2, zorder=3, label=f"α = {alpha}")
    if floors:
        f = max(floors)
        ax.axhline(f, color="grey", ls=":", lw=1.0, zorder=3, label=f"MC floor (p < {f:.0e})")

    ax.set_yscale("log")
    ax.set_ylim(top=1.5)
    ax.set_xticks(sorted({k for t in out.values() for k in t.k}))
    ax.set_xlabel("number of seeds in the intersection (k)")
    ax.set_ylabel(f"p ({alternative}) under random selection")
    ax.set_title(
        "Tail probability vs. number of seeds\n" "solid = mean over k-subsets, band = ± SD, ticks = min/max", fontsize=9
    )
    ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return pd.concat(out, names=["group"]).reset_index(level=0)


def overlap_matrix(dfs: Sequence[pd.DataFrame], labels: Sequence | None = None):
    """Pairwise overlap counts between the seed gene sets; diagonal is each set's own size.

    Returns ``(overlap, common)`` -- the matrix, and the genes present in *every* seed.
    """
    names = [str(l) for l in labels] if labels is not None else [f"df{i}" for i in range(len(dfs))]
    idx = [set(map(str, df.index)) for df in dfs]
    overlap = pd.DataFrame(0, index=names, columns=names)
    for (i, a), (j, b) in itertools.combinations(enumerate(idx), 2):
        overlap.iloc[i, j] = overlap.iloc[j, i] = len(a & b)
    for i, a in enumerate(idx):
        overlap.iloc[i, i] = len(a)
    common = reduce(lambda a, b: a & b, idx) if idx else set()
    return overlap, common


def local_global_split(df_local: pd.DataFrame, df_global: pd.DataFrame) -> dict:
    """Genes selected by both decoders, and by only one of them, for a single seed."""
    local_genes, global_genes = pd.Index(df_local.index), pd.Index(df_global.index)
    return {
        "shared": global_genes.intersection(local_genes).tolist(),
        "unique_local": local_genes.difference(global_genes).tolist(),
        "unique_global": global_genes.difference(local_genes).tolist(),
    }


# ------------------------------------------------------------------------------------------
# dimension <-> gene, side by side in space
# ------------------------------------------------------------------------------------------


def dim_embedding_adata(
    adata,
    seed,
    *,
    components: Sequence[str] = ("local", "global"),
    spatial_key: str = "spatial",
    obs_keys: Sequence[str] | None = None,
):
    """An AnnData whose "genes" are the embedding dimensions, for the Moran scale analysis.

    ``interscale.tl.moran_scale`` ranks *features*, so comparing dimensions against genes on
    the same footing means handing it an AnnData whose columns are the latent dimensions.

    .. warning::
       The columns are named ``dim_{which}_{i}`` with **i the 0-based latent index** -- the
       same index ``collect_gene_sets`` reports in ``dims_used`` and the same index
       :func:`get_genes_dim` writes as a column label. Building the names with
       ``range(1, n_embed + 1)`` instead (what this notebook did inline) shifts every name by
       one, so ``dim_local_5`` then carries dimension 4's values while the gene set looked up
       for "dim 5" is dimension 5's -- a silent off-by-one between the Moran ranking and the
       loadings, and ``dim_*_0`` is missing from the object entirely.

    Parameters
    ----------
    adata
        Carries ``obsm[f"{seed}_{which}_emb"]`` for each component, i.e.
        :func:`run_seed_inference` has run.
    obs_keys
        Columns of ``adata.obs`` to carry over. ``None`` (default) copies all of them, which is
        what lets the result be subset by condition / sample afterwards.
    """
    import anndata as ad

    blocks, names, kinds = [], [], []
    for which in components:
        key = f"{seed}_{which}_emb"
        if key not in adata.obsm:
            raise KeyError(f"{key!r} not in adata.obsm -- run run_seed_inference for seed {seed} first")
        X = np.asarray(adata.obsm[key], dtype=float)
        blocks.append(X)
        names += [f"dim_{which}_{i}" for i in range(X.shape[1])]
        kinds += [which] * X.shape[1]

    obs = adata.obs.copy() if obs_keys is None else adata.obs[list(obs_keys)].copy()
    emb = ad.AnnData(X=np.hstack(blocks), obs=obs)
    emb.var_names = names
    emb.var["emb_type"] = kinds
    emb.obsm["spatial"] = np.asarray(adata.obsm[spatial_key]).copy()
    if "spatial" in adata.uns:
        emb.uns["spatial"] = adata.uns["spatial"]
    return emb


def dim_names(which: str, dims: Iterable[int]) -> list[str]:
    """``dims_used[which][seed]`` -> the feature names :func:`dim_embedding_adata` gives them."""
    return [f"dim_{which}_{int(d)}" for d in dims]


def parse_dim_names(names: Iterable[str]) -> list[tuple[str, int]]:
    """``["dim_local_3", ...]`` -> ``[("local", 3), ...]``, the form the plot below takes."""
    out = []
    for name in names:
        parts = str(name).split("_")
        if len(parts) != 3 or parts[0] != "dim" or parts[1] not in ("local", "global"):
            raise ValueError(f"{name!r} is not a dim_{{local,global}}_{{i}} name")
        out.append((parts[1], int(parts[2])))
    return out


def top_genes_per_dim(df: pd.DataFrame, dim: int, n_top: int = 3) -> pd.Series:
    """The ``n_top`` genes of one dimension, strongest |score| first, signs kept.

    ``df`` is one seed's frame from :func:`collect_gene_sets` (gene x dim, signed scores,
    columns labelled ``str(dim)``). Its index is the *union* over the selected dimensions, so
    ranking a single column reproduces exactly the per-dimension top-n that
    :func:`get_genes_dim` selected -- provided ``n_top`` here is no larger than the ``n_top``
    that built the frame. Ask for more and you get the next genes in that column's ranking,
    which were selected for some *other* dimension.
    """
    col = str(int(dim))
    if col not in df.columns:
        raise KeyError(
            f"dim {col} is not a column of the gene-set frame (columns {list(df.columns)}). "
            "Re-run collect_gene_sets with dims that include it."
        )
    s = df[col].dropna()
    s = s.loc[s.abs().sort_values(ascending=False, kind="stable").index]
    return s.iloc[:n_top]


def _color_limits(values, *, center: bool, pct: float):
    """``(vmin, vmax, order)`` for one panel: outliers clipped, strongest cells drawn last.

    One copy of the rule, because :func:`_spatial_panel` and
    :func:`plot_dim_top_genes_spatial` draw the same two quantities through different backends
    and a panel pair is only comparable while both clip identically.
    """
    v = np.asarray(values, dtype=float).ravel()
    finite = v[np.isfinite(v)]
    if finite.size == 0:
        raise ValueError("nothing finite to plot")

    if center:
        # Signed quantity (an embedding dimension): symmetric limits, so the colour zero is the
        # value zero and the two signs are comparable.
        hi = float(np.nanpercentile(np.abs(finite), pct)) or float(np.abs(finite).max())
        vmin, vmax = -hi, hi
        order = np.argsort(np.abs(v), kind="stable")  # strongest cells drawn last, not hidden
    else:
        vmin = 0.0 if finite.min() >= 0 else float(np.nanpercentile(finite, 100 - pct))
        vmax = float(np.nanpercentile(finite, pct))
        order = np.argsort(v, kind="stable")
    if not np.isfinite(vmax) or vmax <= vmin:
        vmax = vmin + 1e-9
    return vmin, vmax, order


def _spatial_panel(ax, coords, values, *, cmap, center, pct, size, cbar):
    """One spatial scatter, oriented like ``sq.pl.spatial_scatter(shape=None)``."""
    v = np.asarray(values, dtype=float).ravel()
    vmin, vmax, order = _color_limits(v, center=center, pct=pct)

    sc = ax.scatter(
        coords[order, 0],
        coords[order, 1],
        c=v[order],
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        s=size,
        linewidths=0,
        rasterized=True,
    )
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.invert_yaxis()
    if cbar:
        cb = ax.figure.colorbar(sc, ax=ax, fraction=0.045, pad=0.01, aspect=22)
        cb.set_ticks([vmin, vmax])
        cb.ax.set_yticklabels([f"{vmin:.1f}", f"{vmax:.1f}"], fontsize=6)
        cb.outline.set_visible(False)
    return sc


def plot_dim_gene_spatial(
    adata,
    panels,
    dfs: Mapping[str, pd.DataFrame],
    seed,
    *,
    n_genes: int = 3,
    layer_key: str = "log1p_norm",
    sample: str | None = None,
    sample_key: str = "sample",
    spatial_key: str = "spatial",
    stats: pd.DataFrame | None = None,
    dim_cmap: str = "RdBu_r",
    gene_cmap: str = "viridis",
    pct: float = 99.0,
    size: float = 3.0,
    panel_size: float = 2.1,
    cbar: bool = True,
    title: str | None = None,
    caption: bool = True,
    save=None,
):
    """Each dimension's spatial pattern beside the spatial pattern of its top-loading genes.

    One row per dimension: the leftmost panel colours every cell by that latent dimension, the
    ``n_genes`` panels to its right colour the same cells by the genes
    :func:`collect_gene_sets` put at the top of that dimension's loadings. The point is the
    eyeball comparison -- a dimension the Moran analysis calls *global* should look smoother
    than its genes if the model is smoothing, and should look like them if it is not -- so each
    gene panel also carries the Pearson r between the gene and the dimension over the cells
    plotted. The r is the number the picture is a sanity check on; read them together.

    Parameters
    ----------
    panels
        Rows, in order, as ``("local", 3)`` pairs or as ``dim_local_3`` names (see
        :func:`parse_dim_names`) -- e.g. the output of ``interscale.pl.top_local_global``.
    dfs
        ``{"local": df_local, "global": df_global}`` for **this** seed, from
        :func:`collect_gene_sets`.
    seed
        Picks the embeddings, ``adata.obsm[f"{seed}_{which}_emb"]``. Must be the seed the
        frames in ``dfs`` were built from, or the genes belong to a different model's
        dimensions than the ones drawn.
    sample
        One slide, as a value of ``adata.obs[sample_key]``. ``None`` plots every cell in
        ``adata``, which overlays all slides on one pair of axes -- rarely what you want.
    stats
        ``adata.uns["moran_scale"]["stats"]`` (any frame with a ``feature`` column). The row
        label then carries the dimension's ``local_index`` and its mean Moran's I over the
        scales (``auc_norm``), which is what makes the figure readable next to the Moran
        curves. The features there are named ``dim_{which}_{i}``, i.e. the object
        :func:`dim_embedding_adata` builds; a dimension not found is simply left unlabelled.
    pct
        Percentile for the colour limits, as a guard against single-cell outliers flattening a
        panel. Gene panels are clipped at ``[0, p{pct}]``, dimension panels at
        ``[-p{pct}(|z|), +p{pct}(|z|)]``.

    Returns
    -------
    ``(fig, table)``, where ``table`` has one row per drawn gene with its loading score and its
    correlation with the dimension.
    """
    rows = parse_dim_names(panels) if all(isinstance(p, str) for p in panels) else [(str(w), int(d)) for w, d in panels]
    if not rows:
        raise ValueError("no panels to plot")
    missing = {w for w, _ in rows} - set(dfs)
    if missing:
        raise KeyError(f"dfs has no frame for {sorted(missing)} (keys {sorted(dfs)})")

    view = adata if sample is None else adata[adata.obs[sample_key].astype(str) == str(sample)]
    if view.n_obs == 0:
        raise ValueError(f"no cells with {sample_key} == {sample!r}")
    coords = np.asarray(view.obsm[spatial_key], dtype=float)[:, :2]

    X = view.layers[layer_key] if layer_key is not None else view.X
    # The same layer over EVERY cell, for the gene SD that turns `loading` back into a
    # standardized loading. `view` is one slide; the loadings were not fitted on one slide.
    X_all = adata.layers[layer_key] if layer_key is not None else adata.X
    stats_idx = None if stats is None else stats.set_index("feature")

    n_cols = 1 + n_genes
    fig, axes = plt.subplots(
        len(rows),
        n_cols,
        figsize=(n_cols * panel_size * (1.18 if cbar else 1.0), len(rows) * panel_size),
        squeeze=False,
    )

    records = []
    for r, (which, dim) in enumerate(rows):
        emb_key = f"{seed}_{which}_emb"
        if emb_key not in view.obsm:
            raise KeyError(f"{emb_key!r} not in adata.obsm")
        Z = np.asarray(view.obsm[emb_key], dtype=float)
        if dim >= Z.shape[1]:
            raise IndexError(f"dim {dim} out of range for {emb_key} with {Z.shape[1]} dimensions")
        z = Z[:, dim]

        ax = axes[r, 0]
        _spatial_panel(ax, coords, z, cmap=dim_cmap, center=True, pct=pct, size=size, cbar=cbar)
        ax.set_title(f"{which} dim {dim}", fontsize=9, color=GROUP_COLORS.get(which, "black"))

        label = f"{which}\ndim {dim}"
        if stats_idx is not None:
            name = f"dim_{which}_{dim}"
            if name in stats_idx.index:
                row = stats_idx.loc[name]
                # auc_norm, not auc: the AUC divided by the integration range, i.e. the mean
                # Moran's I over the scales. That is the quantity comparable between features,
                # which is the whole point of putting a dimension next to its genes. `auc` is
                # only the fallback for a stats frame that predates it.
                mean_I = row["auc_norm"] if "auc_norm" in row else row["auc"]
                label += f"\nlocal idx {row['local_index']:+.3f}\nmean Moran I {mean_I:.3f}"
        ax.text(-0.06, 0.5, label, transform=ax.transAxes, ha="right", va="center", fontsize=7)

        top = top_genes_per_dim(dfs[which], dim, n_genes)
        for c in range(n_genes):
            axg = axes[r, c + 1]
            if c >= len(top):
                axg.set_axis_off()
                continue
            gene, score = top.index[c], float(top.iloc[c])
            if gene not in view.var_names:
                raise KeyError(f"gene {gene!r} from the {which} gene set is not in adata.var_names")
            col = view.var_names.get_loc(gene)
            x = X[:, col]
            x = np.asarray(x.todense() if issparse(x) else x, dtype=float).ravel()
            x_full = X_all[:, col]
            x_full = np.asarray(x_full.todense() if issparse(x_full) else x_full, dtype=float).ravel()

            ok = np.isfinite(x) & np.isfinite(z)
            r_pearson = (
                float(np.corrcoef(x[ok], z[ok])[0, 1])
                if ok.sum() > 2 and x[ok].std() > 0 and z[ok].std() > 0
                else np.nan
            )
            _spatial_panel(axg, coords, x, cmap=gene_cmap, center=False, pct=pct, size=size, cbar=cbar)
            # Two independent numbers, NOT an expression. The separator used to be a middle
            # dot, which reads as multiplication -- "load -0.18 * r +0.19" is how it was first
            # read back. A pipe cannot be mistaken for an operator.
            axg.set_title(f"{gene}\nload {score:+.2f}  |  r {r_pearson:+.2f}", fontsize=8)
            # `loading` is in expression units and `pearson_r` is dimensionless, so the two
            # cannot be compared as printed. Dividing the loading by the gene's SD undoes the
            # `loading_x_sd` weighting and returns the STANDARDIZED loading -- SDs of the gene
            # per SD of the dimension, which is the same currency as r. Read those two
            # side by side: equal size and opposite sign is a partial-vs-marginal conflict,
            # not a rounding artefact. The SD is taken over all of `adata`, the cells the
            # loadings were fitted on, not over the slide drawn.
            sd_gene = float(np.nanstd(x_full, ddof=1)) if x_full.size > 1 else np.nan
            records.append(
                {
                    "which": which,
                    "dim": dim,
                    "rank": c + 1,
                    "gene": gene,
                    "loading": score,
                    "pearson_r": r_pearson,
                    "gene_sd": sd_gene,
                    "loading_std": score / sd_gene if sd_gene and np.isfinite(sd_gene) else np.nan,
                }
            )

    head = title or (
        f"seed {seed}: embedding dimension vs. its top-{n_genes} genes"
        + (f" -- slide {sample}" if sample is not None else "")
    )
    fig.suptitle(head, fontsize=10)
    # Four numbers appear on this figure and not one of them is self-explanatory, so say what
    # they are on the figure itself rather than in a notebook cell nobody exports.
    if caption:
        fig.text(
            0.5,
            0.004,
            "load = W[gene, dim] x SD(dim): change in the gene's PREDICTED log1p_norm expression per 1 SD of the "
            "dimension, from this decoder alone (a partial effect -- other dimensions also write to the gene).\n"
            "r = Pearson correlation between the gene's MEASURED expression and the dimension, over the cells "
            "drawn here. local idx = slope_local - slope_global of the Moran curve (>0 local, <0 tissue-scale); "
            "mean Moran I = its mean over k.",
            ha="center",
            va="bottom",
            fontsize=6.5,
            color="#52514e",
            linespacing=1.5,
        )
    fig.tight_layout(rect=(0.02, 0.035 if caption else 0, 1, 0.97))
    if save is not None:
        fig.savefig(save, bbox_inches="tight", dpi=300)
    return fig, pd.DataFrame(records)


def plot_dim_top_genes_spatial(
    adata,
    dim: int,
    genes,
    *,
    which: str = "local",
    prefix: str | int = "",
    emb_key: str | None = None,
    n_genes: int = 3,
    layer_key: str | None = None,
    sample=None,
    sample_key: str = "sample",
    spatial_key: str = "spatial",
    style=None,
    dim_cmap=None,
    gene_cmap=None,
    pct: float = 99.0,
    size: float | None = None,
    panel_size: float = 2.4,
    sort_by_value: bool = True,
    frameon: bool = False,
    title: str | None = None,
    save=None,
    **scatter_kwargs,
):
    """One embedding dimension on a slide, beside the same slide coloured by its top genes.

    Draws a single row with :func:`squidpy.pl.spatial_scatter`: the leftmost panel colours every
    cell by ``obsm[emb_key][:, dim]``, and each panel to its right colours the same cells by one
    gene's expression. Use it to read a dimension against the genes the decoder writes through
    it -- the panels share the cells and the layout, so a dimension that is smoother than its
    genes is visible directly, and each gene panel also carries the Pearson r between that gene
    and the dimension over the cells drawn.

    This is the squidpy-drawn, single-dimension counterpart of :func:`plot_dim_gene_spatial`,
    which stacks several dimensions as rows of its own matplotlib scatters. Pick this one when
    the panel has to match the other squidpy figures in the paper; pick that one for a
    multi-dimension overview.

    Parameters
    ----------
    adata
        Carries ``obsm[emb_key]``, ``obsm[spatial_key]`` and, when ``layer_key`` is given,
        ``layers[layer_key]``.
    dim
        The latent dimension, **0-based** -- the same index :func:`collect_gene_sets` reports in
        ``dims_used`` and :func:`dim_embedding_adata` writes into ``dim_{which}_{i}``.
    genes
        The genes to draw beside the dimension, in one of three forms:

        * a ``DataFrame`` -- one seed's frame from :func:`collect_gene_sets` (gene x dim, signed
          scores). Its ``n_genes`` strongest entries for this dimension are selected here, via
          :func:`top_genes_per_dim`, and their loadings are printed on the panels.
        * a ``Series`` -- gene to loading, e.g. ``top_genes_per_dim(df, dim, n)`` computed
          earlier. Drawn in the order given, loadings printed.
        * any sequence of gene names -- drawn in the order given, with no loadings to print.

        A frame or a Series is what keeps this function from re-running the loading analysis:
        pass the one you already have. ``n_genes`` applies **only** to the frame, because that
        is the only form where the ranking happens here; an explicit Series or list is drawn in
        full, so a list of twelve genes gives twelve panels.
    which
        ``"local"`` or ``"global"``. Picks the decoder, and with it the default ``emb_key``.
    prefix
        What :func:`run_seed_inference` prefixed the embeddings with, normally the seed:
        ``obsm[f"{prefix}_{which}_emb"]``. The default ``""`` reproduces interscale's own
        unprefixed key, ``"_local_emb"``.
    emb_key
        Names the ``obsm`` key outright, overriding ``prefix`` and ``which``. The panel title
        still says ``which``.
    layer_key
        Layer holding the expression the gene panels draw, e.g. ``"log1p_norm"``. ``None`` uses
        ``.X``. Pass the layer the loadings were fitted on, or the colours and the printed
        loading describe different quantities.
    sample
        One slide, as a value of ``adata.obs[sample_key]``. The cells are subset to it and it is
        handed to squidpy as ``library_id``, so an image-backed dataset lands on the right
        slide. ``None`` draws every cell in ``adata``, which overlays all slides on one pair of
        axes -- rarely what you want.
    style
        A :class:`~src.figure_style.FigureStyle` (``cfg.style``). Supplies the colormaps, so the
        panel matches the rest of the figures: ``style.loadings_cmap`` for the dimension, the
        same map the gene x dim loading heatmap uses, and ``style.continuous_cmap`` for the
        genes. ``dim_cmap`` / ``gene_cmap`` override it.
    pct
        Percentile for the colour limits, as a guard against single-cell outliers flattening a
        panel. The dimension is clipped symmetrically at ``[-p{pct}(|z|), +p{pct}(|z|)]`` so the
        colour zero is the value zero; each gene at ``[0, p{pct}]``. Limits are computed over
        the cells drawn, i.e. over the one slide.
    panel_size
        Height of one panel in inches. The width follows the slide's own aspect ratio, so the
        row stays tight around a tissue that is not square.
    size
        Dot area in points squared. ``None`` fills ``DOT_COVERAGE`` of the panel with dots, so
        the cells of a sparse slide and a dense one come out the same visual weight. This
        replaces squidpy's own default, which is ``120000 / n_obs`` of the object handed to it
        -- one slide here, so that rule gives dots far larger than the same dataset drawn
        whole.
    sort_by_value
        Draw the strongest cells last, per panel, so they are not hidden under the weak ones.
        Set False to keep ``adata``'s own cell order.
    save
        Path for the PNG. Written with ``bbox_inches="tight"`` and **no** ``dpi=``: the figure
        config already set ``savefig.dpi``, and passing it here is how two panels of one figure
        end up at different resolutions.
    scatter_kwargs
        Passed to :func:`squidpy.pl.spatial_scatter` for every panel, e.g. ``alpha``,
        ``colorbar``, ``img=True`` for an image-backed slide.

    Returns
    -------
    ``(fig, table)``, where ``table`` has one row per drawn gene with its loading (NaN when
    ``genes`` was a plain list) and its correlation with the dimension over the cells drawn.
    """
    import squidpy as sq

    which = str(which)
    if which not in ("local", "global"):
        raise ValueError(f"which must be 'local' or 'global', got {which!r}")

    key = emb_key if emb_key is not None else f"{prefix}_{which}_emb"
    if key not in adata.obsm:
        raise KeyError(
            f"{key!r} is not in adata.obsm, which has {sorted(adata.obsm)}. The embeddings are written as "
            f"obsm[f'{{prefix}}_{which}_emb'], so pass the prefix the inference used -- the seed, normally -- "
            "or name the key outright with emb_key."
        )
    Z = np.asarray(adata.obsm[key], dtype=float)
    dim = int(dim)
    if not 0 <= dim < Z.shape[1]:
        raise IndexError(f"dim {dim} is out of range for obsm[{key!r}], which has {Z.shape[1]} dimensions")

    # The three accepted forms of `genes`. Only the frame is ranked here; a Series or a list is
    # a decision the caller already made, and silently cutting it to `n_genes` would hide that.
    if isinstance(genes, pd.DataFrame):
        top = top_genes_per_dim(genes, dim, n_genes)
    elif isinstance(genes, pd.Series):
        top = genes.astype(float)
    else:
        top = pd.Series(np.nan, index=pd.Index([str(g) for g in genes]), dtype=float)
    if top.empty:
        raise ValueError(f"no genes to draw for {which} dim {dim}")
    missing = [g for g in top.index if g not in adata.var_names]
    if missing:
        raise KeyError(f"not in adata.var_names: {missing}")

    if sample is None:
        cells = np.ones(adata.n_obs, dtype=bool)
    else:
        if sample_key not in adata.obs:
            raise KeyError(f"no obs column {sample_key!r}; adata.obs has {list(adata.obs.columns)}")
        cells = (adata.obs[sample_key].astype(str) == str(sample)).to_numpy()
        if not cells.any():
            seen = sorted(adata.obs[sample_key].astype(str).unique())[:8]
            raise ValueError(f"no cells with {sample_key} == {sample!r}; that column holds e.g. {seen}")

    # One small object carrying both quantities squidpy colours by: the genes stay in `var`, the
    # dimension goes into `obs`, because `color=` reads a var name or an obs column and nothing
    # else. It is a copy, so `adata` is never touched.
    dim_col = f"dim_{which}_{dim}"  # the name dim_embedding_adata gives the same quantity
    sub = adata[cells, list(top.index)].copy()
    sub.obs[dim_col] = Z[cells, dim]
    z = sub.obs[dim_col].to_numpy(dtype=float)

    X = sub.layers[layer_key] if layer_key is not None else sub.X
    X = np.asarray(X.todense() if issparse(X) else X, dtype=float)

    if dim_cmap is None:
        # The loadings map, not the general divergent one: the dimension is read against the
        # gene x dim loading heatmap built from it, and two divergent maps for the same signed
        # quantity invite the reader to look for a difference that is not there. rcParams
        # carries a continuous colormap (`image.cmap`) but no divergent entry, so without a
        # FigureStyle this falls back to a literal.
        dim_cmap = style.loadings_cmap if style is not None else "BrBG_r"
    if gene_cmap is None:
        gene_cmap = style.continuous_cmap if style is not None else plt.rcParams["image.cmap"]

    # Panel width follows the SLIDE's own aspect ratio. squidpy draws spatial panels with an
    # equal data aspect, so a square panel around a wide tissue is mostly whitespace and the
    # colorbar ends up stranded far from the cells it labels.
    span = np.ptp(np.asarray(sub.obsm[spatial_key], dtype=float)[:, :2], axis=0)
    aspect = float(np.clip(span[0] / span[1], 0.35, 3.0)) if span[1] > 0 else 1.0
    n_cols = 1 + len(top)
    fig, axes = plt.subplots(
        1,
        n_cols,
        # + room for one colorbar per panel, and for the panel titles and the suptitle above.
        figsize=(n_cols * (panel_size * aspect + 0.6), panel_size + 0.9),
        squeeze=False,
        layout="constrained",
    )
    axes = axes[0]

    if size is None:
        # squidpy's own default is `120000 / n_obs` of the object it is handed, and this
        # function hands it ONE slide. A 1.8k-cell slide out of a 44k-cell dataset therefore
        # gets dots 25x the area the full object would, which is why an unset `size` comes out
        # looking enormous. Size the dots off the panel instead: every cell gets the same share
        # of the panel area whatever the slide holds, so two slides are comparable.
        panel_pts2 = (panel_size * aspect * 72) * (panel_size * 72)
        size = float(np.clip(DOT_COVERAGE * panel_pts2 / sub.n_obs, 1.0, 60.0))

    common = {"shape": None, "img": False, "spatial_key": spatial_key, "size": size, "frameon": frameon}
    if sample is not None:
        # `sub` is already one slide; library_key/library_id additionally anchor an image-backed
        # dataset to the right entry of uns[spatial_key]. The value comes out of obs rather than
        # from `sample`, so an integer slide id is not compared against its own string spelling.
        if not isinstance(sub.obs[sample_key].dtype, pd.CategoricalDtype):
            sub.obs[sample_key] = sub.obs[sample_key].astype("category")
        common["library_key"] = sample_key
        common["library_id"] = sub.obs[sample_key].iloc[0]
    common.update(scatter_kwargs)

    vmin, vmax, order = _color_limits(z, center=True, pct=pct)
    sq.pl.spatial_scatter(
        sub[order] if sort_by_value else sub,
        color=dim_col,
        cmap=dim_cmap,
        vmin=vmin,
        vmax=vmax,
        ax=axes[0],
        fig=fig,
        title=f"{which} dim {dim}",
        **common,
    )

    records = []
    for c, gene in enumerate(top.index):
        x = X[:, c]
        ok = np.isfinite(x) & np.isfinite(z)
        r_pearson = (
            float(np.corrcoef(x[ok], z[ok])[0, 1]) if ok.sum() > 2 and x[ok].std() > 0 and z[ok].std() > 0 else np.nan
        )
        score = float(top.iloc[c])
        # Two independent numbers, NOT an expression: a middle dot between them reads as
        # multiplication. `load` is absent when the caller passed bare gene names.
        head = f"{gene}\nr {r_pearson:+.2f}"
        if np.isfinite(score):
            head = f"{gene}\nload {score:+.2f}  |  r {r_pearson:+.2f}"
        vmin_g, vmax_g, order_g = _color_limits(x, center=False, pct=pct)
        sq.pl.spatial_scatter(
            sub[order_g] if sort_by_value else sub,
            color=gene,
            layer=layer_key,
            cmap=gene_cmap,
            vmin=vmin_g,
            vmax=vmax_g,
            ax=axes[c + 1],
            fig=fig,
            title=head,
            **common,
        )
        records.append(
            {
                "which": which,
                "dim": dim,
                "rank": c + 1,
                "gene": gene,
                "loading": score,
                "pearson_r": r_pearson,
                "sample": sample,
                "n_cells": int(sub.n_obs),
            }
        )

    for ax in axes:
        ax.set_xlabel("")
        ax.set_ylabel("")
        if not frameon:
            ax.set_axis_off()

    suptitle = title or (
        f"{which} dim {dim} and its top {len(top)} genes" + (f" -- slide {sample}" if sample is not None else "")
    )
    fig.suptitle(suptitle)
    if save is not None:
        # No dpi= -- figures/config.yml already set savefig.dpi through FigureStyle.
        fig.savefig(save, bbox_inches="tight")
    return fig, pd.DataFrame(records)


def plot_dims_spatial(
    emb,
    dims: Sequence[str],
    *,
    sample,
    sample_key: str,
    style=None,
    stats: pd.DataFrame | None = None,
    ncols: int = 5,
    pct: float = 99.0,
    size: float | None = None,
    panel_size: float = 2.1,
    title: str | None = None,
):
    """Several embedding dimensions on one slide, one panel each, in a grid.

    Parameters
    ----------
    emb
        The object :func:`dim_embedding_adata` builds: one column per dimension, named
        ``dim_{which}_{i}``, and ``obsm["spatial"]``.
    dims
        Column names of ``emb`` to draw, in order, e.g. the output of
        ``interscale.pl.top_local_global``.
    sample
        One slide, as a value of ``emb.obs[sample_key]``.
    style
        A :class:`~src.figure_style.FigureStyle`. Supplies ``loadings_cmap``, the map the
        single-dimension panels of :func:`plot_dim_top_genes_spatial` use.
    stats
        ``emb.uns["moran_scale"]["stats"]``. When given, each panel title carries the
        dimension's ``local_index``.
    pct
        Percentile for the symmetric colour limits, per panel, over the cells of this slide.
    size
        Dot area in points squared. ``None`` fills ``DOT_COVERAGE`` of each panel with dots.

    Returns
    -------
    The figure.
    """
    dims = [str(d) for d in dims]
    if not dims:
        raise ValueError("no dimensions to draw")
    missing = [d for d in dims if d not in emb.var_names]
    if missing:
        raise KeyError(f"not in emb.var_names: {missing}")
    cells = (emb.obs[sample_key].astype(str) == str(sample)).to_numpy()
    if not cells.any():
        seen = sorted(emb.obs[sample_key].astype(str).unique())[:8]
        raise ValueError(f"no cells with {sample_key} == {sample!r}; that column holds e.g. {seen}")

    sub = emb[cells, dims]
    X = sub.X.toarray() if issparse(sub.X) else np.asarray(sub.X, dtype=float)
    coords = np.asarray(sub.obsm["spatial"], dtype=float)[:, :2]
    local_index = None if stats is None else stats.set_index("feature")["local_index"]
    cmap = style.loadings_cmap if style is not None else "BrBG_r"

    # Panel width follows the slide's aspect ratio, as in plot_dim_top_genes_spatial.
    span = np.ptp(coords, axis=0)
    aspect = float(np.clip(span[0] / span[1], 0.35, 3.0)) if span[1] > 0 else 1.0
    if size is None:
        panel_pts2 = (panel_size * aspect * 72) * (panel_size * 72)
        size = float(np.clip(DOT_COVERAGE * panel_pts2 / sub.n_obs, 1.0, 60.0))

    ncols = min(ncols, len(dims))
    nrows = int(np.ceil(len(dims) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(ncols * (panel_size * aspect + 0.5), nrows * (panel_size + 0.4) + 0.4),
        squeeze=False,
        layout="constrained",
    )
    for ax, d, values in zip(axes.flat, dims, X.T):
        _spatial_panel(ax, coords, values, cmap=cmap, center=True, pct=pct, size=size, cbar=True)
        which, i = parse_dim_names([d])[0]
        head = f"{which} dim {i}"
        if local_index is not None and d in local_index.index:
            head += f"\nlocal index {local_index[d]:+.3f}"
        ax.set_title(head)
    for ax in axes.flat[len(dims) :]:
        ax.set_axis_off()
    if title is not None:
        fig.suptitle(title)
    return fig


def plot_moran_auc_selected(
    stats: pd.DataFrame,
    dims: Sequence[str],
    *,
    top_local: Sequence[str],
    top_global: Sequence[str],
    colors: Mapping[str, str],
    other_color: str | None = None,
    title: str | None = "AUC of Moran's I curves",
):
    """Moran AUC bars for a chosen set of dimensions, coloured by a ranking made elsewhere.

    ``interscale.pl.moran_auc(features=...)`` ranks the local index *within* the features it
    shows. This plot instead takes ``top_local`` / ``top_global`` as given -- e.g. ranked over
    all dimensions -- so a dimension is coloured here exactly when it is coloured in the
    all-dimension AUC plot. Every other bar is grey.

    Parameters
    ----------
    stats
        ``emb.uns["moran_scale"]["stats"]``, with ``feature`` and ``auc`` columns.
    dims
        The bars, as ``dim_{which}_{i}`` names. Sorted by AUC, highest first.
    top_local, top_global
        The dimensions to colour as local / global.
    colors
        ``{"local": ..., "global": ...}``, e.g. ``style.palette("interscale")``.
    other_color
        Colour of the remaining bars. ``None`` uses the repo's light grey, ``GRID``.

    Returns
    -------
    The figure. Each tick reads ``i`` with the decoder as subscript: ``48_G`` is dimension 48
    of the global decoder.
    """
    from matplotlib.lines import Line2D

    from src.figure_style import GRID

    other_color = GRID if other_color is None else other_color
    auc = stats.set_index("feature").loc[[str(d) for d in dims], "auc"].sort_values(ascending=False)
    top_local, top_global = set(top_local), set(top_global)
    bar_colors = [
        colors["local"] if d in top_local else colors["global"] if d in top_global else other_color
        for d in auc.index
    ]
    labels = [f"${i}_{{\\mathrm{{{which[0].upper()}}}}}$" for which, i in parse_dim_names(auc.index)]

    n = len(auc)
    fig, ax = plt.subplots(figsize=(min(max(3.0, 0.28 * n + 1.2), 14.0), 3.0), layout="constrained")
    x = np.arange(n)
    ax.bar(x, auc.to_numpy(), color=bar_colors, width=0.85, linewidth=0)
    ax.set_xticks(x, labels, rotation=90 if n > 20 else 0)
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_xlabel("Embedding dimensions")
    ax.set_ylabel("AUC")
    ax.spines[["top", "right"]].set_visible(False)
    if title is not None:
        ax.set_title(title)
    # The legend is the class names in their own colour, no swatches.
    ax.legend(
        handles=[Line2D([], [], color=colors[k], label=k.capitalize()) for k in ("local", "global")],
        loc="upper right",
        frameon=False,
        handlelength=0,
        handletextpad=0,
        labelcolor="linecolor",
        prop={"weight": "bold"},
    )
    return fig


# ------------------------------------------------------------------------------------------
# dimension as a graded anchor: expression by distance
# ------------------------------------------------------------------------------------------

# Where to find a squidpy checkout carrying the graded-anchor (`weights=`) work, used ONLY when
# the installed squidpy predates it. $HOME is bind-mounted into the apptainer container, so this
# path resolves identically inside and outside it. Delete this, and `_squidpy_graded` with it,
# once `weights=` is released and the container is rebuilt.
SQUIDPY_DEV_SRC = Path("~/1-Projects/squidpy/src")

_VBD_DESIGN_KEY = "dim_var_by_distance"


def _squidpy_graded(squidpy_src: str | Path | None = None):
    """Import a squidpy whose :func:`squidpy.tl.var_by_distance` accepts ``weights``.

    The anchor of a stock ``var_by_distance`` is *categorical* -- a label in ``.obs``. Anchoring on
    an embedding dimension needs the *graded* anchor added by ``weights`` / ``weight_quantile`` /
    ``n_weighted_neighbors``, which at the time of writing exists only in a local checkout: the
    container image (``squidpy 1.8.4.dev42+g560cbae3c``) predates it.

    .. warning::
       When the installed squidpy lacks ``weights``, this purges ``squidpy`` from
       :data:`sys.modules` so the checkout wins the next import. Modules that already did
       ``import squidpy`` -- ``interscale.tl.moran`` among them -- keep their reference to the old
       object, so two squidpy instances then coexist. Both answer ``sq.gr.*`` the same way, which
       is all those modules use, but do not rely on ``isinstance`` against squidpy classes
       afterwards. Rebuilding the container removes the whole problem; this is a bridge, not a
       design.

    Parameters
    ----------
    squidpy_src
        The checkout's ``src`` directory. ``None`` (default) uses :data:`SQUIDPY_DEV_SRC`.

    Returns
    -------
    The ``squidpy`` module, guaranteed to accept ``weights``.
    """
    import importlib
    import inspect
    import sys

    def has_weights(mod) -> bool:
        return "weights" in inspect.signature(mod.tl.var_by_distance).parameters

    import squidpy as sq

    if has_weights(sq):
        return sq

    src = Path(SQUIDPY_DEV_SRC if squidpy_src is None else squidpy_src).expanduser()
    if not (src / "squidpy" / "tl" / "_var_by_distance.py").is_file():
        raise ImportError(
            f"squidpy {getattr(sq, '__version__', '?')} at {sq.__file__} has no `weights` argument on "
            f"tl.var_by_distance, and no checkout was found at {src}. A graded anchor cannot be built "
            "without it -- point `squidpy_src` at a checkout that has it, or rebuild the container."
        )

    for name in [n for n in sys.modules if n == "squidpy" or n.startswith("squidpy.")]:
        del sys.modules[name]
    sys.path.insert(0, str(src))
    sq = importlib.import_module("squidpy")
    if not has_weights(sq):
        raise ImportError(
            f"{src} was put on sys.path but its tl.var_by_distance still has no `weights` argument "
            f"(imported {sq.__file__}). That checkout predates the graded-anchor work."
        )
    return sq


def normalize_dim(
    adata,
    seed,
    dim: int,
    *,
    which: str = "local",
    library_key: str | None = None,
    pct: float = 99.0,
    sign: str = "+",
    key_added: str | None = None,
) -> np.ndarray:
    """One embedding dimension rescaled onto ``[-1, 1]`` with zero held fixed.

    A latent dimension runs from some negative value to some positive one, and neither end means
    anything on its own -- the scale differs between dimensions, between seeds and between slides.
    Dividing by a percentile of ``|z|`` puts every dimension on one comparable axis while keeping
    the two things that *do* carry meaning: the sign, and the location of zero.

    The division is by ``p{pct}(|z|)``, not by ``max(|z|)``, so that a handful of extreme cells
    cannot compress everything else toward zero; values past that percentile saturate at ``+/-1``.
    This is the same symmetric-percentile convention :func:`plot_dim_gene_spatial` already uses for
    the colour limits of its dimension panels, so a cell that reads as deep red there is a cell at
    ``+1`` here.

    Scaling is **linear and one-sided**: ``0`` maps to ``0`` and ``+0.5`` is half the strength of
    ``+1`` on the same scale as ``-0.5``. The weaker pole therefore need not reach ``-1``; that
    asymmetry is a property of the dimension, not something to normalise away.

    Parameters
    ----------
    adata
        Carries ``obsm[f"{seed}_{which}_emb"]``, i.e. :func:`run_seed_inference` has run.
    seed
        The seed whose embeddings to read.
    dim
        The latent dimension, **0-based** -- the same index :func:`collect_gene_sets` reports in
        ``dims_used`` and :func:`dim_embedding_adata` writes as ``dim_{which}_{dim}``.
    which
        ``"local"`` or ``"global"``.
    library_key
        Column of ``.obs`` holding the slide. When given, the percentile is taken **within each
        slide**, so slides of differing intensity map onto the same axis; this matches what
        :func:`interscale.tl.find_anchor_cells` does with its quantile and what squidpy's graded
        anchor does internally. ``None`` scales over all cells at once.
    pct
        Percentile of ``|z|`` that maps to ``1``.
    sign
        ``"+"`` leaves the dimension as it is; ``"-"`` negates it, which is how the negative pole
        is made the anchor (squidpy clips negative weights to zero, so only the positive side of
        whatever is handed over ever acts as an anchor).
    key_added
        When given, also writes the result to ``adata.obs[key_added]``.

    Returns
    -------
    Array of length ``n_obs`` in ``[-1, 1]``. Non-finite input becomes ``0.0`` -- "no evidence of
    the signal here", the reading squidpy's own weight handling takes.
    """
    if which not in ("local", "global"):
        raise ValueError(f"`which` must be 'local' or 'global', got {which!r}")
    if sign not in ("+", "-"):
        raise ValueError(f"`sign` must be '+' or '-', got {sign!r}")
    if not 0 < pct <= 100:
        raise ValueError(f"`pct` must be in (0, 100], got {pct!r}")

    key = f"{seed}_{which}_emb"
    if key not in adata.obsm:
        raise KeyError(f"{key!r} not in adata.obsm -- run run_seed_inference for seed {seed} first")
    Z = np.asarray(adata.obsm[key], dtype=float)
    dim = int(dim)
    if not 0 <= dim < Z.shape[1]:
        raise IndexError(f"dim {dim} out of range for {key!r} with {Z.shape[1]} dimensions")
    z = Z[:, dim]

    if library_key is None:
        masks = [np.ones(z.shape, dtype=bool)]
    else:
        if library_key not in adata.obs:
            raise KeyError(f"{library_key!r} not in adata.obs")
        lib = np.asarray(adata.obs[library_key])
        masks = [lib == value for value in pd.unique(lib)]

    zn = np.zeros(z.shape, dtype=float)
    for mask in masks:
        zg = z[mask]
        finite = zg[np.isfinite(zg)]
        if finite.size == 0:
            continue
        hi = float(np.percentile(np.abs(finite), pct))
        if not np.isfinite(hi) or hi <= 0:
            # A dimension that is all-zero on this slide, or whose percentile lands on zero
            # because most cells are: fall back to the max so the slide still contributes.
            hi = float(np.max(np.abs(finite)))
        if not np.isfinite(hi) or hi <= 0:
            continue
        zn[mask] = np.clip(np.nan_to_num(zg, nan=0.0, posinf=0.0, neginf=0.0) / hi, -1.0, 1.0)

    if sign == "-":
        zn = -zn
    if key_added is not None:
        adata.obs[key_added] = zn
    return zn


def plot_dim_var_by_distance(
    adata,
    seed,
    dim: int,
    dfs: Mapping[str, pd.DataFrame],
    *,
    which: str = "local",
    n_genes: int = 5,
    sign: str = "+",
    library_key: str | None = None,
    library_id: str | Sequence[str] | None = None,
    layer_key: str = "log1p_norm",
    spatial_key: str = "spatial",
    pct: float = 99.0,
    weight_quantile: float = 0.9,
    n_weighted_neighbors: int = 10,
    order: int = 5,
    stack_vars: bool = False,
    show_scatter: bool = True,
    squidpy_src: str | Path | None = None,
    save=None,
    **kwargs,
):
    """Expression of a dimension's top genes against distance to where that dimension is strong.

    :func:`plot_dim_gene_spatial` shows that a dimension and its genes sit in the same place. This
    shows the *gradient*: the dimension, normalised by :func:`normalize_dim`, becomes a graded
    anchor for :func:`squidpy.tl.var_by_distance`, and each of its top-loading genes is drawn
    against distance from that anchor.

    "Graded" is the point. A stock ``var_by_distance`` anchor is a category -- a cell either is or
    is not an anchor. Here the cells above ``weight_quantile`` are anchors *weighted by how strongly
    they express the dimension*, and a cell's distance is the weighted mean over its
    ``n_weighted_neighbors`` nearest anchors, so a strong focus pulls harder than a weak one.

    .. note::
       Only the positive side of the normalised dimension anchors anything: squidpy clips negative
       weights to zero. Pass ``sign="-"`` to anchor on the other pole, which is a second call and a
       second figure, not a second line on this one.

    Parameters
    ----------
    adata
        Carries ``obsm[f"{seed}_{which}_emb"]``, ``obsm[spatial_key]`` and ``layers[layer_key]``.
    seed, dim, which, sign, pct
        Passed to :func:`normalize_dim`; ``dim`` is 0-based.
    dfs
        ``{"local": df_local, "global": df_global}`` for this seed, as
        :func:`collect_gene_sets` returns them. ``dfs[which]`` is ranked by
        :func:`top_genes_per_dim`, so this panel names the same genes
        :func:`plot_dim_gene_spatial` puts in the row for this dimension.
    n_genes
        How many of that dimension's genes to draw. Keep it at or below the ``n_top`` that built
        ``dfs``, or the extra genes were selected for some *other* dimension.
    library_key, library_id
        squidpy's pooling semantics, unchanged. ``library_key`` is the ``.obs`` column holding the
        slide; ``library_id`` picks which slides contribute -- one id for a single slide, a list to
        pool several, ``None`` for all of them. Distances are min-max normalised **within each
        slide** by squidpy, which is what makes pooling legitimate: the x-axis is relative distance
        across the slide, not micrometres. The raw micrometres survive in the returned table.
    layer_key
        Expression layer to plot. This matters more than it looks: ``squidpy.pl.var_by_distance``
        has no ``layer`` argument and reads ``.X``, and the 4A notebooks set ``adata.X`` to
        ``counts`` before inference. The genes are therefore copied out of ``layers[layer_key]``
        into a temporary object, which also keeps squidpy from writing gene columns into ``adata``.
    weight_quantile
        Fraction of cells below the anchor cut, taken per slide over the clipped weights.
    n_weighted_neighbors
        Anchors averaged over per cell. ``1`` reduces to plain nearest-anchor distance.
    order, stack_vars, show_scatter, kwargs
        Passed to :func:`squidpy.pl.var_by_distance`. ``stack_vars=True`` puts every gene on one
        axis; otherwise each gets its own panel.
    squidpy_src
        Forwarded to :func:`_squidpy_graded`.
    save
        Path to write the figure to, saved here rather than by squidpy so that a relative path is
        not reinterpreted against ``scanpy.settings.figdir``.

    Returns
    -------
    ``(fig, table)``. ``table`` is long-format, one row per (cell, gene), with ``obs``,
    ``distance`` (slide-normalised, the x-axis as drawn), ``distance_raw`` (micrometres),
    ``gene``, ``expression`` and ``loading`` -- the frame the panel was drawn from, ready to be
    written beside it as the figure's csv.
    """
    import anndata as ad

    sq = _squidpy_graded(squidpy_src)

    dim = int(dim)
    if which not in dfs:
        raise KeyError(f"{which!r} not in dfs (keys {list(dfs)})")
    if layer_key not in adata.layers:
        raise KeyError(f"{layer_key!r} not in adata.layers (have {list(adata.layers)})")

    weights = normalize_dim(adata, seed, dim, which=which, library_key=library_key, pct=pct, sign=sign)

    top = top_genes_per_dim(dfs[which], dim, n_genes)
    genes = [g for g in top.index if g in adata.var_names]
    if not genes:
        raise ValueError(
            f"none of the top {n_genes} genes of dim_{which}_{dim} ({list(top.index)}) are in adata.var_names"
        )
    if len(genes) < len(top):
        missing = [g for g in top.index if g not in adata.var_names]
        print(f"    warning: dropping {len(missing)} gene(s) absent from adata.var_names: {missing}")

    # `weights` makes `groups` purely a column name, so the distance column -- and therefore the
    # `anchor_key` below -- carries the dimension's own `dim_{which}_{i}` name.
    anchor = f"dim_{which}_{dim}" + ("_neg" if sign == "-" else "")

    design = sq.tl.var_by_distance(
        adata,
        groups=anchor,
        weights=weights,
        weight_quantile=weight_quantile,
        n_weighted_neighbors=n_weighted_neighbors,
        library_key=library_key,
        library_id=library_id,
        spatial_key=spatial_key,
        copy=True,
    ).reindex(adata.obs_names)

    X = adata[:, genes].layers[layer_key]
    view = ad.AnnData(
        X=np.asarray(X.todense() if issparse(X) else X, dtype=float),
        obs=pd.DataFrame(index=adata.obs_names.copy()),
        var=pd.DataFrame(index=pd.Index(genes, name=None)),
    )
    view.obsm[_VBD_DESIGN_KEY] = design

    sq.pl.var_by_distance(
        view,
        var=genes,
        anchor_key=anchor,
        design_matrix_key=_VBD_DESIGN_KEY,
        order=order,
        stack_vars=stack_vars,
        show_scatter=show_scatter,
        **kwargs,
    )
    fig = plt.gcf()
    if save is not None:
        fig.savefig(save, bbox_inches="tight", dpi=300)

    # `sq.pl.var_by_distance` appends one column per gene to the design matrix it was handed, so
    # what comes back out of the view IS the plotted data -- distances and expression together.
    drawn = view.obsm[_VBD_DESIGN_KEY]
    id_cols = [c for c in drawn.columns if c not in genes]
    table = (
        drawn.reset_index(names="obs")
        .melt(id_vars=["obs"] + id_cols, value_vars=genes, var_name="gene", value_name="expression")
        .rename(columns={anchor: "distance", f"{anchor}_raw": "distance_raw"})
    )
    table["loading"] = table["gene"].map(top.to_dict())
    return fig, table
