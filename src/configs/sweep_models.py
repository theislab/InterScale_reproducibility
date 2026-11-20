"""Load every trained model of a wandb seed sweep, for any ``(dataset, task)`` pair.

One call names a set of trained models::

    from src.sweep_models import load_sweep_models

    sweep = load_sweep_models("melton25", "node_reg_genemask", "seed_loss_pearson", arm="gene")
    adata = sweep.read_adata()
    adata, model = sweep.run_inference(adata, seed=40, prefix="gene_40")

``src/wandb.py`` already has the two halves of this -- :func:`~src.wandb.sweep_cfg_builder`
rebuilds each trial's config from its run, :func:`~src.wandb.sweep_checkpoint_loader` reads its
checkpoint out of the run's artifact -- but both are wired for a ``CombinedModel`` with both
components, and a caller still has to supply the entity, the project, the artifact cache and
the h5ad separately. This module ties them to one ``(dataset, task, sweep)`` triple and adds
the three things that were left to each notebook:

**The model class is read off the sweep, not passed in.** ``--model_type`` is a CLI flag of
``main_sweep.py`` rather than a config key, so it never round-trips through wandb as such. What
does round-trip is ``run.summary["checkpoint_prefix"]``, written after the trial was applied,
and :func:`~interscale.tl.utils.get_model_filename_prefix` produces a different prefix for each
of the three valid component combinations. Matching the two recovers the class *and* checks the
config at the same time -- see :func:`_infer_components`.

**The h5ad comes from the run, and the registry is checked against it.** This is the one place
the repo's usual rule inverts. ``figures/config.yml`` and the registry say where a dataset lives
*today*; a checkpoint can only be loaded against the file it was trained on, and the two drift
(``melton25``'s registry entry moved from ``melton25.h5ad`` to ``melton25_pp.h5ad``, 979 genes to
678, while the component-ablation checkpoints stayed on the old file). So the run's own
``cfg.dataset.h5ad_data`` wins and a disagreement is reported rather than resolved silently; pass
``on_path_mismatch="raise"`` to make it fatal.

**Sweep ids are resolved through** ``config_files/sweeps.yml``. ``load_sweep_models(...,
"seed_loss_pearson", arm="gene")`` looks the id up there; a literal ``"5i6bgrce"`` is also
accepted, for a sweep that has not been registered yet. Either way the notebook does not carry a
``SWEEP_ID = "..."`` constant.

Drop-in use with the decoder-stability machinery, which is what the legnini notebook needs::

    adata, models, local_emb, global_emb, performance = run_seed_inference(
        adata, sweep.seeds, sweep.cfg_for, None, RESULTS_DIR,
        load_model=sweep.seed_loader(), y_true=y_true,
    )

Import it with the **repo root** on ``sys.path``, never ``src/`` itself -- ``src/wandb.py`` would
shadow the real ``wandb`` package and ``wandb.Api`` becomes an ``AttributeError``.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd
import wandb

import interscale
from interscale.tl import remove_zero_expression_cells
from interscale.tl.utils import get_model_filename_prefix, set_full_reproducibility
from src.configs.repro_config import load as load_repro_config
from src.wandb import (
    _ckpt_to_state_dict_pt,
    _resolve_sweep_run_ids,
    assert_cfg_matches_run,
    cfg_from_run,
)

__all__ = ["SweepModels", "load_sweep_models"]

# The three valid component combinations, and the model class each one is. `get_model_filename_prefix`
# raises on (False, False), so there is no fourth.
MODEL_COMPONENTS = {
    "LocalModel": (True, False),
    "GlobalModel": (False, True),
    "CombinedModel": (True, True),
}

# Keys that describe the DATA a run trained against, as opposed to how it was trained. These are
# the ones worth checking against the registry: a difference here means the analysis would be run
# on something other than what the weights were fitted to. `dataset.name` is deliberately absent --
# a sweep routinely pins it (melton25 -> melton25_genemask_lp_r25em2) to separate its checkpoints,
# and that is not a difference in the data.
_DATA_KEYS = ("prediction_task", "prediction_level", "sample_key", "layer_key", "split_key")


def _infer_components(cfg, run):
    """``(model_type, local_component, global_component)`` for one run, from its checkpoint name.

    ``--model_type`` is an argv flag of ``main_sweep.py``, not a config key, so wandb never stored
    it. ``run.summary["checkpoint_prefix"]`` is stored, though, and it is
    ``get_model_filename_prefix(cfg, local, global)`` evaluated on the trial's own config -- which
    differs between the three combinations (``dual_`` only for a dual-decoder combined model, and
    the component names appended only for the components the model has). So exactly one
    combination reproduces it, and finding which one both identifies the class and verifies the
    config in the same step.

    Returns ``(None, None, None)`` when the run predates that summary key, leaving the caller to
    fall back to an explicit ``model_type=``.
    """
    prefix = run.summary.get("checkpoint_prefix")
    if not prefix:
        return None, None, None

    matches = [
        (model_type, local, glob)
        for model_type, (local, glob) in MODEL_COMPONENTS.items()
        if get_model_filename_prefix(cfg, local, glob) == prefix
    ]
    if len(matches) == 1:
        return matches[0]
    built = {
        model_type: get_model_filename_prefix(cfg, local, glob)
        for model_type, (local, glob) in MODEL_COMPONENTS.items()
    }
    raise ValueError(
        f"run {run.id} wrote checkpoint prefix\n  {prefix}\nwhich {'matches' if matches else 'matches none'} of "
        f"the three component combinations:\n"
        + "\n".join(f"  {k:<14} {v}" for k, v in built.items())
        + "\nThe config rebuilt from the run does not describe the checkpoint it wrote. Pass "
        "model_type= to say which class to load, having checked why they disagree."
    )


class SweepModels:
    """Every finished run of one seed sweep: its configs, its checkpoints and its data.

    Build it with :func:`load_sweep_models` rather than directly.

    Attributes
    ----------
    sweep_id, entity, project : str
        The wandb sweep these models come from.
    dataset, task : str
        The registry pair the sweep was submitted for. Used to check the runs against the
        registry, and recorded in :meth:`provenance`.
    model_type : str
        ``"CombinedModel"``, ``"GlobalModel"`` or ``"LocalModel"``, inferred from the runs.
    local_component, global_component : bool
        The component flags ``load()`` and ``_setup_anndata`` need, implied by ``model_type``.
    seeds : list of int
        Sorted ``optim.seed`` of every finished run.
    run_ids : dict
        ``{seed: run_id}``.
    h5ad_path : Path
        The file the runs trained against, from their own config.

    """

    def __init__(
        self,
        *,
        sweep_id,
        entity,
        project,
        dataset,
        task,
        runs,
        cfgs,
        model_type,
        local_component,
        global_component,
        artifact_dir,
        alias,
        api,
        registry_path=None,
    ):
        self.sweep_id = sweep_id
        self.entity = entity
        self.project = project
        self.dataset = dataset
        self.task = task
        self.model_type = model_type
        self.local_component = local_component
        self.global_component = global_component
        self.artifact_dir = Path(artifact_dir)
        self.alias = alias
        self.registry_path = registry_path
        self._runs = dict(runs)
        self._cfgs = dict(cfgs)
        self._api = api

    # -- what is in the sweep ------------------------------------------------------------------

    @property
    def seeds(self):
        """Sorted seeds of the finished runs."""
        return sorted(self._cfgs)

    @property
    def run_ids(self):
        """``{seed: run_id}``."""
        return {seed: run.id for seed, run in sorted(self._runs.items())}

    @property
    def model_cls(self):
        """The ``interscale.model`` class these checkpoints are."""
        return getattr(interscale.model, self.model_type)

    @property
    def h5ad_path(self):
        """The h5ad the runs trained against, as their own config records it."""
        return Path(self._cfgs[self.seeds[0]].dataset.h5ad_data)

    def cfg_for(self, seed):
        """The config one trial trained with, as a fresh clone.

        Signature-compatible with :func:`src.wandb.sweep_cfg_builder`'s return value, so it can be
        handed straight to :func:`src.decoder_stability.run_seed_inference` as ``cfg_for``.
        """
        seed = int(seed)
        if seed not in self._cfgs:
            raise KeyError(f"sweep {self.sweep_id} has no finished run for seed {seed}; it has {self.seeds}")
        return self._cfgs[seed].clone()

    def run_for(self, seed):
        """The ``wandb.apis.public.Run`` behind one seed."""
        seed = int(seed)
        if seed not in self._runs:
            raise KeyError(f"sweep {self.sweep_id} has no finished run for seed {seed}; it has {self.seeds}")
        return self._runs[seed]

    def runs_frame(self, metrics=("val_pearson_corr", "val_concordance_corr", "val_r2", "val_mse", "epoch")):
        """One row per seed: run id, checkpoint prefix and the metrics the sweep reported.

        The sweep's own record rather than a transcription of it, so a notebook can print what it
        is about to load instead of asserting it.
        """
        rows = []
        for seed in self.seeds:
            run = self._runs[seed]
            summary = dict(run.summary)
            rows.append(
                {
                    "seed": seed,
                    "run_id": run.id,
                    "run_name": run.name,
                    "state": run.state,
                    "checkpoint_prefix": summary.get("checkpoint_prefix"),
                    **{m: summary.get(m) for m in metrics},
                }
            )
        return pd.DataFrame(rows)

    # -- the data ------------------------------------------------------------------------------

    def read_adata(self, *, filter_zero=True, verbose=True):
        """Read the h5ad these models were trained on.

        ``filter_zero`` reproduces ``main_sweep.py``'s ``remove_zero_expression_cells``, which runs
        before ``_setup_anndata`` on every training run. Inference has to filter identically or the
        per-sample graphs handed to the model are not the graphs it was trained on.
        """
        import scanpy as sc

        adata = sc.read_h5ad(self.h5ad_path)
        if filter_zero:
            adata = remove_zero_expression_cells(adata)
        if verbose:
            print(f"{self.h5ad_path.name}: {adata.n_obs} cells x {adata.n_vars} genes")
        return adata

    def setup_anndata(self, adata, seed=None, *, split_key="__from_cfg__", view_registry=False):
        """Register ``adata`` with the model class these checkpoints are.

        Parameters
        ----------
        seed
            Which trial's config to read the field names from. Any of them will do -- a seed sweep
            varies only ``optim.seed`` -- so the first is used when this is omitted.
        split_key
            Defaults to the config's own ``dataset.split_key``. Pass ``None`` for an ``adata``
            subset to a single split: ``_setup_anndata`` asserts the split column holds both
            ``train`` and ``val``, and nothing on the inference path reads the registered split
            field anyway (``get_model_output`` goes through ``prepare_a2d_dataset``, which does
            not split).

        """
        cfg = self.cfg_for(self.seeds[0] if seed is None else seed)
        self.model_cls._setup_anndata(
            adata=adata,
            prediction_task=cfg.dataset.prediction_task,
            layer_key=cfg.dataset.layer_key,
            sample_key_list=cfg.dataset.sample_key,
            prediction_obs=cfg.dataset.prediction_obs,
            # `.get`, not an attribute: `group_label` is a legacy key. It is absent from today's
            # config schema, and yacs raises AttributeError rather than returning None for a node
            # it does not have, so reading it directly breaks on every current config.
            group_key=cfg.dataset.get("group_label"),
            split_key=cfg.dataset.split_key if split_key == "__from_cfg__" else split_key,
            view_registry=view_registry,
        )
        return adata

    # -- the checkpoints -----------------------------------------------------------------------

    def download(self, seed):
        """Download one run's best checkpoint and return the directory holding ``model.pt``.

        ``WandbLogger(log_model=True)`` uploaded each run's best checkpoint as ``model-<run_id>``,
        aliased ``best``, whose single file is ``model.ckpt``. That upload survives the run's
        ``model.save`` directory being cleaned up or moved, which is what makes a sweep a more
        durable name for a set of models than a path. The Lightning checkpoint is rewritten as the
        plain ``model.pt`` ``BaseModel.load`` reads -- see :func:`src.wandb._ckpt_to_state_dict_pt`
        for why torch >= 2.6 needs that.
        """
        run_id = self.run_ids[int(seed)]
        artifact = self._api.artifact(f"{self.entity}/{self.project}/model-{run_id}:{self.alias}", type="model")
        ckpt_dir = artifact.download(root=str(self.artifact_dir / run_id))
        _ckpt_to_state_dict_pt(ckpt_dir)
        return Path(ckpt_dir)

    def load(self, seed, adata, cfg=None, *, verify=True):
        """Load one seed's model against ``adata``.

        ``_setup_anndata`` must have run on ``adata`` first (:meth:`setup_anndata`, or
        :meth:`run_inference`, which does both).

        Parameters
        ----------
        cfg
            Overrides the config read off the run. Only for a caller that has already built it --
            :func:`src.decoder_stability.run_seed_inference` passes back the one it got from
            ``cfg_for``.
        verify
            Check the config against the run before any weight is read, via
            :func:`src.wandb.assert_cfg_matches_run`. The run id is the only thing tying a
            checkpoint to a seed -- every artifact is called ``model.ckpt`` -- so without this a
            seed -> run mix-up loads silently.

        """
        seed = int(seed)
        cfg = self.cfg_for(seed) if cfg is None else cfg
        run = self.run_for(seed)

        if verify:
            assert_cfg_matches_run(cfg, run, self.local_component, self.global_component)

        ckpt_dir = self.download(seed)
        # model_name="" makes load() look for <dir>/model.pt, the file the conversion just wrote.
        # load() is a classmethod that builds the model itself, and raises on a state-dict mismatch
        # rather than leaving the unmatched tensors randomly initialised.
        model = self.model_cls.load(
            dir_path=str(ckpt_dir),
            adata=adata,
            cfg=cfg,
            model_name="",
            local_component=self.local_component,
            global_component=self.global_component,
        )

        # A GlobalModel stands in for the missing local encoder with a PCA basis fitted during
        # training and carried through the checkpoint as the pca_* buffers. Without them the
        # reloaded model refits the basis on whatever batch it is first handed, and the trained
        # transformer then reads a differently rotated (and differently signed) space -- see
        # interscale tests/test_global_pca_persistence.py.
        if cfg.model.global_component.parameters.type_gex_embedding == "PCA" and hasattr(model.module, "pca_fitted_"):
            if not bool(model.module.pca_fitted_):
                raise RuntimeError(
                    f"run {run.id}'s checkpoint carries no fitted PCA basis, so inference would "
                    "refit it on this data and the transformer would read a different space than "
                    "it was trained on. Retrain this arm with the current interscale."
                )
        return model

    def seed_loader(self, *, verify=True):
        """``(adata, cfg, seed) -> model``, the ``load_model=`` hook of ``run_seed_inference``.

        The generalisation of :func:`src.wandb.sweep_checkpoint_loader`, which is fixed to a
        ``CombinedModel`` with both components.
        """

        def load_from_sweep(adata, cfg, seed):
            return self.load(seed, adata, cfg, verify=verify)

        load_from_sweep.run_ids = self.run_ids
        return load_from_sweep

    # -- inference -----------------------------------------------------------------------------

    def run_inference(self, adata, seed, *, prefix="", repro_seed=None, split_key="__from_cfg__", verify=True):
        """Register ``adata``, load one seed's model and run ``get_model_output`` on it.

        Returns ``(adata, model)``. ``adata`` is returned because ``get_model_output`` rewrites
        ``obs_names`` and may hand back a different object.

        Everything it writes is prefixed: ``obsm[f"{prefix}_attn_matrix"]``,
        ``obsm[f"{prefix}_global_emb"]``, ``layers[f"{prefix}_y_pred_global"]``,
        ``obs[f"{prefix}_cls_horizontal"]`` and so on. Pass ``prefix=f"{seed}"`` to keep every
        seed's output in one AnnData; with the default ``""`` each seed overwrites the last.

        Note that :func:`~interscale.evaluation.net_streams.compute_hierarchical_net_flow` reads
        ``obsm["_attn_matrix"]`` by that exact name, so a prefixed run has to be pointed at it --
        ``adata.obsm["_attn_matrix"] = adata.obsm[f"{prefix}_attn_matrix"]`` -- or read with
        ``prefix=""`` and renamed afterwards.
        """
        self.setup_anndata(adata, seed, split_key=split_key)
        # Nothing stochastic happens between here and the forward pass, so this does not change a
        # prediction. It is set rather than left to whatever was last in scope.
        set_full_reproducibility(int(seed) if repro_seed is None else repro_seed)
        model = self.load(seed, adata, verify=verify)
        adata = model.get_model_output(adata, prefix=prefix)
        return adata, model

    # -- bookkeeping ---------------------------------------------------------------------------

    def provenance(self):
        """What this sweep resolved to, for ``cfg.write_provenance(extra=...)``."""
        return {
            "sweep": {
                "id": self.sweep_id,
                "entity": self.entity,
                "project": self.project,
                "dataset": self.dataset,
                "task": self.task,
                "model_type": self.model_type,
                "run_ids": self.run_ids,
                "h5ad": str(self.h5ad_path),
                "artifact_dir": str(self.artifact_dir),
                "alias": self.alias,
                "registry": str(self.registry_path) if self.registry_path else None,
            }
        }

    def __repr__(self):
        return (
            f"<SweepModels {self.sweep_id} {self.dataset}/{self.task} {self.model_type} "
            f"seeds={self.seeds} h5ad={self.h5ad_path.name}>"
        )


def _resolve_sweep_id(cfg, dataset, sweep, arm):
    """``sweep`` as a registered analysis name in ``sweeps.yml``, else as a literal wandb id."""
    try:
        resolved = cfg.sweep(dataset, sweep, arm)
    except KeyError:
        if arm is not None:
            raise
        return sweep, False
    if isinstance(resolved, dict):
        raise KeyError(
            f"sweep '{dataset}/{sweep}' has arms {sorted(resolved)}; pass arm= to say which. "
            f"(arm -> id: {resolved})"
        )
    return resolved, True


def _check_registry(cfg, dataset, task, run_cfg, on_path_mismatch):
    """Compare what the runs trained against with what the registry says today.

    The registry is authoritative for where a dataset lives *now*; the run is authoritative for
    what its weights fit. When they disagree the run wins, because a checkpoint cannot be loaded
    against a file with a different gene set -- but the disagreement is worth saying out loud,
    since it means the figure is not drawn from the dataset the registry names.
    """
    registry_path = cfg.registry.path
    key = cfg.canonical(dataset)

    tasks = cfg.registry.tasks(key)
    if task not in tasks:
        raise KeyError(f"registry has no task '{task}' for '{key}'. It has: {', '.join(tasks)} ({registry_path})")

    differences = []
    registry_h5ad = cfg.dataset_path(key, task=task, must_exist=False)
    run_h5ad = Path(run_cfg.dataset.h5ad_data)
    if registry_h5ad != run_h5ad:
        differences.append(f"  dataset.h5ad_data: registry says {registry_h5ad}, the runs trained on {run_h5ad}")

    try:
        registry_cfg = _resolve_registry_cfg(key, task, registry_path)
    except Exception as exc:  # noqa: BLE001 - the registry route is a cross-check, not a dependency
        warnings.warn(f"could not resolve the registry config for {key}/{task} to cross-check: {exc}", stacklevel=3)
    else:
        for field in _DATA_KEYS:
            here, there = registry_cfg.dataset[field], run_cfg.dataset[field]
            if here != there:
                differences.append(f"  dataset.{field}: registry says {here!r}, the runs trained with {there!r}")

    if not differences:
        return
    message = (
        f"the registry's {key}/{task} is not what sweep runs trained against:\n"
        + "\n".join(differences)
        + f"\nLoading against the RUNS' values, which is the only set the weights match. "
        f"Registry: {registry_path}"
    )
    if on_path_mismatch == "raise":
        raise ValueError(message)
    if on_path_mismatch == "warn":
        warnings.warn(message, stacklevel=3)


def _resolve_registry_cfg(dataset, task, registry_path):
    """The ``(dataset, task)`` config as the registry resolves it today."""
    from interscale.config.registry import resolve_config

    return resolve_config(dataset, task, registry_path=str(registry_path))


def load_sweep_models(
    dataset,
    task,
    sweep,
    *,
    arm=None,
    model_type=None,
    seeds=None,
    run_ids=None,
    entity=None,
    project=None,
    artifact_dir=None,
    alias="best",
    cfg=None,
    api=None,
    on_path_mismatch="warn",
    verbose=True,
):
    """Every model of one seed sweep, ready to load.

    Parameters
    ----------
    dataset : str
        A registry dataset key, or any of the older spellings
        :data:`src.repro_config.DATASET_ALIASES` normalises (``"cosmx"``, ``"Melton_Jimenez"``).
    task : str
        The registry task the sweep was submitted for, e.g. ``"node_reg"`` or
        ``"node_reg_genemask"``. It is not needed to *build* the configs -- those come from the
        runs -- but it is what lets the runs be checked against the registry, and it records in
        :meth:`SweepModels.provenance` which pair these models belong to.
    sweep : str
        An analysis name in ``config_files/sweeps.yml`` (``"seed_loss_pearson"``), resolved with
        ``arm``; or a literal wandb sweep id (``"5i6bgrce"``) for one not registered there.
    arm : str, optional
        Which arm of a registered analysis, when it has more than one.
    model_type : str, optional
        ``"CombinedModel"`` / ``"GlobalModel"`` / ``"LocalModel"``. Inferred from each run's
        ``checkpoint_prefix``; pass it only for a sweep too old to have written one.
    seeds : sequence of int, optional
        Restrict to these seeds. Default: every finished run.
    run_ids : dict, optional
        ``{seed: run_id}``, overriding the resolution from the sweep. Pass
        ``dict(zip(sweep_df["seed"].astype(int), sweep_df["id"]))`` to reuse a
        :class:`src.wandb.Wandb_evaluation` dataframe instead of querying twice.
    entity, project : str, optional
        Default to ``config_files/sweeps.yml``'s ``entity:`` and ``project:``.
    artifact_dir : path, optional
        Download cache, one subdirectory per run id. Defaults to
        :attr:`src.repro_config.ReproConfig.artifact_cache`. wandb skips a file whose digest
        already matches, so re-running costs an API call per seed, not a download.
    alias : str
        Artifact alias. ``"best"`` is the checkpoint ``train()`` restored before
        ``trainer.validate()``, i.e. the one whose metrics the sweep reports.
    cfg : ReproConfig, optional
        Reuse an already-loaded config instead of building one.
    on_path_mismatch : {"warn", "raise", "ignore"}
        What to do when the registry's ``(dataset, task)`` does not describe what the runs trained
        against. The runs always win; this only decides how loudly the difference is reported.

    Returns
    -------
    SweepModels

    """
    if on_path_mismatch not in ("warn", "raise", "ignore"):
        raise ValueError("on_path_mismatch must be 'warn', 'raise' or 'ignore'")

    cfg = cfg or load_repro_config()
    dataset = cfg.canonical(dataset)
    sweep_id, registered = _resolve_sweep_id(cfg, dataset, sweep, arm)
    entity = entity or cfg.wandb_entity
    project = project or cfg.wandb_project
    artifact_dir = Path(artifact_dir) if artifact_dir is not None else cfg.artifact_cache
    api = api or wandb.Api(timeout=60)

    if run_ids is None:
        run_ids = _resolve_sweep_run_ids(api, sweep_id, entity, project)
    else:
        run_ids = {int(seed): run_id for seed, run_id in run_ids.items()}
    if seeds is not None:
        wanted = {int(s) for s in seeds}
        missing = wanted - set(run_ids)
        if missing:
            raise KeyError(
                f"sweep {sweep_id} has no finished run for seed(s) {sorted(missing)}; "
                f"it has {sorted(run_ids)}"
            )
        run_ids = {seed: run_id for seed, run_id in run_ids.items() if seed in wanted}
    if not run_ids:
        raise ValueError(f"sweep {entity}/{project}/{sweep_id} has no finished runs")

    runs = {seed: api.run(f"{entity}/{project}/{run_id}") for seed, run_id in run_ids.items()}

    # Built with model_type="CombinedModel" only to read the checkpoint prefix off: that setting
    # makes apply_sweep_config drop nothing, and a sweep registered for a model type without a
    # local component never declared the local keys in the first place, so nothing extra is applied
    # either. The real configs are rebuilt below, once the class is known.
    first_seed = min(runs)
    probe_cfg = cfg_from_run(runs[first_seed], artifact_dir / run_ids[first_seed], "CombinedModel")
    inferred, _, _ = _infer_components(probe_cfg, runs[first_seed])

    if model_type is None:
        if inferred is None:
            raise ValueError(
                f"run {runs[first_seed].id} wrote no `checkpoint_prefix` summary key, so the model "
                "class cannot be read off the sweep. Pass model_type=."
            )
        model_type = inferred
    elif inferred is not None and model_type != inferred:
        raise ValueError(
            f"model_type={model_type!r} was passed, but run {runs[first_seed].id}'s checkpoint "
            f"prefix says {inferred!r}. One of the two is wrong; the run wrote the checkpoint."
        )
    local_component, global_component = MODEL_COMPONENTS[model_type]

    cfgs = {
        seed: cfg_from_run(run, artifact_dir / run_ids[seed], model_type) for seed, run in runs.items()
    }

    # Every run of a seed sweep must describe the same model on the same data; only optim.seed
    # differs. Checked rather than assumed, because a sweep that varied something else would make
    # "the spread across seeds" mean something other than run-to-run noise.
    reference = cfgs[first_seed]
    for seed, one in cfgs.items():
        if Path(one.dataset.h5ad_data) != Path(reference.dataset.h5ad_data):
            raise ValueError(
                f"sweep {sweep_id} is not a seed sweep: seed {first_seed} trained on "
                f"{reference.dataset.h5ad_data} and seed {seed} on {one.dataset.h5ad_data}"
            )
        if one.optim.seed != seed:
            raise ValueError(
                f"run {runs[seed].id} is mapped to seed {seed} but its config says "
                f"optim.seed={one.optim.seed}"
            )

    if on_path_mismatch != "ignore":
        _check_registry(cfg, dataset, task, reference, on_path_mismatch)

    models = SweepModels(
        sweep_id=sweep_id,
        entity=entity,
        project=project,
        dataset=dataset,
        task=task,
        runs=runs,
        cfgs=cfgs,
        model_type=model_type,
        local_component=local_component,
        global_component=global_component,
        artifact_dir=artifact_dir,
        alias=alias,
        api=api,
        registry_path=cfg.registry.path,
    )

    if verbose:
        source = f"sweeps.yml {dataset}/{sweep}" + (f"/{arm}" if arm else "") if registered else "literal id"
        print(
            f"sweep {sweep_id} ({source})\n"
            f"  {dataset}/{task} | {model_type} | {len(models.seeds)} finished runs\n"
            f"  seeds   " + ", ".join(f"{s} -> {r}" for s, r in models.run_ids.items()) + "\n"
            f"  h5ad    {models.h5ad_path}\n"
            f"  cache   {models.artifact_dir}"
        )
    return models
