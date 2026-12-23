"""SF X -- retrain the attention model on expression-shuffled data, one model per shuffle level.

The label null (``permutation_null.py``) leaves the trained model alone and shuffles the cell-type
labels the flow is read out with. It therefore cannot say whether the ATTENTION depends on the
spatial arrangement of expression, because the attention it permutes is fixed. Answering that
needs the model retrained on scrambled data, which is what this script does.

At each level a growing fraction of cells has its whole expression profile swapped with another
cell's, while coordinates, cell-type labels, splits and windows stay exactly where they are. One
model is trained per level, its attention is read out, and the sender x receiver net flow is
written to CSV. A flow that rests on spatial organisation should fade as the level grows; one
that does not is a property of the aggregation rather than of the tissue.

WHAT MAKES THIS DIFFERENT FROM THE ORIGINAL NOTEBOOK
(``notebooks/melton_jimenez_25/net_flow_permutation_cosmx.ipynb``, on main): that notebook
declares its own ``MODEL_CONFIG`` -- 20 epochs, no early stopping, radius 110, package defaults
everywhere else -- so its levels are a different model from the one the figures report. This
script takes the config off the wandb run of the sweep model the figures load
(``config_files/models.yml`` -> ``sweeps.yml``), through ``SweepModels.cfg_for``, and changes
exactly three things: the expression matrix, ``dataset.name`` (so each level writes its own
checkpoint rather than overwriting the last) and ``model.save``. Every level therefore differs
from the published model only in its data.

LEVEL 0 IS TRAINED, NOT TAKEN FROM THE SWEEP. It is the identity permutation, i.e. the untouched
data, trained through this same code path with the sweep's own config and seed. That makes it the
reference the other levels are compared against AND the control for this script: with
``set_full_reproducibility`` and a deterministic trainer it should reproduce the sweep run's
model, so a level-0 net flow that disagrees with the sweep model's says the retraining differs
from the training, not that the shuffle did anything.

Each level's wandb run id and checkpoint artifact are written to
``gex_shuffle/manifest_<pct>.json``, so the models can be loaded again later without rerunning
anything:

    import json, wandb
    from src.wandb import _ckpt_to_state_dict_pt
    entry = json.load(open(".../gex_shuffle/manifest_100.json"))
    path = wandb.Api().artifact(entry["artifact"], type="model").download()
    _ckpt_to_state_dict_pt(path)   # -> model.pt, which CombinedModel.load reads

ONE FILE PER LEVEL, not one file for all of them: the levels are independent runs and the sbatch
submits them as an array, so a shared manifest would be six jobs writing one file. A level whose
two files exist is skipped, so an interrupted run resumes and a walltime kill costs one level.

Needs a GPU. Submit it rather than running it on a login node:

    sbatch figures/SF_X_melton_flow_reproducibility/run_train_gex_shuffle.sbatch

Direct invocations (the first checks the resolution and the permutation without training):

    python figures/SF_X_melton_flow_reproducibility/train_gex_shuffle.py --dry-run
    python figures/SF_X_melton_flow_reproducibility/train_gex_shuffle.py --levels 100
    python figures/SF_X_melton_flow_reproducibility/train_gex_shuffle.py --levels 0 100 --max-epochs 2
    python figures/SF_X_melton_flow_reproducibility/train_gex_shuffle.py --sweep 5i6bgrce --task node_reg_genemask
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))  # the ROOT, never REPO/"src" -- src/wandb.py shadows real wandb

# The two trailing markers are not decoration. pyproject's isort section sets float_to_top, which
# hoists these imports above the sys.path block three lines up -- and src is not importable until
# that block has run, so the script then dies with ModuleNotFoundError. The noqa silences ruff's
# module-level-import-not-at-top warning that the correct position raises. Both are needed, and
# removing either breaks this file the next time pre-commit touches it.
from src import load, load_sweep_models  # noqa: E402  # isort: skip
from src.attention_metrics_ablation import (  # noqa: E402  # isort: skip
    apply_permutation,
    flow_rows,
    permutation_orders,
    release_model,
    relevance_without_graph,
)


FIGURE_ID = "SF_X_melton_flow_reproducibility"
DATASET = "melton25"
TASK = "node_reg"  # cell masking; the arm config_files/models.yml names for melton25

# --- analysis parameters ----------------------------------------------------------------------
# Percent of cells whose expression profile is swapped. The cells selected at one level are a
# subset of those selected at the next, so this is a series and not six independent draws.
# Each level is still reproducible on its own, which is what lets the sbatch array train one
# level per task -- see permutation_orders in src/attention_metrics_ablation.py.
LEVELS_PCT = (0, 10, 20, 50, 80, 100)
# Seeds the permutation only. The model seed stays the sweep's, so levels differ in data alone.
SHUFFLE_SEED = 40


def parse_args():
    """Command-line options."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--levels", type=int, nargs="+", default=list(LEVELS_PCT), help="percentages to train")
    p.add_argument("--shuffle-seed", type=int, default=SHUFFLE_SEED, help="seed of the expression permutation")
    p.add_argument("--sweep", default=None, help="wandb sweep/run id (default: config_files/models.yml)")
    p.add_argument("--seed", type=int, default=None, help="model seed within that sweep (default: models.yml)")
    p.add_argument("--task", default=TASK, help="registry task the sweep was submitted for")
    p.add_argument("--max-epochs", type=int, default=None, help="override the sweep's optim.n_epochs")
    p.add_argument("--wandb-project", default=None, help="project the new runs go to (default: sweeps.yml)")
    p.add_argument("--models-dir", type=Path, default=None, help="where checkpoints are written")
    p.add_argument("--fig-dir", type=Path, default=None, help="write outside the repo's figures/")
    p.add_argument("--refresh", action="store_true", help="retrain levels already in the manifest")
    p.add_argument("--dry-run", action="store_true", help="resolve and check the levels, train nothing")
    return p.parse_args()


def level_config(base_cfg, pct, models_dir, wandb_project, max_epochs):
    """The sweep's own config, pointed at this level's checkpoint folder and run name.

    Only three keys move. ``dataset.name`` has to: ``get_model_filename_prefix`` keys the
    checkpoint filename and the wandb run name on it, so without a per-level name every level
    would write over the last one's checkpoint and all six runs would be called the same thing.
    """
    cfg = base_cfg.clone()
    cfg.defrost()
    cfg.dataset.name = f"{base_cfg.dataset.name}_gexshuf{pct:03d}"
    folder = Path(models_dir) / f"level_{pct:03d}"
    folder.mkdir(parents=True, exist_ok=True)
    cfg.model.save = f"{folder}{os.sep}"  # train/_training.py concatenates strings onto this
    cfg.wandb.use = True
    cfg.wandb.project_name = wandb_project
    if max_epochs is not None:
        cfg.optim.n_epochs = int(max_epochs)
    cfg.freeze()
    return cfg


def train_level(adata, cfg):
    """Train one level and return ``(model, run_id, summary)``, with the wandb run already closed.

    ``model.train`` opens the wandb run itself (``wandb.init`` inside
    ``interscale.train._training``) and ``WandbLogger(log_model=True)`` uploads the best
    checkpoint as the artifact ``model-<run_id>:best`` -- the same artifact
    ``SweepModels.download`` reads for the sweep models. The run is still open when ``train``
    returns, which is where the level is recorded and the run closed.
    """
    import interscale
    from interscale.geome_dataloader import GraphAnnDataModule
    from interscale.tl import prepare_geome_dataset, set_full_reproducibility

    import wandb

    # Before the model is built, as main_sweep.py does: __init__ draws the initial weights, and
    # train()'s own seeding happens after that, so without this the init is unseeded.
    set_full_reproducibility(cfg.optim.seed)
    # Exactly main_sweep.py's call, `split_key` included by being left out: it defaults to
    # "split", while the split the data is actually divided by is cfg.dataset.split_key
    # (split_fov), read later by prepare_geome_dataset. Passing the config's value here would
    # register a different field than the training run did.
    interscale.model.CombinedModel._setup_anndata(
        adata=adata,
        prediction_task=cfg.dataset.prediction_task,
        layer_key=cfg.dataset.layer_key,
        sample_key_list=cfg.dataset.sample_key,
        prediction_obs=cfg.dataset.prediction_obs,
    )
    model = interscale.model.CombinedModel(adata, cfg=cfg)
    graphs, _ = prepare_geome_dataset(adata, cfg)
    datamodule = GraphAnnDataModule(
        datas=graphs,
        num_workers=1,
        batch_size=int(cfg.dataset.batch_size),
        mask_percentage=cfg.dataset.mask_percentage,
        mask_strategy=cfg.dataset.mask_strategy,
        learning_type=cfg.dataset.prediction_level,
    )
    model.train(
        max_epochs=int(cfg.optim.n_epochs),
        datamodule=datamodule,
        early_stopping=cfg.optim.early_stopping,
        wandb_use=True,
    )

    run = wandb.run
    if run is None:
        raise RuntimeError("training left no active wandb run, so the checkpoint artifact cannot be named")
    run_id, project, entity = run.id, run.project, run.entity
    # dict(), not run.summary.items(): wandb's Summary has keys() and __getitem__ but no items(),
    # and attribute access on it is a key lookup, so `.items()` raises KeyError: 'items'.
    run_summary = dict(run.summary)
    history = pd.DataFrame(model.history_.history)
    summary = {
        "run_id": run_id,
        "run_name": run.name,
        "entity": entity,
        "project": project,
        # The artifact WandbLogger(log_model=True) uploaded, aliased "best" on the checkpoint the
        # run selected. Same name SweepModels.download reads for the sweep models.
        "artifact": f"{entity}/{project}/model-{run_id}:best",
        "train_windows": len(graphs[0]),
        "epochs": int(history["train_loss"].notna().sum()),
        **{m: float(v) for m, v in run_summary.items() if m.startswith("val_") and isinstance(v, (int, float))},
    }
    # Written where an analysis can filter on it, exactly as main_sweep.py does for a sweep trial.
    run.summary["checkpoint_prefix"] = run.name
    run.summary["gex_shuffle_level_pct"] = int(cfg.dataset.name.rsplit("gexshuf", 1)[-1])
    wandb.finish()

    del datamodule, graphs
    gc.collect()
    return model, run_id, summary


def level_flows(model, adata, data_cols):
    """Read the trained model's attention and reduce it to the net flow matrices.

    Two calls to ``compute_hierarchical_net_flow``: with ``condition_key`` for ND and T1D, and
    without it for ``all_samples``, which is what the signal curves are drawn from.
    """
    from interscale.evaluation.net_streams import compute_hierarchical_net_flow

    model.module.eval()  # get_model_output leaves dropout on otherwise
    with relevance_without_graph():
        result = model.get_model_output(adata)

    flows = {}
    for condition_key in (data_cols["condition_key"], None):
        flows.update(
            compute_hierarchical_net_flow(
                result,
                window_key=data_cols["window_key"],
                sample_key=data_cols["sample_key"],
                cell_type_col=data_cols["cell_type_key"],
                condition_key=condition_key,
                compute_net=True,
            )
        )
    del result
    gc.collect()
    return flows


def release(model):
    """Free a level's model and its GPU memory before the next level is built."""
    import torch

    release_model(model)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    """Train one model per shuffle level, write the manifest, the flow CSV and the provenance."""
    args = parse_args()
    if args.fig_dir is not None:
        os.environ["INTERSCALE_FIG_DIR"] = str(args.fig_dir)
    cfg = load(start=REPO)
    data_cols = cfg.data(DATASET)
    model_info = cfg.model(DATASET)
    sweep_id = args.sweep or model_info["wandb_id"]
    seed = args.seed if args.seed is not None else model_info["seed"]

    out_dir = cfg.fig_dir(FIGURE_ID) / "gex_shuffle"
    out_dir.mkdir(parents=True, exist_ok=True)

    sweep = load_sweep_models(DATASET, args.task, sweep_id, seeds=[seed])
    base_cfg = sweep.cfg_for(seed)
    # The attention sequences are built from the windows of dataset.sample_key, and the flow is
    # aggregated over data.yml's window_key. They must be the same windows, or the flow is summed
    # over a partition the attention is not indexed by.
    sample_keys = list(base_cfg.dataset.sample_key)
    if sample_keys != [data_cols["window_key"]]:
        raise ValueError(
            f"the sweep trained on sample_key {sample_keys} but config_files/data.yml aggregates "
            f"the flow over {data_cols['window_key']!r}. The attention would be indexed by one "
            "partition and summed over another."
        )

    models_dir = args.models_dir or cfg.results_root() / "models" / DATASET / "gex_shuffle"
    wandb_project = args.wandb_project or cfg.wandb_project

    adata = sweep.read_adata()  # with remove_zero_expression_cells, as training did
    layer_key = base_cfg.dataset.layer_key
    if layer_key not in adata.layers:
        raise KeyError(f"the sweep trained on layer {layer_key!r}, which {sweep.h5ad_path.name} does not have")
    # melton25_pp's two donor-normalised layers are dense, ~1 GB each, and node_reg reads
    # neither. Dropped before the loop, which would otherwise hold them for the whole run
    # alongside every level's copy of the data.
    #
    # `key is not None` is the whole point of this line. Iterating adata.layers under anndata
    # 0.13 yields a trailing None, its alias for X, and `del adata.layers[None]` sets adata.X
    # to None -- which is how the first submission died in apply_permutation.
    for unused in [key for key in adata.layers if key is not None and key != layer_key]:
        del adata.layers[unused]
    if adata.X is None:
        raise RuntimeError("adata.X was dropped while trimming layers; the None layer key is X")
    orders = permutation_orders(adata.n_obs, args.levels, args.shuffle_seed)

    identity = np.arange(adata.n_obs)
    print(f"\n{adata.n_obs} cells, layer {layer_key!r}, shuffle seed {args.shuffle_seed}")
    print(
        pd.DataFrame(
            {
                "level_pct": list(orders),
                "profiles_swapped": [int((orders[pct] != identity).sum()) for pct in orders],
            }
        ).to_string(index=False)
    )
    print(
        f"\nconfig from sweep {sweep.sweep_id} seed {seed}: {base_cfg.optim.n_epochs} epochs, "
        f"early_stopping={base_cfg.optim.early_stopping}, patience {base_cfg.optim.patience}, "
        f"monitor {base_cfg.optim.monitor}, batch {base_cfg.dataset.batch_size}, "
        f"mask {base_cfg.dataset.mask_strategy} {base_cfg.dataset.mask_percentage}"
    )
    print(f"checkpoints -> {models_dir}\nwandb project -> {wandb_project}\noutputs -> {out_dir}")
    if args.dry_run:
        # Put the permutation itself through its paces on a small slice. The first submission
        # resolved everything above this line and still died on the first call to
        # apply_permutation, so a dry run that stops here does not cover the step that fails.
        probe_n = min(2000, adata.n_obs)
        probe = adata[:probe_n].copy()
        probe_order = permutation_orders(probe_n, sorted({0, max(args.levels)}), args.shuffle_seed)
        for pct, order in probe_order.items():
            moved = apply_permutation(probe, order, layer_key)
            if moved.shape != probe.shape or layer_key not in moved.layers or moved.X is None:
                raise RuntimeError(f"apply_permutation returned {moved.shape}, layers {list(moved.layers)}")
            if not moved.obs.index.equals(probe.obs.index):
                raise RuntimeError("apply_permutation moved obs; only expression may move")
            # `!=` gives a sparse matrix for a sparse layer and an ndarray for a dense one.
            diff = moved.layers[layer_key] != probe.layers[layer_key][order]
            same = diff.nnz == 0 if hasattr(diff, "nnz") else not bool(np.asarray(diff).any())
            if not same:
                raise RuntimeError(f"level {pct}%: the permuted layer is not the source rows in `order`")
        print(f"\napply_permutation OK on {probe_n} cells at levels {list(probe_order)}")

        # The invariant the array rests on: one task asked for one level must build the same
        # order as a run of the whole series. The first submission failed because five of six
        # tasks could not even build theirs alone.
        series = permutation_orders(adata.n_obs, list(LEVELS_PCT), args.shuffle_seed)
        alone = {pct: permutation_orders(adata.n_obs, [pct], args.shuffle_seed)[pct] for pct in LEVELS_PCT}
        differing = [pct for pct in LEVELS_PCT if not np.array_equal(series[pct], alone[pct])]
        if differing:
            raise RuntimeError(f"levels {differing} differ between a per-level run and the series")
        print(f"per-level order == series order for levels {list(LEVELS_PCT)}")
        print("--dry-run: nothing trained")
        return

    for pct in args.levels:
        manifest_path, flow_path = out_dir / f"manifest_{pct}.json", out_dir / f"net_flow_{pct}.csv"
        if manifest_path.exists() and flow_path.exists() and not args.refresh:
            print(f"\nlevel {pct}%: {manifest_path.name} exists, not retrained (--refresh to redo)")
            continue
        started = time.time()
        print(f"\n=== level {pct}% ===", flush=True)
        level_adata = apply_permutation(adata, orders[pct], layer_key)
        level_cfg = level_config(base_cfg, pct, models_dir, wandb_project, args.max_epochs)
        model, run_id, summary = train_level(level_adata, level_cfg)
        print(f"level {pct}%: run {run_id}, artifact {summary['artifact']}", flush=True)

        flows = level_flows(model, level_adata, data_cols)
        release(model)
        del level_adata
        gc.collect()

        pd.DataFrame(flow_rows(pct, flows, run_id=run_id)).to_csv(flow_path, index=False)
        summary.update(
            {
                "level_pct": pct,
                "profiles_swapped": int((orders[pct] != identity).sum()),
                "minutes": round((time.time() - started) / 60, 1),
                "dataset": DATASET,
                "task": args.task,
                "source_sweep": sweep.sweep_id,
                "source_seed": seed,
                "source_h5ad": str(sweep.h5ad_path),
                "layer_key": layer_key,
                "shuffle_seed": args.shuffle_seed,
                "n_obs": int(adata.n_obs),
                "max_epochs": int(level_cfg.optim.n_epochs),
            }
        )
        manifest_path.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"level {pct}%: done in {summary['minutes']} min -> {flow_path.name}", flush=True)

        cfg.write_provenance(
            FIGURE_ID,
            datasets=[DATASET],
            params={
                "level_pct": pct,
                "shuffle_seed": args.shuffle_seed,
                "source_sweep": sweep.sweep_id,
                "source_seed": seed,
                "task": args.task,
                "layer_key": layer_key,
                "max_epochs": int(level_cfg.optim.n_epochs),
                "run_id": run_id,
                **{f"{k}_key": v for k, v in data_cols.items()},
            },
            extra={**sweep.provenance(), "gex_shuffle": {"models_dir": str(models_dir), "project": wandb_project}},
            filename=f"gex_shuffle/provenance_gex_shuffle_{pct}.json",
        )

    done = sorted(int(p.stem.split("_")[-1]) for p in out_dir.glob("manifest_*.json"))
    print(f"\nlevels on disk in {out_dir}: {done}")


if __name__ == "__main__":
    main()
