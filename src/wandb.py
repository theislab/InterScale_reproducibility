import wandb
import pandas as pd
import numpy as np

# plotting libraries
import seaborn as sns
import matplotlib.pyplot as plt
from statsmodels.nonparametric.smoothers_lowess import lowess

import os
from pathlib import Path

import torch
import yaml
import scanpy as sc

import interscale
from yacs.config import CfgNode as CN

from interscale.config import load_config
from interscale.config.sweep import apply_sweep_config
from interscale.tl.utils import get_model_filename_prefix

# One source of truth for where the sweeps live. `Wandb_evaluation` used to hardcode the pair
# inline, which meant an analysis loading checkpoints back out of a sweep had to repeat it.
WANDB_ENTITY = "francesca-drummer"
WANDB_SWEEP_PROJECT = "InterScale_hyperparameter_sweep"


def _mask_cfg(run, key, legacy_key=None):
    """Read a dataset masking setting off a wandb run, whether or not the sweep varied it.

    wandb stores two views of the config. A sweep parameter appears as a FLAT dotted key
    (``dataset.mask_percentage``) carrying that trial's value. Everything else appears in the
    NESTED dict logged by ``main_sweep.py``'s ``wandb.init(config=cfg)``, which runs after the
    registry pair is resolved but before the trial is applied -- so a value that comes from a task
    file rather than from the sweep (``node_reg_genemask``'s ``mask_strategy: gene``, say) is only
    ever in the nested copy.

    Checking the flat key alone reported every gene-masking run as ``mask_strategy: node``, and
    left the rate ``None`` for any sweep that did not pin it. ``legacy_key`` covers sweeps
    registered before ``pct_mask_nodes`` was split into strategy + percentage.

    KNOWN GAP: an ARM sweep (``mask_granularity_legnini.yaml``) varies these through its ``arms:``
    block, which is expanded inside the trial and never round-trips through wandb -- only the arm
    NAME does, as ``run.config["arm"]``. Both views therefore show the arm-less base config for
    every trial, so these two columns are the same for all of them and are NOT the trial's real
    setting. Group an arm sweep by ``arm`` and read the rate off the yaml.
    """
    nested = run.config.get("dataset") or {}
    for candidate in (key, legacy_key):
        if candidate is None:
            continue
        if (flat := run.config.get(f"dataset.{candidate}")) is not None:
            return flat
        if (value := nested.get(candidate)) is not None:
            return value
    return None


class Wandb_evaluation():
    
    def __init__(self, model, sweep_id, local_component: bool, global_component: bool, sweep_goal: str, classes: list,
                 entity: str = WANDB_ENTITY, project: str = WANDB_SWEEP_PROJECT):
        """
        model: str
            Model name, e.i. InterScale, GCN, ...
        sweep_id: str
            ID from WandB run
        local_component: bool
            Whether local component is used or not
        global_component: bool
            Whether global component is used or not
        sweep_goal: robustenss, parameter
        calsses: list of class names
        entity, project: str
            WandB entity/project the sweep belongs to
        """
        self.model = model
        self.sweep_id = sweep_id
        self.sweep_goal = sweep_goal
        self.classes = classes

        api = wandb.Api()
        self.entity, self.project = entity, project

        # Get all runs associated with the sweep
        sweep_runs = api.sweep(f"{self.entity}/{self.project}/{self.sweep_id}").runs

        data = []
        for run in sweep_runs:
            if run.state == 'finished':
                self.prediction_task = run.config['dataset']['prediction_task']
                self.prediction_level = run.config['dataset']['prediction_level']
                self.model_name = ""
                if local_component:
                    lc_name = run.config['model']['local_component']['name']
                    self.model_name += f'{lc_name}_'
                if global_component:
                    gc_name = run.config['model']['global_component']['name']
                    self.model_name += f'{gc_name}_'
                    
                run_data = {
                    "id": run.id,
                    "name": run.name,
                    "seed": run.config.get("optim.seed", None),
                    "state": run.state,  # finished, running, failed
                    # Kept under its original name: ~20 groupby/filter/plot sites in this file and
                    # in other notebooks key on the "pct_mask_nodes" COLUMN, so renaming it would
                    # break them. The interscale config key it reads was split into
                    # dataset.mask_strategy + dataset.mask_percentage, hence the fallback -- new
                    # sweeps carry the new key, sweeps registered before the split the old one.
                    #
                    # Read it together with mask_strategy: under "gene" this is a fraction of each
                    # cell's GENES, not a fraction of the cells, so the two are not comparable at
                    # equal values.
                    # `mask_percentage` is the honest name: mask_strategy says what a masked
                    # UNIT is, so this is a fraction of the cells under "node" and a fraction of
                    # every cell's genes under "gene". The two are NOT comparable at equal values.
                    "mask_percentage": _mask_cfg(run, "mask_percentage", "pct_mask_nodes"),
                    "mask_strategy": _mask_cfg(run, "mask_strategy"),
                    # Deprecated alias, same values. Kept only because ~20 groupby/filter/plot
                    # sites in this file and in other notebooks key on this column name. Do not
                    # read it as "percent of nodes" -- for a gene-masked run it is percent of
                    # genes, which is exactly the misreading the name invites. Prefer
                    # `mask_percentage`, and read it next to `mask_strategy`.
                    "pct_mask_nodes": _mask_cfg(run, "mask_percentage", "pct_mask_nodes"),
                    "radius": run.config.get("dataset.spatial_neigbors_kwargs.radius", None),
                    "decoder_type": run.config.get("model.decoder.type", None),
                    "runtime_seconds": run.summary.get("_runtime", None),
                    "total_parameters": run.summary.get("total_parameters", None),
                }
                if 'regression' in self.prediction_task:
                    run_data.update({
                        "test_r2": run.summary.get("test_r2", None),
                        "test_pearson_corr": run.summary.get("test_pearson_corr", None),
                    })
                elif 'classification' in self.prediction_task:
                    num_classes = run.config['dataset']['num_classes']
                    run_data.update({
                        "test_acc": run.summary.get("test_accuracy", None),
                        "test_f1_micro": run.summary.get("test_f1_micro", None),
                        "test_f1_macro": run.summary.get("test_f1_macro", None)
                    })
                    for class_idx in classes:
                        run_data[f'test_f1_class_{class_idx}'] = run.summary.get(f"test_f1_{class_idx}", None)
        
                if 'graph' in self.prediction_task:
                    run_data.update({
                        "split_key": run.config.get("dataset.split_key", None),
                    })
                if sweep_goal == 'hyperparameter':
                    self.hyperparameters = ["n_embed", "lr", "lr_warmup", "wd", "batch_size", "pct_mask_nodes"]
                    run_data.update({
                        "n_embed": run.config.get("model.n_embed", None),
                        "lr": run.config.get("optim.lr", None),
                        "wd": run.config.get("optim.wd", None),
                        "lr_warmup": run.config.get("optim.lr_warmup", None),
                        "batch_size": run.config.get("dataset.batch_size", None),
                        "seed": run.config['optim']['seed'], #overwrite because not variable
                        "radius": run.config['dataset']['spatial_neigbors_kwargs']['radius'], #overwrite because not variable
                    }),
                    if local_component:
                        self.local_component_params = ["LC_num_layers", "LC_hidden_dim", "LC_dropout"]
                        run_data.update({
                            "LC_num_layers": run.config.get("model.local_component.parameters.num_layers", None),
                            "LC_hidden_dim": run.config.get("model.local_component.parameters.hidden_dim", None),
                            "LC_dropout": run.config.get("model.local_component.parameters.dropout_local", None),
                        })
                    if global_component:
                        self.global_component_params = ["GC_n_heads", "GC_num_layers", "GC_dim_feedforward", "GC_hidden_dim", "GC_dropout"]
                        run_data.update({
                            "GC_n_heads": run.config.get("model.global_component.parameters.n_heads", None),
                            "GC_num_layers": run.config.get("model.global_component.parameters.num_layers", None),
                            "GC_dim_feedforward": run.config.get("model.global_component.parameters.dim_feedforward", None),
                            "GC_hidden_dim": run.config.get("model.global_component.parameters.hidden_dim", None),
                            "GC_dropout": run.config.get("model.global_component.parameters.dropout_global", None),
                        })
                
                data.append(run_data)
        self.df = pd.DataFrame(data)

    @classmethod
    def from_dataframe(cls, df, model, sweep_id, sweep_goal, classes,
                       model_name="", prediction_task=None, prediction_level=None):
        """
        Rebuild an evaluation from an already downloaded run table, without
        contacting WandB. Used by the figure scripts to regenerate plots offline
        from the cached CSVs (see scripts/graph_classification/).
        """
        obj = cls.__new__(cls)  # bypass __init__, which queries the WandB API
        obj.model = model
        obj.sweep_id = sweep_id
        obj.sweep_goal = sweep_goal
        obj.classes = classes
        obj.model_name = model_name
        obj.prediction_task = prediction_task
        obj.prediction_level = prediction_level
        obj.entity = obj.project = None
        obj.df = df
        return obj

    def filter_runs(self, df=None, exclude_parameters=None):
        """
        Filter out runs based on specific parameter values.
        
        Parameters:
        -----------
        df : pandas.DataFrame, optional
            DataFrame to filter. If None, uses self.df
        exclude_parameters : dict, optional
            Dictionary where keys are column names and values are lists of values to exclude.
            Example: {"radius": [0], "pct_mask_nodes": [0.5, 0.8]}
        
        Returns:
        --------
        pandas.DataFrame
            Filtered DataFrame with specified parameter values removed.
        """
        if df is None:
            df = self.df.copy()
        
        if exclude_parameters is None:
            return df
        
        mask = pd.Series(True, index=df.index)
        for param, values in exclude_parameters.items():
            if param in df.columns:
                mask &= ~df[param].isin(values)
            else:
                print(f"Warning: parameter '{param}' not found in DataFrame columns")
        
        return df[mask]
    
    def get_dataframe(self):
        return self.df
    
    def get_mean_and_std(self):
        # Compute mean and standard deviation
        if self.prediction_task == 'regression':
            return self.df.groupby(["pct_mask_nodes", "radius"],  dropna=False).agg(
                mean_test_r2=("test_r2", "mean"),
                std_test_r2=("test_r2", "std"),
                mean_test_pearson=("test_pearson_corr", "mean"),
                std_test_pearson=("test_pearson_corr", "std"),
                mean_run_time=("runtime_seconds", "mean"),
                std_run_time=("runtime_seconds", "std"),
            ).reset_index()
        elif self.prediction_task == 'classification':
            return self.df.groupby(["pct_mask_nodes", "radius"],  dropna=False).agg(
                mean_test_acc=("test_acc", "mean"),
                std_test_acc=("test_acc", "std"),
                mean_test_f1_class_0=(f"test_f1_class_{self.classes[0]}", "mean"),
                std_test_f1_class_0=(f"test_f1_class_{self.classes[0]}", "std"),
                mean_test_f1_class_1=(f"test_f1_class_{self.classes[1]}", "mean"),
                std_test_f1_class_1=(f"test_f1_class_{self.classes[1]}", "std"),
            ).reset_index()
        else:
            raise ValueError(f"sweep_goal must be 'classification' or 'regression', got '{self.sweep_goal}'")


    def get_best_run_id(self, metric: str = 'test_acc', maximize: bool = True):
        """
        Get the run ID with the best performance for a given metric.
        
        Parameters:
        -----------
        metric : str
            Column name in self.df to evaluate (e.g., 'test_acc', 'test_r2', 'test_f1_micro/avg')
        maximize : bool, optional (default=True)
            If True, returns the run with the highest metric value.
            If False, returns the run with the lowest metric value (useful for loss metrics).
        
        Returns:
        --------
        str
            The run ID of the best performing run.
        
        Raises:
        -------
        ValueError
            If the metric is not found in the DataFrame columns.
        """
        if metric not in self.df.columns:
            raise ValueError(f"Metric '{metric}' not found in DataFrame. Available columns: {list(self.df.columns)}")
        
        # Drop rows with NaN values for the metric
        valid_df = self.df.dropna(subset=[metric])
        
        if len(valid_df) == 0:
            raise ValueError(f"No valid (non-NaN) values found for metric '{metric}'")
        
        if maximize:
            best_idx = valid_df[metric].idxmax()
        else:
            best_idx = valid_df[metric].idxmin()
        
        best_run_id = valid_df.loc[best_idx, 'id']
        best_value = valid_df.loc[best_idx, metric]
        
        print(f"Best run for {metric}: {best_run_id} (value: {best_value:.4f})")
        
        return best_run_id

    
    def summary_df(self, df, metric, decoder_type = "linear"):
        """
        metric: str - column in df
        """
        # Filter data for linear and non-linear decoder types
        decoder_df = df[df["decoder_type"] == "linear"]
    
        # Group by radius and pct_mask_modes, then compute mean & std across seeds for linear
        decoder_summary_df = decoder_df.groupby(["radius", "pct_mask_nodes"]).agg(
            mean_test_r2=(metric, "mean"),
            std_test_r2=(metric, "std"),
            mean_run_time=("runtime_seconds", "mean"),
            std_run_time=("runtime_seconds", "std"),
        ).reset_index()
    
        # Display the tables for linear and non-linear decoders
        print(f"{decoder_type} Decoder Summary ({metric}:")
        print(decoder_summary_df)
        return decoder_summary_df
    
    def plot_robustness(self, metric="test_r2", save_path = None, dropna=True):
        """
        Plots the robustness of a model's performance across different radii and 
        percentages of masked nodes.
    
        Parameters:
        -----------
        df : pandas.DataFrame
            A DataFrame containing columns 'radius', 'pct_mask_nodes', and the specified metric.
        metric : str, optional (default="test_r2")
            The metric to plot on the y-axis. Can be "test_r2" for model performance 
            or "runtime_seconds" for computational cost.
    
        Returns:
        --------
        None
            Displays a line plot showing how the specified metric changes with radius 
            and percentage of masked nodes.
    
        Notes:
        ------
        - If metric is "test_r2", the y-axis is limited to [0, 1] and labeled "Mean Test R² Score".
        - If metric is "runtime_seconds", the y-axis is limited to [0, 1500] and labeled "Mean runtime in seconds".
        - The standard deviation is shown as a shaded region.
        """
        df = self.df.dropna(subset=["radius", "pct_mask_nodes"]) if dropna else self.df
    
        plt.figure(figsize=(4, 6))
        sns.lineplot(
            data=df,
            x="radius",
            y=metric,
            hue="pct_mask_nodes",
            marker="o",
            palette="coolwarm",
            errorbar=("sd")
        )
        
        # Formatting
        plt.xlabel("Radius")
        plt.legend(title="Pct Mask Nodes")
        if metric == "runtime_seconds":
            plt.ylim(0, 5000)  # Set y-axis range
            plt.ylabel("Mean runtime in seconds")
        else:
            plt.ylim(0, 1.2)  # Set y-axis range
            plt.ylabel(f"Mean {metric} Score")
        plt.grid(True)
        plt.legend(loc='upper left', bbox_to_anchor=(1, 1))

        if save_path is not None:
            plt.savefig(os.path.join(save_path, f'{self.model_name}_{self.prediction_level}_{self.prediction_task}_radius_vs_{metric}.jpg'), dpi=1200)
        
        # Show the plot
        plt.show()
    
    def plot_parameter_space(self, 
                             metric: str = 'test_r2', 
                             relevant_params = [], 
                             save_path: str = None,
                             exclude_parameters: None | dict = None
        ):
        """Plot the total number of model parameters as a function of performance.

        relevant_params: List
            If List is not empty, plot the relevant model or optim parameters. For example, select any of the self.hyperparameter lists saved in the initialization.
        """
        assert metric in self.df.columns.values

        plot_df = self.filter_runs(exclude_parameters=exclude_parameters)
    
        # Apply LOWESS smoothing
        smoothed = lowess(plot_df[metric], plot_df['total_parameters'], frac=0.4)  # frac controls smoothness
        # Create scatterplot with trend line
        plt.figure(figsize=(8, 6))
        sns.scatterplot(x='total_parameters', y=metric, data=plot_df, label='Data Points')
        
        # Plot smoothed trend
        plt.plot(smoothed[:, 0], smoothed[:, 1], color='red', label='LOWESS Curve')
        
        # Labels and title
        plt.xlabel("Total Parameters")
        plt.ylabel(f"{metric}")
        plt.title(f"Trend of {metric} with Increasing Parameters")
        
        if save_path is not None:
            plt.savefig(os.path.join(save_path, f'{self.model_name}_{self.prediction_level}_{self.prediction_task}_nr_params_vs_{metric}.jpg'), dpi=1200)
        
        plt.show()

        # Plot relevant parameters in subplots
        if len(relevant_params) > 0:
            n_params = len(relevant_params)
            n_cols = min(4, n_params)
            n_rows = (n_params + n_cols - 1) // n_cols  # ceiling division
            
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows))
            axes = np.atleast_1d(axes).flatten()  # ensure axes is always a flat array
            
            for i, param in enumerate(relevant_params):
                sns.regplot(x=param, y=metric, data=plot_df, ax=axes[i], scatter_kws={'alpha': 0.6})
                axes[i].set_xlabel(param)
                axes[i].set_ylabel(metric)
                axes[i].set_title(f'{param} vs {metric}')
            
            # Hide unused subplots
            for j in range(i + 1, len(axes)):
                axes[j].set_visible(False)
            
            plt.tight_layout()
            
            if save_path is not None:
                fig.savefig(os.path.join(save_path, f"{self.model_name}_{self.prediction_level}_{self.prediction_task}_relevantParams_vs_{metric}.jpg"), dpi=1200)
            
            plt.show()
    
        if save_path is not None:
            print(f'Saved figures to {save_path}')

    def load_model(self, best_run_id: str, adata = None):
        """Load best model artifact from WandB according to metric."""
        
        # 1. Get best run and associated config
        api = wandb.Api()
        best_run = api.run(f"{self.entity}/{self.project}/{best_run_id}")
        config_dict = best_run.config
        
        cfg = CN(config_dict)
        cfg.optim.accelerator = 'cpu'
        cfg.model.decoder.dual_decoder = False
        cfg.model.global_component.parameters.type_gex_embedding = None
        cfg.freeze()  # Optional: make it immutable
        
        # 4. Download the model artifact
        artifact = list(best_run.logged_artifacts())[0]
        artifact_dir = artifact.download()
        print(f"Model artifact downloaded to: {artifact_dir}")

        if adata is None:
            adata = sc.read_h5ad(cfg.dataset.h5ad_data)
        
        # 5. Setup AnnData
        interscale.model.CombinedModel._setup_anndata(
            adata=adata, 
            prediction_task=cfg.dataset.prediction_task, 
            layer_key=cfg.dataset.layer_key, 
            sample_key_list=cfg.dataset.sample_key, 
            prediction_obs=cfg.dataset.prediction_obs, 
            group_key=cfg.dataset.group_label, 
            view_registry=False
        )
        
        # 6. Load model from the artifact directory
        combined_model = interscale.model.CombinedModel.load(
            artifact_dir,
            adata, 
            cfg= cfg,
            model_name = f"{artifact_dir}/model",
            local_component=True, 
            global_component=True, 
            wandb_save=False
        )
        
        print(f"Model loaded successfully from run: {best_run_id}")

        return combined_model, cfg, adata

    def export_config_to_yaml(self, best_run_id: str, save_path="best_config.yaml"):
        """Export the best run's config to a YAML file for training with the best hyperparameters.

        Uses all InterScale config variables (wandb, model, optim, dataset,
        local/global component parameters) and writes a single YAML that can be
        loaded with load_config_from_yaml() for training.

        Parameters
        ----------
        metric : str, optional
            Metric to select the best run (e.g. 'test_acc', 'test_r2'). Best = max.
        save_path : str, optional
            Path for the output YAML file.

        Returns
        -------
        str
            Path to the saved YAML file.
        """
        api = wandb.Api()
        best_run = api.run(f"{self.entity}/{self.project}/{best_run_id}")
        cfg = config_from_wandb_run(best_run, save_yaml_path=save_path)
        print(f"Config saved to {save_path}")
        return save_path


# ----------------------------------------------------------------------------------------------
# loading a sweep's checkpoints back out of wandb
# ----------------------------------------------------------------------------------------------
#
# `WandbLogger(log_model=True)` in train/_training.py uploads each run's best checkpoint as the
# artifact `model-<run_id>`, aliased `best`, whose single file is `model.ckpt`. That upload is the
# only copy that survives the `model.save` directory being cleaned up or moved -- which is what
# happened to legnini23_revision/seed_stability_{cell,gene}/ -- so an analysis that loads trained
# models is more reproducible reading them from the sweep than from a path.

# Flat keys a sweep may vary that must NOT be compared against the config an analysis builds:
# model.save is wherever the training job wrote, which is deliberately not where we read from.
_UNCHECKED_SWEEP_KEYS = {"model.save"}

# The artifact's one file, and the name CombinedModel.load looks for first in a directory.
_CKPT_FNAME, _PT_FNAME = "model.ckpt", "model.pt"


def _ckpt_to_state_dict_pt(ckpt_dir) -> Path:
    """Rewrite a downloaded Lightning ``model.ckpt`` as the ``model.pt`` ``model.save()`` writes.

    Both formats keep the weights under ``SAVE_KEYS.MODEL_STATE_DICT_KEY`` ("state_dict"), so
    this changes nothing about the model -- it only drops the trainer bookkeeping Lightning
    stores alongside it. That matters because torch >= 2.6 defaults ``torch.load`` to
    ``weights_only=True``: a file holding nothing but tensors still loads, while the Lightning
    checkpoint raises

        UnpicklingError: Unsupported global: GLOBAL numpy._core.multiarray.scalar

    on the numpy scalars in that bookkeeping. ``CombinedModel.load`` does its own ``torch.load``
    and cannot be told otherwise, so the conversion happens here instead -- once per run,
    cached next to the download, which also fixes the artifacts downloaded by earlier notebooks.

    ``weights_only=False`` unpickles arbitrary objects. It is used on exactly one file: a
    checkpoint our own training runs uploaded to our own wandb project.
    """
    ckpt_dir = Path(ckpt_dir)
    pt_path, ckpt_path = ckpt_dir / _PT_FNAME, ckpt_dir / _CKPT_FNAME

    if pt_path.exists():
        return pt_path
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"artifact at {ckpt_dir} holds neither {_PT_FNAME} nor {_CKPT_FNAME}"
        )

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    # Written via a temporary name: a half-written model.pt would be cached and then fail every
    # later run with a torch deserialisation error instead of re-converting.
    tmp_path = pt_path.with_name(_PT_FNAME + ".partial")
    torch.save({"state_dict": checkpoint["state_dict"]}, tmp_path)
    tmp_path.replace(pt_path)
    print(f"converted {ckpt_path.name} -> {pt_path}")
    return pt_path


def _cfg_lookup(cfg, dotted: str):
    """``(value, found)`` for a dotted key in a yacs config, without raising on a missing node."""
    node = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None, False
        node = node[part]
    return node, True


def assert_cfg_matches_run(cfg, run, local_component: bool = True, global_component: bool = True):
    """Raise unless ``cfg`` is the config this wandb run trained with.

    Loading off disk, the checkpoint FILENAME carried the dataset, task and seed, so a config
    that did not describe the checkpoint picked the wrong file or no file at all. Every artifact
    is called ``model.ckpt``, so that check is gone: the run id is the only thing tying a
    checkpoint to a seed, and a seed -> run_id mix-up would load silently.

    Two things are compared:

    * ``run.summary["checkpoint_prefix"]`` -- written by ``main_sweep.py`` *after*
      ``apply_sweep_config``, so it is the trial's own
      ``dataset.name``/task/level/seed/components/dual_decoder. Absent on sweeps that predate
      that summary key, in which case it is skipped.
    * every FLAT dotted key in ``run.config``, i.e. exactly the parameters the sweep varied.
      This is what catches a pinned value that the analysis config failed to reapply --
      ``dataset.mask_percentage`` 0.25 against the task file's 0.5, say, which changes no tensor
      shape and so would otherwise load happily and mislabel the result.

    The nested ``run.config`` blob is NOT usable for this: ``wandb.init(config=cfg)`` runs before
    ``apply_sweep_config``, so it is the base config for every trial of the sweep.
    """
    expected_prefix = run.summary.get("checkpoint_prefix")
    actual_prefix = get_model_filename_prefix(cfg, local_component, global_component)
    if expected_prefix and expected_prefix != actual_prefix:
        raise ValueError(
            f"cfg does not describe run {run.id}: it builds checkpoint prefix\n"
            f"  {actual_prefix}\nbut that run wrote\n  {expected_prefix}\n"
            f"Check dataset/task and optim.seed."
        )

    mismatched = []
    for key, trial_value in run.config.items():
        if "." not in key or key in _UNCHECKED_SWEEP_KEYS:
            continue
        cfg_value, found = _cfg_lookup(cfg, key)
        if found and cfg_value != trial_value:
            mismatched.append(
                f"  {key}: cfg has {cfg_value!r}, run {run.id} trained with {trial_value!r}"
            )
    if mismatched:
        raise ValueError(
            "cfg does not match the sweep parameters run "
            f"{run.id} trained with:\n" + "\n".join(mismatched)
        )


def _resolve_sweep_run_ids(api, sweep_id, entity, project):
    """``{seed: run_id}`` for a seed sweep's finished runs.

    The seed is read off the FLAT ``run.config["optim.seed"]``. The nested copy is the base
    config for every trial (seed 44 throughout, on these sweeps) because ``wandb.init`` runs
    before ``apply_sweep_config``.
    """
    resolved = {}
    for run in api.sweep(f"{entity}/{project}/{sweep_id}").runs:
        if run.state != "finished":
            continue
        seed = run.config.get("optim.seed")
        if seed is None:
            raise ValueError(
                f"run {run.id} of sweep {sweep_id} has no flat 'optim.seed'; it is not a "
                f"seed sweep, so pass run_ids={{seed: run_id}} explicitly"
            )
        if int(seed) in resolved:
            raise ValueError(
                f"sweep {sweep_id} has two finished runs for seed {seed} "
                f"({resolved[int(seed)]}, {run.id}); pass run_ids= to say which to use"
            )
        resolved[int(seed)] = run.id
    return resolved


# The top-level sections `wandb.init(config=cfg)` uploads. Checked rather than assumed: a run
# that is missing one of them would otherwise rebuild a config silently short of a whole
# section, and yacs only objects at the first attribute something reads -- somewhere far from
# here.
_CFG_SECTIONS = ("dataset", "model", "optim")


def cfg_from_run(run, models_dir=None, model_type: str = "CombinedModel"):
    """Rebuild the config a sweep trial trained with, from the wandb run alone.

    The registry route -- :func:`src.decoder_stability.build_cfg` -- resolves ``(dataset, task)``
    today and reapplies by hand whatever the sweep is known to have pinned. That is only correct
    while the caller knows the full pin list: the stage-2 seed sweeps pin 21 keys, and a config
    built from registry defaults plus ``optim.n_epochs`` describes a different model entirely
    (``n_embed`` 16 against 64, two GCN layers against one), which is what
    :func:`assert_cfg_matches_run` raises on. It is also only correct while the registry has not
    moved since training.

    Nothing has to be known here. wandb stores both halves of the config and between them they
    are the whole of it:

    * the NESTED dict, from ``main_sweep.py``'s ``wandb.init(config=cfg)`` -- the complete yacs
      config as resolved from the registry at TRAINING time, before the trial was applied. So it
      carries the base values (``optim.seed`` 44 for every run of the sweep, ``n_epochs`` 100)
      and everything the sweep never touched (``mask_strategy``, ``max_seq_len``, ``split_key``,
      ``dual_decoder``).
    * the FLAT dotted keys -- exactly the parameters the sweep varied, at this trial's values.

    Applying the second onto the first is what ``main_sweep.py`` itself did, through this same
    :func:`~interscale.config.sweep.apply_sweep_config`, so the result is the trial's config by
    construction rather than by reconstruction. Verified against the registry route on all five
    seeds of both ``pyao75av`` and ``wvnsqocz``: identical in every key but ``model.save``.

    Parameters
    ----------
    run
        A ``wandb.apis.public.Run``, e.g. ``wandb.Api().run(f"{entity}/{project}/{run_id}")``.
    models_dir
        Written to ``cfg.model.save``, with the trailing separator ``train/_training.py``'s
        string concatenation needs. Left alone when omitted, in which case the config keeps the
        path the TRAINING job wrote to -- which for these sweeps no longer exists, so pass the
        artifact cache when anything downstream is going to read it.
    model_type
        Only consulted by ``apply_sweep_config``, to drop component keys this model type lacks
        exactly as the training run dropped them.

    Notes
    -----
    An ARM sweep cannot be rebuilt this way. Its coupled values are expanded inside the trial and
    never round-trip through wandb -- only ``run.config["arm"]`` does -- so the nested copy is the
    arm-less base config and nothing here can tell. ``_mask_cfg`` documents the same gap.
    """
    raw = dict(run.config)
    nested = {k: v for k, v in raw.items() if "." not in k}
    flat = {k: v for k, v in raw.items() if "." in k}

    missing = [section for section in _CFG_SECTIONS if section not in nested]
    if missing:
        raise ValueError(
            f"run {run.id} did not upload a full config: no {missing} section(s), only "
            f"{sorted(nested)}. It predates `wandb.init(config=cfg)` in main_sweep.py, so the "
            f"config it trained with cannot be recovered from the run -- resolve it from the "
            f"registry instead (src.decoder_stability.build_cfg)."
        )

    cfg = CN(nested)
    if flat:
        # sweep_params=list(flat) rather than None: identical here, but it makes the call say
        # that these keys are the authoritative list, so one that the model type drops is
        # reported instead of quietly skipped.
        cfg, _ = apply_sweep_config(
            cfg, "hyperparmeter", flat, model_type=model_type, sweep_params=list(flat)
        )

    cfg.defrost()
    if models_dir is not None:
        cfg.model.save = str(models_dir).rstrip(os.sep) + os.sep
    cfg.freeze()
    return cfg


def sweep_cfg_builder(
    sweep_id: str,
    models_dir=None,
    *,
    run_ids=None,
    entity: str = WANDB_ENTITY,
    project: str = WANDB_SWEEP_PROJECT,
    model_type: str = "CombinedModel",
    api=None,
):
    """``seed -> cfg`` builder reading each trial's own config off the sweep.

    The companion of :func:`sweep_checkpoint_loader`, and meant to be used with it: that one
    supplies the ``load_model=`` hook of :func:`src.decoder_stability.run_seed_inference`, this
    one the ``cfg_for`` argument. Together they mean a seed-stability notebook names a set of
    trained models by ``SWEEP_ID`` and nothing else -- the weights, the metrics and the config
    all come from the same five runs, so none of the three can be swapped for another sweep's
    without the other two following.

    Every run is fetched once, here, rather than per ``cfg_for(seed)`` call: ``run_seed_inference``
    asks for each seed's config twice over, and the notebook asks again for ``cfg0``.

    Parameters
    ----------
    sweep_id
        The sweep whose runs hold the configs, e.g. ``"pyao75av"``.
    models_dir
        Passed to :func:`cfg_from_run` as ``cfg.model.save``; normally the artifact cache.
    run_ids
        ``{seed: run_id}``. Resolved from the sweep when omitted. Pass
        ``dict(zip(sweep_df["seed"].astype(int), sweep_df["id"]))`` -- the same mapping
        :func:`sweep_checkpoint_loader` is given -- to keep the two from resolving it twice and
        to guarantee they agree.
    """
    api = api or wandb.Api(timeout=60)

    if run_ids is None:
        run_ids = _resolve_sweep_run_ids(api, sweep_id, entity, project)
    else:
        run_ids = {int(seed): run_id for seed, run_id in run_ids.items()}
    if not run_ids:
        raise ValueError(f"sweep {entity}/{project}/{sweep_id} has no finished runs")

    cfgs = {
        seed: cfg_from_run(api.run(f"{entity}/{project}/{run_id}"), models_dir, model_type)
        for seed, run_id in run_ids.items()
    }

    def cfg_for(seed):
        seed = int(seed)
        if seed not in cfgs:
            raise KeyError(
                f"sweep {sweep_id} has no finished run for seed {seed}; it has {sorted(cfgs)}"
            )
        return cfgs[seed].clone()

    # Exposed so a notebook can print the mapping, or diff two seeds' configs.
    cfg_for.run_ids = dict(run_ids)
    cfg_for.cfgs = cfgs
    return cfg_for


def sweep_checkpoint_loader(
    sweep_id: str,
    artifact_dir,
    *,
    run_ids=None,
    entity: str = WANDB_ENTITY,
    project: str = WANDB_SWEEP_PROJECT,
    alias: str = "best",
    verify: bool = True,
    api=None,
):
    """``(adata, cfg, seed) -> CombinedModel`` loader reading a seed sweep's checkpoints from wandb.

    Drop-in for the ``load_model=`` hook of
    :func:`src.decoder_stability.run_seed_inference`, replacing a local ``models_dir``.

    Parameters
    ----------
    sweep_id
        The sweep whose runs hold the checkpoints, e.g. ``"ze40fzaz"``.
    artifact_dir
        Download cache, one subdirectory per run id -- the layout already under
        ``<project>/wandb_artifacts/``. wandb skips a file whose digest already matches, so
        re-running costs an API call per seed, not a download.
    run_ids
        ``{seed: run_id}``. Resolved from the sweep when omitted; pass
        ``dict(zip(sweep_df["seed"].astype(int), sweep_df["id"]))`` to reuse a
        :class:`Wandb_evaluation` dataframe instead of querying twice.
    alias
        Artifact alias. ``"best"`` is the checkpoint ``train()`` restored before
        ``trainer.validate()``, i.e. the one whose metrics the sweep reports.
    verify
        Check each ``cfg`` against its run before loading; see :func:`assert_cfg_matches_run`.

    Notes
    -----
    The seed is read off the FLAT ``run.config["optim.seed"]``. The nested copy is the base
    config for every trial (seed 44 throughout, on these sweeps) because ``wandb.init`` runs
    before ``apply_sweep_config``.
    """
    api = api or wandb.Api(timeout=60)
    artifact_dir = Path(artifact_dir)

    if run_ids is None:
        run_ids = _resolve_sweep_run_ids(api, sweep_id, entity, project)
    else:
        run_ids = {int(seed): run_id for seed, run_id in run_ids.items()}

    if not run_ids:
        raise ValueError(f"sweep {entity}/{project}/{sweep_id} has no finished runs")
    print(
        f"sweep {sweep_id}: "
        + ", ".join(f"seed {seed} -> {run_id}" for seed, run_id in sorted(run_ids.items()))
    )

    def load_from_sweep(adata, cfg, seed):
        seed = int(seed)
        if seed not in run_ids:
            raise KeyError(
                f"sweep {sweep_id} has no finished run for seed {seed}; it has {sorted(run_ids)}"
            )
        run_id = run_ids[seed]

        if verify:
            assert_cfg_matches_run(cfg, api.run(f"{entity}/{project}/{run_id}"))

        artifact = api.artifact(f"{entity}/{project}/model-{run_id}:{alias}", type="model")
        ckpt_dir = artifact.download(root=str(artifact_dir / run_id))
        _ckpt_to_state_dict_pt(ckpt_dir)

        # model_name="" makes load() look for <dir>/model.pt, which is the file the conversion
        # above just wrote. load() is a classmethod: it builds the model itself. It raises on a
        # state-dict mismatch rather than leaving the unmatched tensors randomly initialised, so
        # a cfg that does not describe the checkpoint cannot pass silently.
        return interscale.model.CombinedModel.load(
            dir_path=ckpt_dir,
            adata=adata,
            cfg=cfg,
            model_name="",
            local_component=True,
            global_component=True,
        )

    # Exposed so a notebook can print or assert on the mapping it is about to load.
    load_from_sweep.run_ids = dict(run_ids)
    return load_from_sweep


def set_plot_configs(BASE_DIR_REPO):
    # Load config
    with open(os.path.join(BASE_DIR_REPO, "figures/config.yml"), "r") as f:
        config = yaml.safe_load(f)
    
    general_config = config['plot_configs']['general']
    model_palette = config['palettes']['Models']
    
    # Apply general plot settings
    plt.rcParams['figure.dpi'] = general_config['dpi']
    plt.rcParams['savefig.dpi'] = general_config['dpi_save']
    plt.rcParams['font.family'] = general_config['font_family']
    plt.rcParams['font.size'] = 10

    return general_config, model_palette
    

def plot_f1_across_seeds(wandb_evaluations, 
                         radius, 
                         pct_mask_nodes, 
                         BASE_DIR_REPO, 
                         height=4,
                         aspect=0.7,
                        save_path = None,
                        dropna=True):
    """
    Plot mean and standard deviation of per-class F1 scores across seeds.
    Uses seaborn catplot with one facet per class and one bar per model.

    Parameters:
    -----------
    wandb_evaluations : list of Wandb_evaluation
        List of Wandb_evaluation instances, one per model
    radius : float or int or None
        Radius value to filter by. None matches the runs that have no radius
        (NaN), as in the graph-level sweeps.
    pct_mask_nodes : float or int or None
        Percentage of masked nodes to filter by; None matches NaN.
    dropna : bool, optional
        Drop runs with NaN radius/pct_mask_nodes before filtering (default True).
        Set False when radius or pct_mask_nodes is None.
    config_path : str, optional
        Path to config.yml file (default: 'config.yml')
    height : float, optional
        Height of each facet in inches (default: 4)
    aspect : float, optional
        Aspect ratio of each facet (default: 0.7)
    save_path: str
        Path name from repo to save the plot. 
    
    Returns:
    --------
    g : seaborn FacetGrid
        The catplot object
    stats_df : pd.DataFrame
        DataFrame with mean and std for each class and model
    plot_data : pd.DataFrame
        Long-form data used for plotting
    """
    general_config, model_palette = set_plot_configs(BASE_DIR_REPO)

    # Process each Wandb_evaluation instance
    all_data = []
    model_names = []
    
    for wandb_eval in wandb_evaluations:
        model_name = wandb_eval.model
        df = wandb_eval.df.dropna(subset=["radius", "pct_mask_nodes"]) if dropna else wandb_eval.df
        classes = wandb_eval.classes

        model_names.append(model_name)

        # Filter by specified parameters; None means "the runs without this
        # parameter" (NaN), which is how the graph-level sweeps store radius.
        mask_radius = df['radius'].isna() if radius is None else df['radius'] == radius
        mask_pct = (df['pct_mask_nodes'].isna() if pct_mask_nodes is None
                    else df['pct_mask_nodes'] == pct_mask_nodes)
        df_filtered = df[mask_radius & mask_pct].copy()

        if df_filtered.empty:
            print(f"Warning: No data found for {model_name} with radius={radius}, pct_mask_nodes={pct_mask_nodes}")
            continue
        
        # Identify F1 score columns
        f1_cols = [col for col in df_filtered.columns if col.startswith('test_f1_class_')]
        
        if not f1_cols:
            raise ValueError(f"No 'test_f1_class_*' columns found in {model_name}")
        
        # Add model label
        df_filtered['model'] = model_name
        
        # Collect the data
        all_data.append(df_filtered)
    
    if not all_data:
        raise ValueError("No data found matching the specified parameters")
    
    # Combine all dataframes
    combined_df = pd.concat(all_data, ignore_index=True)
    
    # Identify F1 columns
    f1_cols = [col for col in combined_df.columns if col.startswith('test_f1_class_')]
    
    # Reshape to long format for seaborn
    plot_data = combined_df.melt(
        id_vars=['model'],
        value_vars=f1_cols,
        var_name='class',
        value_name='f1_score'
    )
    
    # Clean up class names
    plot_data['class'] = plot_data['class'].str.replace('test_f1/class_', '')
    
    # Calculate statistics for reference
    stats_df = plot_data.groupby(['model', 'class'])['f1_score'].agg([
        ('mean', 'mean'),
        ('std', 'std'),
        ('n_seeds', 'count')
    ]).reset_index()

    print(stats_df)
    
    # Create color palette based on model names from config
    palette = []
    for model_name in model_names:
        if model_name in model_palette:
            palette.append(model_palette[model_name])
        else:
            print(f"Warning: Model '{model_name}' not found in config palette. Using default color.")
            palette.append(None)
    
    # If all models are in config, use the palette; otherwise let seaborn handle it
    use_palette = palette if all(c is not None for c in palette) else None
    
    # Create the catplot
    g = sns.catplot(
        data=plot_data,
        kind="bar",
        x="class",
        y="f1_score",
        hue="model",
        height=height,
        aspect=aspect,
        errorbar="sd",  # Standard deviation error bars
        capsize=0.1,
        edgecolor="black",
        linewidth=1.0,
        alpha=0.8,
        palette=use_palette,
        legend=False
    )
    
    # Customize the plot with config settings
    g.set_axis_labels(
        "Model", 
        "Test F1 Score", 
        fontsize=general_config['legend_fontsize'],
        fontweight=general_config['legend_fontweight']
    )
    g.set_titles(
        "Class: {col_name}", 
        fontsize=general_config['title_fontsize'],
        fontweight=general_config['title_fontweight']
    )
    
    # Set y-axis limits and grid
    for ax in g.axes.flat:
        ax.set_ylim([0, 1.2])
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.set_axisbelow(True)
    
    # Rotate x-axis labels if needed
    for ax in g.axes.flat:
        ax.tick_params(axis='x', rotation=45)
        for label in ax.get_xticklabels():
            label.set_ha('right')
    
    # Overall title
    g.fig.suptitle(
        f'F1 Scores Across Seeds (radius={radius}, pct_mask={pct_mask_nodes})',
        fontsize=general_config['title_fontsize'],
        fontweight=general_config['title_fontweight'],
        y=1.02
    )
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(
            os.path.join(BASE_DIR_REPO, 'figures/', f'{save_path}.jpg'),
            dpi=300, bbox_inches='tight'
        )
    
    plt.show()
    
    return g, stats_df, plot_data

def plot_class_f1_comparison(wandb_evaluations, radius=None, pct_mask_nodes=None, BASE_DIR_REPO=None,
                              save_path=None, figsize=(10, 6)):
    """
    Plot class-specific F1 scores as grouped barplot comparing multiple models across seeds.
    
    Parameters:
    -----------
    wandb_evaluations : list of Wandb_evaluation
        List of Wandb_evaluation instances, one per model
    radius : float or int, optional
        Radius value to filter by (if None, uses all data)
    pct_mask_nodes : float or int, optional
        Percentage of masked nodes to filter by (if None, uses all data)
    save_path : str, optional
        Path to save the figure
    figsize : tuple, optional
        Figure size (default: (10, 6))
    palette : dict or list, optional
        Color palette for models
    
    Returns:
    --------
    fig, ax : matplotlib figure and axes
    stats_df : pd.DataFrame with mean and std for each class and model
    """
    general_config, model_palette = set_plot_configs(BASE_DIR_REPO)
    
    all_data = []
    
    for wandb_eval in wandb_evaluations:
        df = wandb_eval.df.copy()
        classes = wandb_eval.classes
        model_name = wandb_eval.model
        
        # Apply filters if specified
        if radius is not None:
            df = df[df['radius'] == radius]
        if pct_mask_nodes is not None:
            df = df[df['pct_mask_nodes'] == pct_mask_nodes]
        
        if df.empty:
            print(f"Warning: No data for {model_name} with specified filters")
            continue
        
        # Get F1 columns
        f1_cols = [f'test_f1_class_{c}' for c in classes]
        existing_cols = [c for c in f1_cols if c in df.columns]
        
        if not existing_cols:
            print(f"Warning: No F1 columns found for {model_name}")
            continue
        
        # Reshape to long format
        plot_df = df.melt(
            id_vars=['seed'] if 'seed' in df.columns else [],
            value_vars=existing_cols,
            var_name='class',
            value_name='f1_score'
        )
        plot_df['class'] = plot_df['class'].str.replace('test_f1_class_', '')
        plot_df['model'] = model_name
        all_data.append(plot_df)
    
    if not all_data:
        raise ValueError("No valid data found for any model")
    
    combined_df = pd.concat(all_data, ignore_index=True)
    
    # Calculate statistics
    stats_df = combined_df.groupby(['model', 'class'])['f1_score'].agg([
        ('mean', 'mean'),
        ('std', 'std'),
        ('n_seeds', 'count')
    ]).reset_index()
    
    # Create plot
    fig, ax = plt.subplots(figsize=figsize)
    
    sns.barplot(
        data=combined_df,
        x='class',
        y='f1_score',
        hue='model',
        errorbar='sd',
        capsize=0.1,
        edgecolor='black',
        linewidth=1.0,
        alpha=0.8,
        palette=model_palette,
        ax=ax
    )
    
    ax.set_xlabel('Class', fontsize=12, fontweight='bold')
    ax.set_ylabel('F1 Score', fontsize=12, fontweight='bold')
    
    title = 'Class F1 Scores Comparison Across Seeds'
    if radius is not None or pct_mask_nodes is not None:
        filters = []
        if radius is not None:
            filters.append(f'radius={radius}')
        if pct_mask_nodes is not None:
            filters.append(f'pct_mask={pct_mask_nodes}')
        title += f' ({", ".join(filters)})'
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)
    ax.legend(title='Model', loc='upper right', framealpha=0.9)
    
    # Rotate x labels if many classes
    if len(combined_df['class'].unique()) > 5:
        plt.xticks(rotation=45, ha='right')
    
    plt.tight_layout()
    
    if save_path is not None:
        plt.savefig(
            os.path.join(BASE_DIR_REPO, '{}.jpg'),
            dpi=300, bbox_inches='tight'
        )
    
    plt.show()
    
    print("\nStatistics Summary:")
    print(stats_df.to_string(index=False))
    
    return fig, ax, stats_df

def plot_class_f1_robustness(wandb_evaluations, class_idx, pct_mask_nodes=None, BASE_DIR_REPO=None, y_max='auto',
                              save_path=None, figsize=(8, 6)):
    """
    Plot class-specific F1 score robustness across radius, comparing multiple models.
    
    Parameters:
    -----------
    wandb_evaluations : list of Wandb_evaluation
        List of Wandb_evaluation instances, one per model
    class_idx : str or int
        Class index to plot F1 for
    pct_mask_nodes : float or int, optional
        Percentage of masked nodes to filter by (if None, uses all data)
    BASE_DIR_REPO : str, optional
        Base directory for config files
    save_path : str, optional
        Path to save the figure
    figsize : tuple, optional
        Figure size (default: (8, 6))
    
    Returns:
    --------
    fig, ax : matplotlib figure and axes
    stats_df : pd.DataFrame with mean and std for each radius and model
    """
    general_config, model_palette = set_plot_configs(BASE_DIR_REPO)
    
    all_data = []
    
    for wandb_eval in wandb_evaluations:
        df = wandb_eval.df.copy()
        model_name = wandb_eval.model
        
        # Apply filter if specified
        if pct_mask_nodes is not None:
            df = df[df['pct_mask_nodes'] == pct_mask_nodes]
        
        if df.empty:
            print(f"Warning: No data for {model_name} with specified filters")
            continue
        
        # Get F1 column for specified class
        f1_col = f'test_f1_class_{class_idx}'
        
        if f1_col not in df.columns:
            print(f"Warning: {f1_col} not found for {model_name}")
            continue
        
        plot_df = df[['radius', 'seed', f1_col]].copy() if 'seed' in df.columns else df[['radius', f1_col]].copy()
        plot_df = plot_df.rename(columns={f1_col: 'f1_score'})
        plot_df['model'] = model_name
        all_data.append(plot_df)
    
    if not all_data:
        raise ValueError("No valid data found for any model")
    
    combined_df = pd.concat(all_data, ignore_index=True)
    
    # Calculate statistics
    stats_df = combined_df.groupby(['model', 'radius'])['f1_score'].agg([
        ('mean', 'mean'),
        ('std', 'std'),
        ('n_seeds', 'count')
    ]).reset_index()
    
    # Create plot
    fig, ax = plt.subplots(figsize=figsize)
    
    sns.lineplot(
        data=combined_df,
        x='radius',
        y='f1_score',
        hue='model',
        marker='o',
        errorbar='sd',
        palette=model_palette,
        ax=ax
    )
    
    ax.set_xlabel('Radius', fontsize=12, fontweight='bold')
    ax.set_ylabel('F1 Score', fontsize=12, fontweight='bold')
    
    title = f'Class {class_idx} F1 Robustness Across Models'
    if pct_mask_nodes is not None:
        title += f' (pct_mask={pct_mask_nodes})'
    
    ax.set_title(title, fontsize=14, fontweight='bold')

    # Set y-axis limits
    if y_max == 'auto':
        y_max_val = combined_df['f1_score'].max() + 0.2
    else:
        y_max_val = y_max
    ax.set_ylim(0, y_max_val)
    
    ax.grid(alpha=0.3, linestyle='--')
    ax.legend(title='Model', loc='upper left', bbox_to_anchor=(1, 1), framealpha=0.9)
    
    plt.tight_layout()
    
    if save_path is not None:
        plt.savefig(
            os.path.join(save_path, f'f1_robustness_class_{class_idx}_{pct_mask_nodes}.jpg'),
            dpi=300, bbox_inches='tight'
        )

    plt.show()

    print("\nStatistics Summary:")
    print(stats_df.to_string(index=False))

    return fig, ax, stats_df


def plot_mse_per_celltype(csv_path,
                          BASE_DIR_REPO,
                          models=('InterScale', 'GITIII'),
                          sort_by='InterScale',
                          figsize=(10, 5),
                          gitiii_color="#4D4D4D",
                          annotate_n_cells=True,
                          save_path=None):
    """
    Plot per-cell-type reconstruction MSE (mean +/- sd) for InterScale and GITIII
    as a grouped barplot, in the same style as `plot_f1_across_seeds`.

    Parameters:
    -----------
    csv_path : str
        Path to the per-cell-type comparison csv. Expected columns:
        'cell_type', '<model>_mse' and one sd column per model
        ('InterScale_sd_across_5_runs', 'GITIII_sd_across_cells'),
        optionally 'n_cells'.
    BASE_DIR_REPO : str
        Repository base dir, used to load `figures/config.yml`.
    models : tuple of str, optional
        Models to plot, in bar order (default: ('InterScale', 'GITIII')).
    sort_by : str or None, optional
        Model whose MSE defines the cell-type ordering (default: 'InterScale').
        If None, the csv order is kept.
    figsize : tuple, optional
        Figure size (default: (10, 5)).
    gitiii_color : str, optional
        Colour for GITIII bars (default: dark grey "#4D4D4D"). InterScale takes
        its colour from `palettes.Models` in config.yml.
    annotate_n_cells : bool, optional
        Annotate each cell type with its number of cells (if 'n_cells' present).
    save_path : str, optional
        Path name relative to `<BASE_DIR_REPO>/figures/` to save the plot as jpg.

    Returns:
    --------
    fig, ax : matplotlib figure and axes
    plot_data : pd.DataFrame
        Long-form data used for plotting (cell_type, model, mse, sd, n_cells).
    """
    general_config, model_palette = set_plot_configs(BASE_DIR_REPO)

    df = pd.read_csv(csv_path)

    # Resolve the mse / sd column for each model (sd column names differ per model)
    records = []
    for model in models:
        mse_col = f'{model}_mse'
        if mse_col not in df.columns:
            raise ValueError(f"No column '{mse_col}' found in {csv_path}")

        sd_candidates = [
            col for col in df.columns
            if col.startswith(f'{model}_sd') or col == f'{model}_std'
        ]
        if not sd_candidates:
            print(f"Warning: no sd column found for '{model}', plotting without error bars")
            sd_col = None
        else:
            sd_col = sd_candidates[0]

        sub = pd.DataFrame({
            'cell_type': df['cell_type'],
            'model': model,
            'mse': df[mse_col],
            'sd': df[sd_col] if sd_col is not None else np.nan,
            'sd_source': sd_col if sd_col is not None else 'none',
        })
        if 'n_cells' in df.columns:
            sub['n_cells'] = df['n_cells']
        records.append(sub)

    plot_data = pd.concat(records, ignore_index=True)

    # Cell-type ordering
    if sort_by is not None and f'{sort_by}_mse' in df.columns:
        order = df.sort_values(f'{sort_by}_mse')['cell_type'].tolist()
    else:
        order = df['cell_type'].tolist()

    # Colours: InterScale from config palette, GITIII dark grey
    colors = {}
    for model in models:
        if model == 'GITIII':
            colors[model] = gitiii_color
        elif model in model_palette:
            colors[model] = model_palette[model]
        else:
            print(f"Warning: Model '{model}' not found in config palette. Using grey.")
            colors[model] = "#999999"

    # Grouped barplot
    fig, ax = plt.subplots(figsize=figsize)

    x = np.arange(len(order))
    n_models = len(models)
    width = 0.8 / n_models

    for i, model in enumerate(models):
        sub = plot_data[plot_data['model'] == model].set_index('cell_type').loc[order]
        offset = (i - (n_models - 1) / 2) * width
        ax.bar(
            x + offset,
            sub['mse'].values,
            width=width,
            yerr=sub['sd'].values,
            capsize=3,
            label=model,
            color=colors[model],
            edgecolor='black',
            linewidth=1.0,
            alpha=0.8,
            error_kw={'elinewidth': 1.0, 'ecolor': 'black'},
        )

    xticklabels = list(order)
    if annotate_n_cells and 'n_cells' in plot_data.columns:
        n_cells = plot_data.drop_duplicates('cell_type').set_index('cell_type')['n_cells']
        xticklabels = [f'{ct}\n(n={int(n_cells[ct]):,})' for ct in order]

    ax.set_xticks(x)
    ax.set_xticklabels(xticklabels, rotation=45, ha='right')
    ax.set_xlabel(
        'Cell type',
        fontsize=general_config['legend_fontsize'],
        fontweight=general_config['legend_fontweight'],
    )
    ax.set_ylabel(
        'Reconstruction MSE',
        fontsize=general_config['legend_fontsize'],
        fontweight=general_config['legend_fontweight'],
    )
    ax.set_title(
        'Reconstruction error per cell type',
        fontsize=general_config['title_fontsize'],
        fontweight=general_config['title_fontweight'],
    )

    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(
            os.path.join(BASE_DIR_REPO, 'figures/', f'{save_path}.jpg'),
            dpi=300, bbox_inches='tight'
        )

    plt.show()

    # Note: sd columns can have different meanings per model (see 'sd_source')
    print(plot_data.groupby('model')['sd_source'].first().to_string())

    return fig, ax, plot_data


# Mapping from the model names used in the benchmark result csvs to the
# palette keys in figures/config.yml, plus display labels for the x-axis.
MODEL_ALIASES = {
    'Interscale_Dual': 'DualInterScale',
    'InterScale_Dual': 'DualInterScale',
    'Interscale_Global_PCA': 'PCATransformer',
    'InterScale_Global_PCA': 'PCATransformer',
}

MODEL_LABELS = {
    'Interscale_Dual': 'InterScale (Dual)',
    'InterScale_Dual': 'InterScale (Dual)',
    'Interscale_Global_PCA': 'InterScale (PCA)',
    'InterScale_Global_PCA': 'InterScale (PCA)',
    'Steamboat': 'Steamboat',
    'Amici': 'AMICI',
    'AMICI': 'AMICI',
    'GITIII': 'GITIII',
}

# Baselines are plotted in greys, InterScale variants take their config colour.
BASELINE_COLORS = {
    'GITIII': "#4D4D4D",
    'Steamboat': "#4D4D4D",
    'Amici': "#8C8C8C",
    'AMICI': "#8C8C8C",
}

DATASET_LABELS = {
    'meltonjimenez_25': 'Melton & Jimenez 2025',
    'melton25': 'Melton & Jimenez 2025',
    'legnini_23': 'Legnini 2023',
    'legnini23': 'Legnini 2023',
}



def plot_cosine_sim_comparison(csv_path,
                               dataset,
                               BASE_DIR_REPO,
                               models=None,
                               figsize=None,
                               annotate_seed=False,
                               bar_width_in=0.38,
                               bar_gap_in=0.04,
                               height=4.5,
                               save_path=None):
    """
    Plot the cosine similarity per model for one dataset, in the same style as
    `plot_f1_across_seeds` / `plot_mse_per_celltype`.

    For models run with several seeds (the InterScale variants) only the *best*
    run is shown, i.e. the seed with the highest cosine similarity. Models run
    once (Steamboat, AMICI) contribute their single value. Every bar therefore
    corresponds to exactly one run and no error bars are drawn.

    Parameters:
    -----------
    csv_path : str
        Path to the combined benchmark csv. Expected columns: 'model',
        'dataset', 'cosine_sim', optionally 'seed'.
    dataset : str
        Dataset to plot, as it appears in the 'dataset' column
        (e.g. 'meltonjimenez_25' or 'legnini_23').
    BASE_DIR_REPO : str
        Repository base dir, used to load `figures/config.yml`.
    models : list of str, optional
        Models to plot, in bar order. Defaults to all models present for this
        dataset, InterScale variants first and baselines after.
    figsize : tuple, optional
        Figure size. By default the width is derived from `bar_width_in`,
        `bar_gap_in` and the number of models, so the bars keep the same
        physical width no matter how many models are plotted.
    annotate_seed : bool, optional
        Append the seed of the selected run to the x tick label, for models
        that were run with more than one seed (default: False -- the seeds are
        in the returned dataframe and would make the tick labels long).
    bar_width_in : float, optional
        Physical width of a single bar in inches (default: 0.38).
    bar_gap_in : float, optional
        Physical gap between neighbouring bars in inches (default: 0.04, i.e.
        the bars almost touch).
    height : float, optional
        Figure height in inches (default: 4.5). Ignored if `figsize` is given.
    save_path : str, optional
        Path name relative to `<BASE_DIR_REPO>/figures/` to save the plot as jpg.

    Returns:
    --------
    fig, ax : matplotlib figure and axes
    best_df : pd.DataFrame
        The selected best run per model, with the number of runs it was picked
        from ('n_runs') for reference.
    """
    general_config, model_palette = set_plot_configs(BASE_DIR_REPO)

    df = pd.read_csv(csv_path)

    for col in ('model', 'dataset', 'cosine_sim'):
        if col not in df.columns:
            raise ValueError(f"No column '{col}' found in {csv_path}")

    df_ds = df[df['dataset'] == dataset].copy()
    if df_ds.empty:
        raise ValueError(
            f"No rows for dataset='{dataset}' in {csv_path}. "
            f"Available: {sorted(df['dataset'].unique())}"
        )

    # Keep only the best run per model (highest cosine similarity)
    n_runs = df_ds.groupby('model')['cosine_sim'].size().rename('n_runs')
    best_df = (
        df_ds.loc[df_ds.groupby('model')['cosine_sim'].idxmax()]
        .join(n_runs, on='model')
        .reset_index(drop=True)
    )

    # Default order: InterScale variants first, then baselines
    if models is None:
        present = best_df['model'].tolist()
        interscale = [m for m in present if m.lower().startswith('interscale')]
        baselines = [m for m in present if m not in interscale]
        models = sorted(interscale) + sorted(baselines)
    else:
        missing = [m for m in models if m not in set(best_df['model'])]
        if missing:
            print(f"Warning: no data for {missing} in dataset '{dataset}', skipping")
            models = [m for m in models if m not in missing]

    best_df = best_df.set_index('model').loc[models].reset_index()

    # Colours: baselines grey, InterScale variants from the config palette
    colors = []
    for model in models:
        if model in BASELINE_COLORS:
            colors.append(BASELINE_COLORS[model])
            continue
        key = MODEL_ALIASES.get(model, model)
        if key in model_palette:
            colors.append(model_palette[key])
        else:
            print(f"Warning: Model '{model}' (palette key '{key}') not found in "
                  f"config palette. Using grey.")
            colors.append("#999999")

    # Size the figure so that each bar is `bar_width_in` inches wide, rather
    # than padding the x-axis (which would only add empty space around the
    # bars). MARGIN_IN covers the y-axis label, ticks and a little breathing
    # room on the right.
    MARGIN_IN = 1.1
    n = len(models)
    if figsize is None:
        fig_width = MARGIN_IN + n * (bar_width_in + bar_gap_in) + 2 * bar_gap_in
        figsize = (fig_width, height)

    fig, ax = plt.subplots(figsize=figsize)

    # Narrow bars placed close together, so they almost touch. Work in inches
    # and let the x-limits span the full bar block plus one gap on each side.
    x = np.arange(n) * (bar_width_in + bar_gap_in)
    ax.bar(
        x,
        best_df['cosine_sim'].values,
        width=bar_width_in,
        color=colors,
        edgecolor='black',
        linewidth=1.0,
        alpha=0.8,
    )
    ax.set_xlim(
        x[0] - bar_width_in / 2 - bar_gap_in,
        x[-1] + bar_width_in / 2 + bar_gap_in,
    )

    xticklabels = []
    for _, row in best_df.iterrows():
        label = MODEL_LABELS.get(row['model'], row['model'].replace('_', ' '))
        seed = row.get('seed', np.nan)
        if annotate_seed and row['n_runs'] > 1 and pd.notna(seed):
            label = f'{label}, seed {int(seed)}'
        xticklabels.append(label)

    ax.set_xticks(x)
    ax.set_xticklabels(xticklabels, rotation=90, ha='center', va='top')
    ax.set_ylabel(
        'Cosine similarity',
        fontsize=general_config['legend_fontsize'],
        fontweight=general_config['legend_fontweight'],
    )
    ax.set_title(
        DATASET_LABELS.get(dataset, dataset),
        fontsize=general_config['title_fontsize'],
        fontweight=general_config['title_fontweight'],
    )

    ax.set_ylim(0, 1)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(
            os.path.join(BASE_DIR_REPO, 'figures/', f'{save_path}.jpg'),
            dpi=300, bbox_inches='tight'
        )

    plt.show()

    cols = [c for c in ('model', 'cosine_sim', 'seed', 'n_runs', 'epochs') if c in best_df.columns]
    print(best_df[cols].to_string(index=False))

    return fig, ax, best_df


def plot_overall_metric_comparison(wandb_evaluations, metric, radius=None, pct_mask_nodes=None,
                                   BASE_DIR_REPO=None, save_path=None, figsize=(8, 5), dropna=True):
    """
    Plot overall performance for a specific metric across models (aggregated across seeds).

    Parameters:
    -----------
    wandb_evaluations : list of Wandb_evaluation
    metric : str
        Column name of the metric to plot (e.g., 'test_f1_macro', 'test_acc', 'test_loss')
    radius, pct_mask_nodes : filter values (optional, use None to match NaN rows)
    BASE_DIR_REPO : str
        Repository root, used to read figures/config.yml
    save_path : str, optional
        Full path of the file to write, including extension
    figsize : tuple
    dropna : bool, optional
        Whether to drop rows with NaN in 'radius' or 'pct_mask_nodes' (default: True).
        Set to False if radius or pct_mask_nodes is None.

    Returns:
    --------
    fig, ax, stats_df
    """
    general_config, model_palette = set_plot_configs(BASE_DIR_REPO)

    all_data = []

    for wandb_eval in wandb_evaluations:
        model_name = wandb_eval.model
        df = wandb_eval.df.dropna(subset=["radius", "pct_mask_nodes"]) if dropna else wandb_eval.df.copy()

        if radius is None:
            df = df[df['radius'].isna()]
        else:
            df = df[df['radius'] == radius]

        if pct_mask_nodes is None:
            df = df[df['pct_mask_nodes'].isna()]
        else:
            df = df[df['pct_mask_nodes'] == pct_mask_nodes]

        if df.empty:
            print(f"Warning: No data for {model_name} with specified filters")
            continue

        if metric not in df.columns:
            print(f"Warning: Metric '{metric}' not found for {model_name}")
            continue

        plot_df = df[['seed', metric]].copy() if 'seed' in df.columns else df[[metric]].copy()
        plot_df['model'] = model_name
        all_data.append(plot_df)

    if not all_data:
        raise ValueError("No valid data found for any model")

    combined_df = pd.concat(all_data, ignore_index=True)

    stats_df = combined_df.groupby('model')[metric].agg([
        ('mean', 'mean'),
        ('std', 'std'),
        ('n_seeds', 'count')
    ]).reset_index()

    palette = {m: model_palette[m] for m in combined_df['model'].unique() if m in model_palette}

    fig, ax = plt.subplots(figsize=figsize)

    models = stats_df['model'].tolist()
    means = stats_df['mean'].tolist()
    stds = stats_df['std'].tolist()
    colors = [palette.get(m, None) for m in models]

    x = np.arange(len(models))
    bar_width = 0.6
    ax.set_xlim(-0.4, len(models) - 0.4)

    ax.bar(x, means, yerr=stds, width=bar_width, color=colors,
           edgecolor='black', linewidth=1.0, alpha=0.8, capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    metric_label = metric.replace('_', ' ').replace('test ', '').title()
    ax.set_xlabel('Model', fontsize=general_config['legend_fontsize'],
                  fontweight=general_config['legend_fontweight'])
    ax.set_ylabel(metric_label, fontsize=general_config['legend_fontsize'],
                  fontweight=general_config['legend_fontweight'])
    ax.set_title(f'{metric_label} Across Seeds (radius={radius}, pct_mask={pct_mask_nodes})',
                 fontsize=general_config['title_fontsize'],
                 fontweight=general_config['title_fontweight'])

    ax.set_ylim([0, 1.05])
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)
    ax.tick_params(axis='x', rotation=45)
    for label in ax.get_xticklabels():
        label.set_ha('right')

    plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')

    return fig, ax, stats_df


def pairwise_model_tests(wandb_evaluations, metrics=None, per_class=True,
                         radius=None, pct_mask_nodes=None, dropna=True,
                         paired=True, alpha=0.05, save_path=None):
    """
    Pairwise significance tests between models, across seeds.

    For every target (each overall metric, and each per-class F1 if per_class),
    every pair of models is compared with a t-test over the seeds:

    - paired (`scipy.stats.ttest_rel`) when both models were run on exactly the
      same seeds — the usual case, and the more powerful test, since the seed is
      the only thing that differs between the two runs being compared;
    - Welch (`scipy.stats.ttest_ind`, equal_var=False) otherwise, which is
      recorded per row so the fallback is never silent.

    p-values are Holm-corrected *within each target*, i.e. across the model
    pairs compared for that class/metric.

    Parameters:
    -----------
    wandb_evaluations : list of Wandb_evaluation
    metrics : list of str, optional
        Overall metrics to test (default: test_acc, test_f1_macro, test_f1_micro
        where present)
    per_class : bool
        Also test each `test_f1_class_*` column (default True)
    radius, pct_mask_nodes : filter values; None matches NaN
    dropna : bool
        Drop runs with NaN radius/pct_mask_nodes before filtering
    paired : bool
        Allow the paired test when seeds match (default True)
    alpha : float
        Significance level recorded in the `significant` column
    save_path : str, optional
        Full path of a CSV to write, including extension

    Returns:
    --------
    pd.DataFrame, one row per (target, model_a, model_b)
    """
    from itertools import combinations

    from scipy import stats as sps
    from statsmodels.stats.multitest import multipletests

    if metrics is None:
        metrics = ["test_acc", "test_f1_macro", "test_f1_micro"]

    # Collect the filtered, seed-indexed values per model
    per_model = {}
    for wandb_eval in wandb_evaluations:
        df = wandb_eval.df.dropna(subset=["radius", "pct_mask_nodes"]) if dropna else wandb_eval.df.copy()

        mask_radius = df['radius'].isna() if radius is None else df['radius'] == radius
        mask_pct = (df['pct_mask_nodes'].isna() if pct_mask_nodes is None
                    else df['pct_mask_nodes'] == pct_mask_nodes)
        df = df[mask_radius & mask_pct]

        if df.empty:
            print(f"Warning: No data for {wandb_eval.model} with specified filters")
            continue
        per_model[wandb_eval.model] = df.set_index('seed')

    if len(per_model) < 2:
        raise ValueError("Need at least two models with data to compare")

    targets = [m for m in metrics
               if any(m in df.columns for df in per_model.values())]
    if per_class:
        targets += sorted({c for df in per_model.values() for c in df.columns
                           if c.startswith('test_f1_class_')})

    rows = []
    for target in targets:
        for model_a, model_b in combinations(per_model, 2):
            df_a, df_b = per_model[model_a], per_model[model_b]
            if target not in df_a.columns or target not in df_b.columns:
                continue

            a, b = df_a[target].dropna(), df_b[target].dropna()
            shared = sorted(set(a.index) & set(b.index))

            # Paired only if the seeds line up and nothing is missing
            use_paired = paired and len(shared) == len(a) == len(b) and len(shared) > 1
            if use_paired:
                a_vals, b_vals = a.loc[shared].values, b.loc[shared].values
                test_name, n = "paired t-test", len(shared)
                if n < 2:
                    continue
                res = sps.ttest_rel(a_vals, b_vals)
            else:
                a_vals, b_vals = a.values, b.values
                test_name, n = "Welch t-test", min(len(a_vals), len(b_vals))
                if len(a_vals) < 2 or len(b_vals) < 2:
                    continue
                res = sps.ttest_ind(a_vals, b_vals, equal_var=False)

            rows.append({
                "target": target.replace('test_f1_class_', ''),
                "kind": "class_f1" if target.startswith('test_f1_class_') else "metric",
                "model_a": model_a,
                "model_b": model_b,
                "n": n,
                "mean_a": a_vals.mean(),
                "mean_b": b_vals.mean(),
                "mean_diff": a_vals.mean() - b_vals.mean(),
                "test": test_name,
                "statistic": res.statistic,
                "p_value": res.pvalue,
            })

    tests_df = pd.DataFrame(rows)
    if tests_df.empty:
        raise ValueError("No comparable model pairs found — check the filters")

    # Holm correction within each target
    tests_df['p_holm'] = np.nan
    for target, idx in tests_df.groupby('target').groups.items():
        pvals = tests_df.loc[idx, 'p_value']
        tests_df.loc[idx, 'p_holm'] = multipletests(pvals, method='holm')[1]
    tests_df['significant'] = tests_df['p_holm'] < alpha

    tests_df = tests_df.sort_values(['kind', 'target', 'model_a', 'model_b'])

    if save_path is not None:
        tests_df.to_csv(save_path, index=False)

    return tests_df
