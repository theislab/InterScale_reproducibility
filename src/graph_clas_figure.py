"""Per-condition test F1 across seeds for the graph-classification benchmark, with Welch t-tests.

Reads the stage-2 (seed-stability) sweeps of the three manuscript arms -- GCN (LocalModel),
PCATransformer (GlobalModel + PCA) and InterScale (CombinedModel) -- picks ONE configuration per
arm on validation F1, and plots that configuration's per-class test F1 over its seeds:

    runs = load_stage2_runs({"GCN": "<id>", "PCATransformer": "<id>", "InterScale": "<id>"},
                            project="vannan25")
    chosen = select_arms(runs)                     # on val_f1_macro, never on test
    long = per_condition_f1(runs, chosen)
    tests = welch_tests(long, reference="InterScale")
    fig, ax = plot_condition_f1(long, tests, palette=load_palette(REPO))

Written for the metric names the current interscale code logs: ``val_f1_macro`` and one
``test_f1_<class>`` per class (``test_f1_Control``), not the ``test_f1_class_*`` names that
``src/wandb.py::Wandb_evaluation`` expects from older runs.
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.stats import ttest_ind

MODEL_ORDER = ["GCN", "PCATransformer", "InterScale"]
# Summary keys that start with test_f1_ but are not a class.
_NOT_A_CLASS = {"test_f1_macro", "test_f1_micro", "test_f1_weighted"}


def load_palette(repo_root: str) -> dict[str, str]:
    """Model colours from ``figures/config.yml`` (``palettes.Models``)."""
    with open(os.path.join(repo_root, "figures/config.yml")) as f:
        return yaml.safe_load(f)["palettes"]["Models"]


def load_stage2_runs(sweeps: dict[str, str], project: str, entity: str | None = None) -> pd.DataFrame:
    """One row per finished run of each model's stage-2 sweep.

    Parameters
    ----------
    sweeps
        Model label -> stage-2 sweep id, e.g. ``{"GCN": "abc123", ...}``.
    project, entity
        wandb project (and entity; default: the logged-in user's default entity).

    Returns
    -------
    pd.DataFrame
        Columns ``model, arm, seed, run_id, val_f1_macro, test_f1_macro`` and one
        ``test_f1_<class>`` column per class.

    """
    import wandb

    api = wandb.Api(timeout=120)
    entity = entity or api.default_entity
    rows = []
    for model, sweep_id in sweeps.items():
        for run in api.sweep(f"{entity}/{project}/{sweep_id}").runs:
            if run.state != "finished":
                continue
            summary = {k: v for k, v in run.summary.items() if isinstance(v, int | float)}
            rows.append(
                {
                    "model": model,
                    "arm": run.config.get("arm"),
                    "seed": run.config.get("optim.seed"),
                    "run_id": run.id,
                    **{k: v for k, v in summary.items() if k == "val_f1_macro" or k.startswith("test_f1_")},
                }
            )
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"no finished runs in sweeps {sweeps} of project {project}")
    return df


def class_columns(df: pd.DataFrame) -> list[str]:
    """The per-class ``test_f1_<class>`` columns."""
    return [c for c in df.columns if c.startswith("test_f1_") and c not in _NOT_A_CLASS]


def select_arms(df: pd.DataFrame, rule: str = "mean", metric: str = "val_f1_macro") -> pd.DataFrame:
    """Pick one stage-2 arm (configuration) per model, using VALIDATION F1 only.

    Selecting on the test metric and then reporting it makes the reported number optimistic, so
    the test columns are never looked at here.

    Parameters
    ----------
    rule
        ``"mean"``: highest mean over seeds. ``"stable"``: highest mean - SD over seeds (the
        stability criterion of ``scripts/sweep_stability.py summarize``).

    Returns
    -------
    pd.DataFrame
        One row per model: ``model, arm, n_seeds, val_mean, val_sd, score``.

    """
    g = df.groupby(["model", "arm"])[metric].agg(val_mean="mean", val_sd="std", n_seeds="count").reset_index()
    g["score"] = g.val_mean - (g.val_sd.fillna(0) if rule == "stable" else 0)
    best = g.loc[g.groupby("model").score.idxmax()].reset_index(drop=True)
    return best[["model", "arm", "n_seeds", "val_mean", "val_sd", "score"]]


def per_condition_f1(df: pd.DataFrame, chosen: pd.DataFrame) -> pd.DataFrame:
    """Long table of the chosen arms' per-class test F1: ``model, seed, condition, f1``."""
    keep = df.merge(chosen[["model", "arm"]], on=["model", "arm"])
    long = keep.melt(id_vars=["model", "seed"], value_vars=class_columns(keep), var_name="condition", value_name="f1")
    long["condition"] = long.condition.str.removeprefix("test_f1_")
    return long.dropna(subset=["f1"])


def p_to_label(p: float) -> str:
    """``ns`` (p >= 0.05), ``*`` (< 0.05), ``**`` (< 0.01), ``***`` (< 0.001)."""
    if not np.isfinite(p) or p >= 0.05:
        return "ns"
    return "***" if p < 0.001 else "**" if p < 0.01 else "*"


def welch_tests(long: pd.DataFrame, reference: str = "InterScale") -> pd.DataFrame:
    """Per condition, Welch's two-sided t-test of ``reference`` against every other model.

    Unpaired (Welch), because a seed does not mean the same thing across architectures: seed 40
    of GCN and seed 40 of InterScale share no initialisation. Uncorrected for multiple tests.

    Returns
    -------
    pd.DataFrame
        ``condition, model, reference, n_model, n_reference, mean_diff, t, p, label``.

    """
    rows = []
    for cond, sub in long.groupby("condition"):
        ref = sub.loc[sub.model == reference, "f1"].to_numpy()
        for model in [m for m in MODEL_ORDER if m != reference and m in set(sub.model)]:
            other = sub.loc[sub.model == model, "f1"].to_numpy()
            t, p = ttest_ind(ref, other, equal_var=False) if len(ref) > 1 and len(other) > 1 else (np.nan, np.nan)
            rows.append(
                {
                    "condition": cond,
                    "model": model,
                    "reference": reference,
                    "n_model": len(other),
                    "n_reference": len(ref),
                    "mean_diff": ref.mean() - other.mean(),
                    "t": t,
                    "p": p,
                    "label": p_to_label(p),
                }
            )
    return pd.DataFrame(rows)


def plot_condition_f1(
    long: pd.DataFrame,
    tests: pd.DataFrame,
    palette: dict[str, str],
    title: str | None = None,
    ylim: tuple[float, float] = (0.0, 1.4),
    figsize: tuple[float, float] = (4.5, 5.0),
    ax=None,
):
    """Grouped bars (mean +- SD over seeds) per condition, one bar per model, with brackets.

    Brackets connect the reference model (``tests.reference``) to each other model within a
    condition; the shorter comparison is drawn lower, the longer one above it.
    """
    models = [m for m in MODEL_ORDER if m in set(long.model)]
    conditions = sorted(long.condition.unique())
    stats = long.groupby(["condition", "model"]).f1.agg(["mean", "std"]).reset_index()
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    width = 0.8 / len(models)
    xpos = {}
    for ci, cond in enumerate(conditions):
        for mi, model in enumerate(models):
            x = ci + (mi - (len(models) - 1) / 2) * width
            xpos[(cond, model)] = x
            row = stats[(stats.condition == cond) & (stats.model == model)]
            if row.empty:
                continue
            ax.bar(x, row["mean"].iloc[0], width=width, color=palette.get(model), edgecolor="black",
                   linewidth=1.0, alpha=0.8, label=model if ci == 0 else None)
            ax.errorbar(x, row["mean"].iloc[0], yerr=row["std"].fillna(0).iloc[0], color="#333333",
                        capsize=4, linewidth=2)

    step = 0.07 * (ylim[1] - ylim[0])
    for cond in conditions:
        tops = stats[stats.condition == cond]
        base = (tops["mean"] + tops["std"].fillna(0)).max() + step
        sub = tests[tests.condition == cond].copy()
        if sub.empty:
            continue
        ref = sub.reference.iloc[0]
        sub["span"] = [abs(xpos[(cond, m)] - xpos[(cond, ref)]) for m in sub.model]
        for level, row in enumerate(sub.sort_values("span").itertuples()):
            x1, x2 = sorted([xpos[(cond, row.model)], xpos[(cond, ref)]])
            y = base + level * step
            ax.plot([x1, x1, x2, x2], [y, y + step * 0.25, y + step * 0.25, y], color="black", linewidth=1)
            ax.text((x1 + x2) / 2, y + step * 0.3, row.label, ha="center", va="bottom", fontsize=11)

    ax.set_xticks(range(len(conditions)), conditions)
    ax.set_xlabel("Condition", fontsize=13)
    ax.set_ylabel("Test F1 score", fontsize=13)
    ax.set_ylim(*ylim)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    if title:
        ax.set_title(title, fontsize=13)
    fig.tight_layout()
    return fig, ax
