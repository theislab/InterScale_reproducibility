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

from src.figure_style import INK, INK_2

MODEL_ORDER = ["GCN", "PCATransformer", "InterScale"]
# Summary keys that start with test_f1_ but are not a class.
_NOT_A_CLASS = {"test_f1_macro", "test_f1_micro", "test_f1_weighted"}


def load_palette(repo_root: str) -> dict[str, str]:
    """Model colours from ``figures/config.yml`` (``palettes.Models``)."""
    with open(os.path.join(repo_root, "figures/config.yml")) as f:
        return yaml.safe_load(f)["palettes"]["Models"]


def load_sweep_runs(
    sweeps: dict[str, str], project: str, entity: str | None = None, finished_only: bool = True
) -> pd.DataFrame:
    """One row per run of each model's sweep, stage 1 or stage 2.

    Parameters
    ----------
    sweeps
        Model label -> sweep id, e.g. ``{"GCN": "abc123", ...}``.
    project, entity
        wandb project (and entity; default: the logged-in user's default entity).
    finished_only
        Drop runs whose state is not ``finished`` (crashed or out-of-memory trials).

    Returns
    -------
    pd.DataFrame
        Columns ``model, sweep_id, state, arm, seed, run_id, val_f1_macro, val_loss, test_f1_macro`` and one
        ``test_f1_<class>`` column per class. ``arm`` and ``seed`` are None for stage-1 trials,
        which run at the dataset's default seed.

    """
    import wandb

    api = wandb.Api(timeout=120)
    entity = entity or api.default_entity
    rows = []
    for model, sweep_id in sweeps.items():
        for run in api.sweep(f"{entity}/{project}/{sweep_id}").runs:
            if finished_only and run.state != "finished":
                continue
            summary = {k: v for k, v in run.summary.items() if isinstance(v, int | float)}
            rows.append(
                {
                    "model": model,
                    "sweep_id": sweep_id,
                    "state": run.state,
                    "arm": run.config.get("arm"),
                    "seed": run.config.get("optim.seed"),
                    "run_id": run.id,
                    **{k: v for k, v in summary.items() if k in ("val_f1_macro", "val_loss") or k.startswith("test_f1_")},
                }
            )
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"no runs in sweeps {sweeps} of project {project}")
    return df


def load_stage2_runs(sweeps: dict[str, str], project: str, entity: str | None = None) -> pd.DataFrame:
    """Finished runs of each model's stage-2 (seed-stability) sweep; see :func:`load_sweep_runs`."""
    return load_sweep_runs(sweeps, project, entity, finished_only=True)


def class_columns(df: pd.DataFrame) -> list[str]:
    """The per-class ``test_f1_<class>`` columns."""
    return [c for c in df.columns if c.startswith("test_f1_") and c not in _NOT_A_CLASS]


def select_arms(
    df: pd.DataFrame, rule: str = "mean", metric: str = "val_f1_macro", tie_metric: str = "val_loss"
) -> pd.DataFrame:
    """Pick one stage-2 arm (configuration) per model, using VALIDATION metrics only.

    Selecting on the test metric and then reporting it makes the reported number optimistic, so
    the test columns are never looked at here.

    Parameters
    ----------
    rule
        ``"mean"``: highest mean over seeds. ``"stable"``: highest mean - SD over seeds (the
        stability criterion of ``scripts/sweep_stability.py summarize``).
    tie_metric
        Breaks ties in the score: the arm with the lower mean ``tie_metric`` wins. A validation
        split with few patients saturates F1, so arms tie often (vannan25). Ignored when the
        column is absent, in which case the first-listed tied arm wins.

    Returns
    -------
    pd.DataFrame
        One row per model: ``model, arm, n_seeds, val_mean, val_sd, score`` and, when present,
        ``tie_mean``.

    """
    agg = {"val_mean": (metric, "mean"), "val_sd": (metric, "std"), "n_seeds": (metric, "count")}
    has_tie = tie_metric in df.columns
    if has_tie:
        agg["tie_mean"] = (tie_metric, "mean")
    g = df.groupby(["model", "arm"]).agg(**agg).reset_index()
    g["score"] = g.val_mean - (g.val_sd.fillna(0) if rule == "stable" else 0)
    # Round so float noise in the mean does not decide what is meant to be a tie.
    g["_score"] = g.score.round(10)
    order = ["_score", "tie_mean"] if has_tie else ["_score"]
    best = g.sort_values(order, ascending=[False] + [True] * has_tie, kind="stable").groupby("model").head(1)
    cols = ["model", "arm", "n_seeds", "val_mean", "val_sd", "score"] + (["tie_mean"] if has_tie else [])
    return best[cols].sort_values("model").reset_index(drop=True)


def per_condition_f1(df: pd.DataFrame, chosen: pd.DataFrame) -> pd.DataFrame:
    """Long table of the chosen arms' per-class test F1: ``model, seed, condition, f1``."""
    keep = df.merge(chosen[["model", "arm"]], on=["model", "arm"])
    long = keep.melt(id_vars=["model", "seed"], value_vars=class_columns(keep), var_name="condition", value_name="f1")
    long["condition"] = long.condition.str.removeprefix("test_f1_")
    return long.dropna(subset=["f1"])


def _order_conditions(present, order: list[str] | None = None) -> list[str]:
    """``order`` restricted to the conditions present, then any others alphabetically.

    Alphabetical order is wrong for ordinal labels (ADNC: Not AD < Low < Intermediate < High).
    """
    present = set(present)
    head = [c for c in (order or []) if c in present]
    return head + sorted(present - set(head))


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
    legend_kw: dict | None = None,
    title_kw: dict | None = None,
    show_points: bool = True,
    conditions: list[str] | None = None,
):
    """Grouped bars (mean +- SD over seeds) per condition, one bar per model, with brackets.

    Brackets connect the reference model (``tests.reference``) to each other model within a
    condition; the shorter comparison is drawn lower, the longer one above it. Font sizes come
    from rcParams, so call this after the repo's ``FigureStyle`` has been applied, and pass its
    ``legend_kw`` and ``title_kw``. ``show_points`` draws each seed's value on its bar.
    ``conditions`` sets the x order (default alphabetical).
    """
    models = [m for m in MODEL_ORDER if m in set(long.model)]
    conditions = _order_conditions(long.condition.unique(), conditions)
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
            ax.bar(x, row["mean"].iloc[0], width=width, color=palette.get(model), edgecolor=INK,
                   linewidth=1.0, alpha=0.8, label=model if ci == 0 else None)
            ax.errorbar(x, row["mean"].iloc[0], yerr=row["std"].fillna(0).iloc[0], color=INK_2,
                        capsize=4, linewidth=2)
            if show_points:
                vals = long.loc[(long.condition == cond) & (long.model == model), "f1"].to_numpy()
                jitter = np.linspace(-width * 0.25, width * 0.25, len(vals)) if len(vals) > 1 else [0.0]
                ax.scatter(x + np.asarray(jitter), vals, s=12, color=INK, zorder=3, linewidths=0)

    step = 0.07 * (ylim[1] - ylim[0])
    for cond in conditions:
        tops = stats[stats.condition == cond]
        base = (tops["mean"] + tops["std"].fillna(0)).max() + step
        if show_points:
            base = max(base, long.loc[long.condition == cond, "f1"].max() + step)
        sub = tests[tests.condition == cond].copy()
        if sub.empty:
            continue
        ref = sub.reference.iloc[0]
        sub["span"] = [abs(xpos[(cond, m)] - xpos[(cond, ref)]) for m in sub.model]
        for level, row in enumerate(sub.sort_values("span").itertuples()):
            x1, x2 = sorted([xpos[(cond, row.model)], xpos[(cond, ref)]])
            y = base + level * step
            ax.plot([x1, x1, x2, x2], [y, y + step * 0.25, y + step * 0.25, y], color=INK, linewidth=1)
            ax.text((x1 + x2) / 2, y + step * 0.3, row.label, ha="center", va="bottom")

    ax.set_xticks(range(len(conditions)), conditions)
    ax.set_xlabel("Condition")
    ax.set_ylabel("Test F1 score")
    ax.set_ylim(*ylim)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(**{"frameon": False, "loc": "upper left", **(legend_kw or {})})
    if title:
        ax.set_title(title, **(title_kw or {}))
    fig.tight_layout()
    return fig, ax


def plot_stage1_val(
    df: pd.DataFrame,
    palette: dict[str, str],
    metric: str = "val_f1_macro",
    title: str | None = None,
    figsize: tuple[float, float] = (3.5, 3.5),
    title_kw: dict | None = None,
):
    """Distribution of ``metric`` over the finished stage-1 trials, one box per model.

    Each point is one hyperparameter configuration at one seed, so the spread is sensitivity to
    hyperparameters, not seed variation.
    """
    models = [m for m in MODEL_ORDER if m in set(df.model)]
    data = [df.loc[df.model == m, metric].dropna().to_numpy() for m in models]
    fig, ax = plt.subplots(figsize=figsize)
    box = ax.boxplot(data, positions=range(len(models)), widths=0.6, patch_artist=True, showfliers=False,
                     medianprops={"color": INK})
    for patch, model in zip(box["boxes"], models, strict=True):
        patch.set_facecolor(palette.get(model))
        patch.set_alpha(0.8)
    rng = np.random.default_rng(0)
    for i, vals in enumerate(data):
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(vals)), vals, s=8, color=INK, zorder=3, linewidths=0)
    ax.set_xticks(range(len(models)), models)
    ax.set_ylabel(metric.replace("_", " "))
    ax.spines[["top", "right"]].set_visible(False)
    if title:
        ax.set_title(title, **(title_kw or {}))
    fig.tight_layout()
    return fig, ax


def plot_stage1_condition(
    df: pd.DataFrame,
    palette: dict[str, str],
    title: str | None = None,
    figsize: tuple[float, float] = (4.5, 4.0),
    legend_kw: dict | None = None,
    title_kw: dict | None = None,
    conditions: list[str] | None = None,
):
    """Per-condition test F1 of every finished stage-1 trial, one box per model and condition.

    Laid out like :func:`plot_condition_f1` so the two can be read side by side, but each point
    is one hyperparameter configuration at one seed, not one seed of a chosen configuration. It
    describes the search; it must never be used to choose a configuration.
    """
    from matplotlib.patches import Patch

    models = [m for m in MODEL_ORDER if m in set(df.model)]
    long = df.melt(id_vars=["model"], value_vars=class_columns(df), var_name="condition", value_name="f1")
    long["condition"] = long.condition.str.removeprefix("test_f1_")
    long = long.dropna(subset=["f1"])
    conditions = _order_conditions(long.condition.unique(), conditions)

    fig, ax = plt.subplots(figsize=figsize)
    width = 0.8 / len(models)
    rng = np.random.default_rng(0)
    for ci, cond in enumerate(conditions):
        for mi, model in enumerate(models):
            x = ci + (mi - (len(models) - 1) / 2) * width
            vals = long.loc[(long.condition == cond) & (long.model == model), "f1"].to_numpy()
            if len(vals) == 0:
                continue
            box = ax.boxplot([vals], positions=[x], widths=width * 0.85, patch_artist=True, showfliers=False,
                             medianprops={"color": INK})
            box["boxes"][0].set_facecolor(palette.get(model))
            box["boxes"][0].set_alpha(0.8)
            ax.scatter(x + rng.uniform(-width * 0.25, width * 0.25, len(vals)), vals, s=6, color=INK, zorder=3,
                       linewidths=0)

    ax.set_xticks(range(len(conditions)), conditions)
    ax.set_xlim(-0.5, len(conditions) - 0.5)
    ax.set_xlabel("Condition")
    ax.set_ylabel("Test F1 score")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    handles = [Patch(facecolor=palette.get(m), edgecolor=INK, alpha=0.8, label=m) for m in models]
    ax.legend(handles=handles, **{"frameon": False, "loc": "lower left", **(legend_kw or {})})
    if title:
        ax.set_title(title, **(title_kw or {}))
    fig.tight_layout()
    return fig, ax
