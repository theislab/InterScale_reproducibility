import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ttest_ind

from src.graph_clas_figure import (
    class_columns,
    p_to_label,
    per_condition_f1,
    plot_condition_f1,
    plot_stage1_condition,
    select_arms,
    welch_tests,
)


def _runs():
    rng = np.random.default_rng(0)
    rows = []
    for model, shift in [("GCN", 0.0), ("PCATransformer", 0.05), ("InterScale", 0.3)]:
        for arm, val in [("baseline", 0.6), ("cand01", 0.7)]:
            for seed in range(40, 45):
                rows.append({
                    "model": model, "arm": arm, "seed": seed, "run_id": f"{model}{arm}{seed}",
                    "val_f1_macro": val + rng.normal(0, 0.01),
                    # test is BEST for the arm with the worse val score -> selection must not see it
                    "test_f1_macro": 0.9 if arm == "baseline" else 0.5,
                    "test_f1_Control": 0.4 + shift + rng.normal(0, 0.02),
                    "test_f1_Disease": 0.5 + rng.normal(0, 0.02),
                })
    return pd.DataFrame(rows)


def test_selection_uses_validation_not_test():
    chosen = select_arms(_runs())
    assert set(chosen.arm) == {"cand01"}  # best val, although baseline has the better test score


def test_selection_breaks_ties_on_val_loss():
    df = _runs()
    df["val_f1_macro"] = 0.9  # every arm ties on F1
    df["val_loss"] = np.where(df.arm == "baseline", 0.2, 0.1)
    chosen = select_arms(df)
    assert set(chosen.arm) == {"cand01"}  # lower val_loss, although baseline is listed first
    assert select_arms(df.drop(columns="val_loss")).arm.tolist() == ["baseline"] * 3


def test_class_columns_exclude_aggregates():
    assert class_columns(_runs()) == ["test_f1_Control", "test_f1_Disease"]


def test_welch_matches_scipy_and_labels():
    df = _runs()
    long = per_condition_f1(df, select_arms(df))
    tests = welch_tests(long, reference="InterScale")
    assert set(tests.model) == {"GCN", "PCATransformer"} and len(tests) == 4
    ctrl = long[long.condition == "Control"]
    expected = ttest_ind(ctrl[ctrl.model == "InterScale"].f1, ctrl[ctrl.model == "GCN"].f1, equal_var=False).pvalue
    got = tests[(tests.condition == "Control") & (tests.model == "GCN")].p.iloc[0]
    assert got == pytest.approx(expected)
    assert tests[(tests.condition == "Control") & (tests.model == "GCN")].label.iloc[0] != "ns"


@pytest.mark.parametrize("p,label", [(0.2, "ns"), (0.04, "*"), (0.005, "**"), (0.0001, "***"), (np.nan, "ns")])
def test_p_to_label(p, label):
    assert p_to_label(p) == label


def test_plot_draws_bars_and_brackets():
    df = _runs()
    long = per_condition_f1(df, select_arms(df))
    tests = welch_tests(long)
    fig, ax = plot_condition_f1(long, tests, palette={"GCN": "#88C8B2", "PCATransformer": "#EE9B00", "InterScale": "#005F73"})
    assert len(ax.patches) == 6  # 2 conditions x 3 models
    labels = [t.get_text() for t in ax.texts]
    assert len(labels) == 4  # 2 comparisons x 2 conditions


def test_stage1_condition_plot_draws_one_box_per_model_and_condition():
    fig, ax = plot_stage1_condition(_runs(), palette={"GCN": "#88C8B2", "PCATransformer": "#EE9B00", "InterScale": "#005F73"})
    assert len(ax.patches) == 6  # 2 conditions x 3 models
    assert [t.get_text() for t in ax.get_xticklabels()] == ["Control", "Disease"]
