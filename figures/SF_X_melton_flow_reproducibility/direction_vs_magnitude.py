"""SF X -- net flow: direction reproduces across seeds, magnitude does not (melton25).

Reads the per-model net flow (``compute_net=True``, i.e. ``agg.T - agg``) of the five seeds of
each seed sweep arm and asks two separate questions of the same 36 cell-type pairs:

    direction  do independently trained models agree on the SIGN of a pair's net flow?
    magnitude  do they agree on how LARGE it is, as a rank among the 36 pairs?

The gene-masking arm is the model the spatial claims rest on. The cell-masking arm is the
documented negative control (it reconstructs worse than the per-gene train mean, see
config_files/sweeps.yml), so whatever it reproduces is not evidence of anything learned.

Measures, per arm and condition (all_samples / ND / T1D):

    sign_unanimity      fraction of pairs with the same sign in all 5 seeds; coin-flip null 2*0.5**5
    sign_agreement      mean over the 10 seed pairs of the fraction of pairs with equal sign; null 0.5
    magnitude_rank_r    mean over the 10 seed pairs of Spearman(|net flow|) across the 36 pairs; null 0
    sender_rank_r       mean over the 10 seed pairs of Spearman of the 9 sender scores (row mean of
                        net flow, the gradient part of its Hodge decomposition); null 0
    signed_r            mean over the 10 seed pairs of Pearson of the signed net flow, for reference

and sign unanimity by quartile of mean |net flow|, the threshold rule for reading a direction.

Inputs are the cached per-model CSVs written by notebooks/melton_jimenez_25/
extract_interaction_flow.py under <results_root>/analysis/melton25/interaction_flow/; no model is
run here.

Run:

    python figures/SF_X_melton_flow_reproducibility/direction_vs_magnitude.py
    python figures/SF_X_melton_flow_reproducibility/direction_vs_magnitude.py --fig-dir /tmp/out
"""

from __future__ import annotations

import argparse
import os
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

# Both trailing markers are needed. pyproject sets isort's float_to_top, which would hoist this
# import above the sys.path block three lines up, where src is not importable yet; the skip
# marker stops that, and the noqa silences ruff's module-level-import-not-at-top for the
# position that is correct here.
from src import load  # noqa: E402  # isort: skip

FIGURE_ID = "SF_X_melton_flow_reproducibility"
DATASET = "melton25"

SEEDS = (40, 41, 42, 43, 44)
ARMS = {"gene": "Gene masking", "cell": "Cell masking (negative control)"}
CONDITIONS = ("all_samples", "ND", "T1D")
METRIC = "net_flow"
UNANIMITY_NULL = 2 * 0.5 ** len(SEEDS)
N_QUARTILES = 4


def parse_args():
    """Command-line options."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--flow-dir", type=Path, default=None, help="per-model CSVs (default: results_root)")
    p.add_argument("--fig-dir", type=Path, default=None, help="write outside the repo's figures/")
    return p.parse_args()


def read_matrices(flow_dir, arm, condition, cell_types):
    """``{seed: 9x9 ndarray}`` of net flow for one arm and condition, rows = sender."""
    out = {}
    for seed in SEEDS:
        df = pd.read_csv(flow_dir / f"flow_{arm}_{seed}.csv")
        df = df[(df["metric"] == METRIC) & (df["condition"] == condition)]
        mat = df.pivot(index="sender", columns="receiver", values="flow").reindex(index=cell_types, columns=cell_types)
        out[seed] = mat.to_numpy()
    return out


def measures(mats):
    """The five reproducibility measures of one arm/condition, plus the per-pair table."""
    n = next(iter(mats.values())).shape[0]
    iu = np.triu_indices(n, k=1)
    upper = {s: m[iu] for s, m in mats.items()}
    scores = {s: m.mean(axis=1) for s, m in mats.items()}

    signs = np.stack([np.sign(upper[s]) for s in SEEDS])
    unanimous = np.all(signs == signs[0], axis=0) & (signs[0] != 0)

    pairs = list(combinations(SEEDS, 2))
    sign_agreement = np.mean([np.mean(np.sign(upper[a]) == np.sign(upper[b])) for a, b in pairs])
    magnitude_rank_r = np.mean([spearmanr(np.abs(upper[a]), np.abs(upper[b]))[0] for a, b in pairs])
    sender_rank_r = np.mean([spearmanr(scores[a], scores[b])[0] for a, b in pairs])
    signed_r = np.mean([pearsonr(upper[a], upper[b])[0] for a, b in pairs])

    per_pair = pd.DataFrame(
        {
            "mean_abs": np.mean(np.abs(np.stack([upper[s] for s in SEEDS])), axis=0),
            "unanimous": unanimous,
        }
    )
    summary = {
        "sign_unanimity": unanimous.mean(),
        "sign_agreement": sign_agreement,
        "magnitude_rank_r": magnitude_rank_r,
        "sender_rank_r": sender_rank_r,
        "signed_r": signed_r,
    }
    return summary, per_pair


def draw(summary, quartiles, out_dir):
    """Three panels: direction, magnitude, sign unanimity by effect-size quartile."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    arm_colors = {"gene": "#2b6cb0", "cell": "#a0aec0"}
    x = np.arange(len(CONDITIONS))
    width = 0.38

    panels = [
        ("sign_agreement", "Direction: sign agreement\nbetween seed pairs", 0.5, "coin flip"),
        ("magnitude_rank_r", "Magnitude: Spearman of |net flow|\nbetween seed pairs", 0.0, "no agreement"),
    ]
    for ax, (col, title, null, null_label) in zip(axes[:2], panels):
        for i, arm in enumerate(ARMS):
            vals = [summary.loc[(arm, c), col] for c in CONDITIONS]
            ax.bar(x + (i - 0.5) * width, vals, width, color=arm_colors[arm], label=ARMS[arm])
        ax.axhline(null, color="k", ls="--", lw=1, label=null_label)
        ax.set_xticks(x)
        ax.set_xticklabels(CONDITIONS)
        ax.set_title(title)
        ax.set_ylim(min(-0.3, ax.get_ylim()[0]), 1.0)
    axes[0].legend(loc="lower left", fontsize=8)

    ax = axes[2]
    for arm in ARMS:
        q = quartiles[quartiles["arm"] == arm]
        ax.plot(q["quartile"], q["sign_unanimity"], marker="o", color=arm_colors[arm], label=ARMS[arm])
    ax.axhline(UNANIMITY_NULL, color="k", ls="--", lw=1, label=f"coin flip ({UNANIMITY_NULL:.4f})")
    ax.set_xticks(range(1, N_QUARTILES + 1))
    ax.set_xlabel("quartile of mean |net flow| (pooled)")
    ax.set_ylabel("fraction of pairs, sign in 5/5 seeds")
    ax.set_title("Direction is readable only for\nthe larger net flows")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"direction_vs_magnitude.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    """Compute the measures, write the table and the figure."""
    args = parse_args()
    if args.fig_dir is not None:
        os.environ["INTERSCALE_FIG_DIR"] = str(args.fig_dir)
    cfg = load(start=REPO)
    out_dir = cfg.fig_dir(FIGURE_ID)
    flow_dir = args.flow_dir or cfg.results_root() / "analysis" / DATASET / "interaction_flow"

    probe = pd.read_csv(flow_dir / f"flow_gene_{SEEDS[0]}.csv")
    cell_types = sorted(probe["sender"].unique())

    rows, quartile_rows = [], []
    for arm in ARMS:
        for condition in CONDITIONS:
            mats = read_matrices(flow_dir, arm, condition, cell_types)
            summary, per_pair = measures(mats)
            rows.append({"arm": arm, "condition": condition, **summary})
            if condition == "all_samples":
                per_pair["quartile"] = pd.qcut(per_pair["mean_abs"], N_QUARTILES, labels=False) + 1
                for q, grp in per_pair.groupby("quartile"):
                    quartile_rows.append(
                        {"arm": arm, "quartile": int(q), "n_pairs": len(grp), "sign_unanimity": grp["unanimous"].mean()}
                    )

    summary = pd.DataFrame(rows).set_index(["arm", "condition"])
    quartiles = pd.DataFrame(quartile_rows)
    summary.round(4).to_csv(out_dir / "direction_vs_magnitude.csv")
    quartiles.round(4).to_csv(out_dir / "direction_vs_magnitude_quartiles.csv", index=False)
    print(summary.round(3).to_string())
    print()
    print(quartiles.round(3).to_string(index=False))

    draw(summary, quartiles, out_dir)
    cfg.write_provenance(
        FIGURE_ID,
        datasets=[DATASET],
        params={"seeds": list(SEEDS), "metric": METRIC, "conditions": list(CONDITIONS), "n_quartiles": N_QUARTILES},
        extra={"flow_dir": str(flow_dir)},
        filename="provenance_direction_vs_magnitude.json",
    )
    print(f"\nwrote {out_dir}")


if __name__ == "__main__":
    main()
