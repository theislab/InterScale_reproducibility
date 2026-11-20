"""SF X -- permutation null for net flow: is a direction more than the windows' composition?

For one model (arm, seed), shuffles ``cell_type_coarse`` WITHIN each ``sliding_window_square``
window and recomputes net flow (``agg.T - agg``, per-window max normalisation, window -> FOV ->
condition mean). The shuffle keeps every window's cell-type composition and the relevance matrix
itself; it removes only which cell carries which label. A direction that survives it depends on
where the cell types sit in the attention, not on how many of each the window holds.

Tested, each against the null, with a two-sided empirical p (smallest value 1/(n+1)):

    sender score    row mean of the all_samples net flow per cell type (the gradient part of
                    the Hodge decomposition; positive = net sender)
    pair            each of the 36 upper-triangle all_samples net flow entries
    shift           T1D minus ND sender score per cell type

The null cannot say whether a PAIR carries signal beyond the sender ordering -- shuffling
destroys all cell-type structure at once -- so pair significance is inherited from the two
cell types' scores. That second question is the Hodge residual's, not this script's.

Net flow is computed with ``src.flow_normalization_variants``' copy of the original pipeline,
which matches interscale's ``compute_hierarchical_net_flow`` exactly; the unpermuted run is
checked against the cached per-model CSV before any permutation is drawn.

Run (one model per call; run_permutation_null.sbatch runs all ten as an array):

    python figures/SF_X_melton_flow_reproducibility/permutation_null.py --arm gene --seed 40
    python figures/SF_X_melton_flow_reproducibility/permutation_null.py --arm cell --seed 44 --n-permutations 200
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import h5py

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

# Both trailing markers are needed. pyproject sets isort's float_to_top, which would hoist this
# import above the sys.path block three lines up, where src is not importable yet; the skip
# marker stops that, and the noqa silences ruff's module-level-import-not-at-top for the
# position that is correct here.
from src.flow_normalization_variants import (  # noqa: E402  # isort: skip
    _agg_and_net,
    _sample_and_condition_aggregation,
    _window_cell_type_sums,
)
from src import load  # noqa: E402  # isort: skip

FIGURE_ID = "SF_X_melton_flow_reproducibility"
DATASET = "melton25"

WINDOW_KEY = "sliding_window_square"
SAMPLE_KEY = "slide_fov"
CONDITION_KEY = "condition"
CELL_TYPE_COL = "cell_type_coarse"
N_PERMUTATIONS = 100
RANDOM_SEED = 42


def parse_args():
    """Command-line options."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", required=True, choices=["gene", "cell"])
    p.add_argument("--seed", required=True, type=int, help="which model of the seed sweep")
    p.add_argument("--n-permutations", type=int, default=N_PERMUTATIONS)
    p.add_argument("--random-seed", type=int, default=RANDOM_SEED, help="seed of the label shuffle")
    p.add_argument("--flow-dir", type=Path, default=None, help="per-model CSVs and attn_*.npy (default: results_root)")
    p.add_argument("--fig-dir", type=Path, default=None, help="write outside the repo's figures/")
    p.add_argument("--refresh", action="store_true", help="recompute even if this model's null CSVs exist")
    return p.parse_args()


def read_obs(h5ad):
    """The four obs columns the pipeline touches, read without loading X."""

    def categorical(f, key):
        grp = f["obs"][key]
        cats = [c.decode() if isinstance(c, bytes) else c for c in grp["categories"][:]]
        return pd.Categorical.from_codes(grp["codes"][:], categories=cats)

    with h5py.File(h5ad, "r") as f:
        return pd.DataFrame({k: categorical(f, k) for k in (WINDOW_KEY, CELL_TYPE_COL, SAMPLE_KEY, CONDITION_KEY)})


def net_flow(obs, attn, cell_types):
    """``{condition: 9x9 net flow}`` for ND, T1D and all_samples from ONE pass over the windows.

    The per-window sums are the expensive part and do not depend on the condition grouping, so
    they are computed once and aggregated twice -- the same arithmetic as calling
    ``compute_hierarchical_net_flow_max_norm`` with and without ``condition_key``, at half the cost.
    """
    per_window = _window_cell_type_sums(obs, attn, WINDOW_KEY, CELL_TYPE_COL, cell_types)
    window_results = {}
    for win, (totals, counts) in per_window.items():
        _, net = _agg_and_net(totals, counts, cell_types, compute_net=True)
        denom = np.max(np.abs(net.values))
        window_results[win] = net / denom if denom > 0 else net
    out = {}
    for condition_key in (CONDITION_KEY, None):
        res = _sample_and_condition_aggregation(window_results, obs, WINDOW_KEY, SAMPLE_KEY, condition_key, cell_types)
        out.update({c: d["mean"].to_numpy() for c, d in res.items()})
    return out


def statistics(flows):
    """The tested quantities from one set of condition matrices, as flat labelled arrays."""
    scores = {c: m.mean(axis=1) for c, m in flows.items()}
    iu = np.triu_indices(flows["all_samples"].shape[0], k=1)
    return {
        "score": scores["all_samples"],
        "pair": flows["all_samples"][iu],
        "shift": scores["T1D"] - scores["ND"],
    }


def shuffle_within_windows(labels, window_codes, rng):
    """Permute ``labels`` inside every window; composition per window is unchanged."""
    out = labels.copy()
    order = np.argsort(window_codes, kind="stable")
    bounds = np.flatnonzero(np.diff(window_codes[order])) + 1
    for idx in np.split(order, bounds):
        out[idx] = labels[rng.permutation(idx)]
    return out


def summarise(observed, null, labels):
    """observed, null mean/sd, z and two-sided empirical p for one quantity."""
    mean, sd = null.mean(axis=0), null.std(axis=0)
    extreme = np.abs(null - mean) >= np.abs(observed - mean)
    return pd.DataFrame(
        {
            "observed": observed,
            "null_mean": mean,
            "null_sd": sd,
            "z": np.divide(observed - mean, sd, out=np.full_like(sd, np.nan), where=sd > 0),
            "p": (1 + extreme.sum(axis=0)) / (1 + null.shape[0]),
        },
        index=labels,
    )


def main():
    """Run the null for one model and write three CSVs."""
    args = parse_args()
    if args.fig_dir is not None:
        os.environ["INTERSCALE_FIG_DIR"] = str(args.fig_dir)
    cfg = load(start=REPO)
    flow_dir = args.flow_dir or cfg.results_root() / "analysis" / DATASET / "interaction_flow"
    out_dir = cfg.fig_dir(FIGURE_ID) / "null"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.arm}_{args.seed}"
    outputs = {k: out_dir / f"null_{k}_{tag}.csv" for k in ("score", "pair", "shift")}
    if not args.refresh and all(p.exists() for p in outputs.values()):
        print(f"{tag}: null CSVs exist; nothing to do (--refresh to recompute)")
        return

    obs = read_obs(cfg.dataset_path(DATASET))
    cell_types = sorted(obs[CELL_TYPE_COL].unique())
    attn = np.load(flow_dir / f"attn_{tag}.npy")

    t0 = time.time()
    observed_flows = net_flow(obs, attn, cell_types)
    cached = pd.read_csv(flow_dir / f"flow_{tag}.csv")
    for condition, mat in observed_flows.items():
        sub = cached[(cached["metric"] == "net_flow") & (cached["condition"] == condition)]
        ref = sub.pivot(index="sender", columns="receiver", values="flow").reindex(index=cell_types, columns=cell_types)
        if not np.allclose(mat, ref.to_numpy(), atol=1e-6):
            raise RuntimeError(f"{tag} {condition}: recomputed net flow differs from flow_{tag}.csv")
    print(f"{tag}: observed matches flow_{tag}.csv ({time.time() - t0:.1f}s per pass)", flush=True)
    observed = statistics(observed_flows)

    rng = np.random.default_rng(args.random_seed)
    labels = obs[CELL_TYPE_COL].to_numpy()
    window_codes = obs[WINDOW_KEY].cat.codes.to_numpy()
    null = {k: [] for k in observed}
    for i in range(args.n_permutations):
        shuffled = obs.copy()
        shuffled[CELL_TYPE_COL] = pd.Categorical(
            shuffle_within_windows(labels, window_codes, rng), categories=obs[CELL_TYPE_COL].cat.categories
        )
        for k, v in statistics(net_flow(shuffled, attn, cell_types)).items():
            null[k].append(v)
        if (i + 1) % 10 == 0:
            print(f"  {tag}: {i + 1}/{args.n_permutations} ({time.time() - t0:.0f}s)", flush=True)

    iu = np.triu_indices(len(cell_types), k=1)
    pair_labels = pd.MultiIndex.from_arrays(
        [np.array(cell_types)[iu[0]], np.array(cell_types)[iu[1]]], names=["sender", "receiver"]
    )
    index = {
        "score": pd.Index(cell_types, name="cell_type"),
        "pair": pair_labels,
        "shift": pd.Index(cell_types, name="cell_type"),
    }
    for k, path in outputs.items():
        table = summarise(observed[k], np.stack(null[k]), index[k])
        table.insert(0, "seed", args.seed)
        table.insert(0, "arm", args.arm)
        table.to_csv(path)
    print(f"{tag}: wrote {out_dir} ({time.time() - t0:.0f}s)")

    cfg.write_provenance(
        FIGURE_ID,
        datasets=[DATASET],
        params={
            "arm": args.arm,
            "seed": args.seed,
            "n_permutations": args.n_permutations,
            "random_seed": args.random_seed,
            "window_key": WINDOW_KEY,
            "sample_key": SAMPLE_KEY,
            "cell_type_col": CELL_TYPE_COL,
        },
        extra={"flow_dir": str(flow_dir)},
        filename=f"null/provenance_null_{tag}.json",
    )


if __name__ == "__main__":
    main()
