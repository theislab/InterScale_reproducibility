"""SF X -- neighbourhood enrichment explains the symmetric part of the flow, not its direction.

COZIpy's neighbourhood enrichment preference (NEP, ``figures/SF_X_melton_CTxCT/cozi.py``) counts
how often two cell types are neighbours. Neighbourhood is an undirected relation, so NEP can
predict how much two types exchange (S, the symmetric part of the per-FOV information flow) but
not which of the two leads (K, the antisymmetric part). This script measures both, per FOV, for
both seed sweep arms and for two window -> FOV aggregations:

    max        the original pipeline: every window counts once, a pair absent from a window
               enters that window's average as 0
    weighted   each window weighted by its n_s * n_r cell pairs (src.flow_normalization_variants
               .compute_hierarchical_net_flow_cellweighted), so absent pairs do not enter

Per FOV, over the cell-type pairs NEP reports, Spearman of:

    S   vs  NEP_sym  = (z[a,b] + z[b,a]) / 2
    K   vs  NEP_anti = (z[a,b] - z[b,a]) / 2      (the only part of NEP that has a direction)

NEP is cached only for the two published example FOVs, ``1_10`` (T1D) and ``1_12`` (ND), so the
correlations are over one FOV's ~28 pairs each; read them as a check of the mechanism, not as
an estimate for the dataset. Running cozi.py over all 71 FOVs would turn it into one.

Run:

    python figures/SF_X_melton_flow_reproducibility/nep_vs_sk.py
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

# Both trailing markers are needed. pyproject sets isort's float_to_top, which would hoist this
# import above the sys.path block three lines up, where src is not importable yet; the skip
# marker stops that, and the noqa silences ruff's module-level-import-not-at-top for the
# position that is correct here.
from src.flow_normalization_variants import (  # noqa: E402  # isort: skip
    compute_hierarchical_net_flow_cellweighted,
    compute_hierarchical_net_flow_max_norm,
)
from src import load  # noqa: E402  # isort: skip

FIGURE_ID = "SF_X_melton_flow_reproducibility"
DATASET = "melton25"
SEEDS = (40, 41, 42, 43, 44)
ARMS = ("gene", "cell")
FOVS = ("1_10", "1_12")
NEP_RADIUS = 60
VARIANTS = {"max": compute_hierarchical_net_flow_max_norm, "weighted": compute_hierarchical_net_flow_cellweighted}

_spec = importlib.util.spec_from_file_location("permutation_null", Path(__file__).with_name("permutation_null.py"))
_pn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pn)


def parse_args():
    """Command-line options."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--flow-dir", type=Path, default=None, help="attn_*.npy (default: results_root)")
    p.add_argument("--fig-dir", type=Path, default=None, help="write outside the repo's figures/")
    return p.parse_args()


def nep_matrix(fov, cell_types):
    """NEP z as a cell-type x cell-type frame (index -> neighbour); NaN where not reported."""
    path = REPO / "figures" / "SF_X_melton_CTxCT" / f"cozi_nep_{fov}_cell_type_coarse_radius{NEP_RADIUS}.csv"
    df = pd.read_csv(path)
    mat = df.pivot(index="index_cell_type_name", columns="neighbor_cell_type_name", values="zscore")
    return mat.reindex(index=cell_types, columns=cell_types)


def main():
    """Correlate per-FOV S and K with NEP and write one table."""
    args = parse_args()
    if args.fig_dir is not None:
        os.environ["INTERSCALE_FIG_DIR"] = str(args.fig_dir)
    cfg = load(start=REPO)
    out_dir = cfg.fig_dir(FIGURE_ID)
    flow_dir = args.flow_dir or cfg.results_root() / "analysis" / DATASET / "interaction_flow"

    obs = _pn.read_obs(cfg.dataset_path(DATASET))
    cell_types = sorted(obs[_pn.CELL_TYPE_COL].unique())
    iu = np.triu_indices(len(cell_types), k=1)

    nep = {}
    for fov in FOVS:
        z = nep_matrix(fov, cell_types).to_numpy()
        nep[fov] = {"sym": ((z + z.T) / 2)[iu], "anti": ((z - z.T) / 2)[iu]}
        finite = np.isfinite(nep[fov]["sym"])
        print(
            f"NEP {fov}: {finite.sum()} pairs, mean |anti|/|sym| = "
            f"{np.nanmean(np.abs(nep[fov]['anti'])) / np.nanmean(np.abs(nep[fov]['sym'])):.3f}"
        )

    rows = []
    for arm in ARMS:
        for seed in SEEDS:
            attn = np.load(flow_dir / f"attn_{arm}_{seed}.npy")
            for vname, fn in VARIANTS.items():
                res = fn(
                    obs,
                    attn,
                    window_key=_pn.WINDOW_KEY,
                    sample_key=_pn.SAMPLE_KEY,
                    condition_key=None,
                    cell_type_col=_pn.CELL_TYPE_COL,
                    compute_net=False,
                    return_samples=True,
                )
                samples = res["all_samples"]["samples"]
                for fov in FOVS:
                    F = samples[fov].reindex(index=cell_types, columns=cell_types).to_numpy()
                    S, K = ((F + F.T) / 2)[iu], ((F - F.T) / 2)[iu]
                    ok = np.isfinite(nep[fov]["sym"]) & np.isfinite(S)
                    rows.append(
                        {
                            "arm": arm,
                            "seed": seed,
                            "variant": vname,
                            "fov": fov,
                            "n_pairs": int(ok.sum()),
                            "r_S_nep": spearmanr(S[ok], nep[fov]["sym"][ok])[0],
                            "r_absK_nep": spearmanr(np.abs(K[ok]), nep[fov]["sym"][ok])[0],
                            "r_K_nep_anti": spearmanr(K[ok], nep[fov]["anti"][ok])[0],
                        }
                    )
            del attn

    table = pd.DataFrame(rows)
    table.round(4).to_csv(out_dir / "nep_vs_sk.csv", index=False)
    summary = table.groupby(["variant", "arm", "fov"])[["r_S_nep", "r_absK_nep", "r_K_nep_anti"]].agg(["mean", "std"])
    summary.round(3).to_csv(out_dir / "nep_vs_sk_summary.csv")
    print(summary.round(3).to_string())

    cfg.write_provenance(
        FIGURE_ID,
        datasets=[DATASET],
        params={"seeds": list(SEEDS), "arms": list(ARMS), "fovs": list(FOVS), "nep_radius": NEP_RADIUS},
        extra={"flow_dir": str(flow_dir)},
        filename="provenance_nep_vs_sk.json",
    )


if __name__ == "__main__":
    main()
