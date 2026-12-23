"""Tables for `emb_sweep_stability.qmd`, built from what `extract_emb_sweep.py` wrote.

One function per table in the reviewer brief (A1-A4, B1-B3). Every function takes the dict
:func:`load_models` returns, so the notebook reads the disk once.
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from src.loading_stability import intersection_null_test

COMPONENTS = ("local", "global")


# ------------------------------------------------------------------------------------------
# loading
# ------------------------------------------------------------------------------------------
def load_models(root: Path, datasets, Es, seeds) -> tuple[dict, pd.DataFrame]:
    """Read every extracted model under ``root/<dataset>/ne<E>/``.

    Returns ``(models, missing)``. ``models[(dataset, E, seed)]`` holds ``meta``, ``selection``,
    ``metrics``, ``moran`` and the npz arrays ``S_local``, ``S_global``, ``x_var``.
    ``missing`` lists the models not extracted yet, so a partial sweep still renders.
    """
    models, missing = {}, []
    for ds in datasets:
        for E in Es:
            for s in seeds:
                d = Path(root) / ds / f"ne{E}"
                if not (d / f"seed{s}_metrics.json").exists():
                    missing.append({"dataset": ds, "E": E, "seed": s})
                    continue
                z = np.load(d / f"seed{s}_arrays.npz", allow_pickle=True)
                models[(ds, E, s)] = {
                    "meta": json.loads((d / f"seed{s}_meta.json").read_text()),
                    "selection": json.loads((d / f"seed{s}_selection.json").read_text()),
                    "metrics": json.loads((d / f"seed{s}_metrics.json").read_text()),
                    "moran": pd.read_csv(d / f"seed{s}_moran.csv"),
                    "var_names": np.asarray([str(g) for g in z["var_names"]]),
                    "S_local": np.asarray(z["S_local"]),
                    "S_global": np.asarray(z["S_global"]),
                    "x_var": np.asarray(z["x_var"]),
                }
    return models, pd.DataFrame(missing, columns=["dataset", "E", "seed"])


def gene_set(m: dict, component: str, selection: str) -> set[str]:
    """One model's selected genes for one component under one selection rule."""
    return set(m["selection"][selection][component])


# ------------------------------------------------------------------------------------------
# A. embedding-dimension sweep
# ------------------------------------------------------------------------------------------
def table_a1(models: dict) -> pd.DataFrame:
    """A1: validation performance per dataset x E x seed."""
    rows = []
    for (ds, E, s), m in sorted(models.items()):
        mt = m["metrics"]
        rows.append(
            {
                "dataset": ds,
                "E": E,
                "seed": s,
                "run_id": mt.get("run_id"),
                "val_loss": mt.get("val_loss"),
                "val_local_loss": mt.get("val_local_loss"),
                "val_global_loss": mt.get("val_global_loss"),
                "val_cosine_similarity": mt.get("val_cosine_similarity"),
                "val_r2": mt.get("val_r2"),
                "val_masked_r2": mt.get("val_masked_r2"),
                "val_pearson_corr": mt.get("val_pearson_corr"),
                "mean_abs_r_local_global_val": mt.get("r_local_global_val"),
                "best_epoch": mt.get("epoch"),
            }
        )
    return pd.DataFrame(rows)


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else np.nan


def table_a2(models: dict, e_star: dict, selection: str, n_draws: int = 1000, random_state: int = 0) -> pd.DataFrame:
    """A2: gene-set agreement of each width with E*, same seed, against a size-matched null.

    The null draws two random sets of the observed sizes, uniformly from the same gene pool
    (genes passing ``min_frac``), and averages their Jaccard index over ``n_draws`` draws.
    """
    rng = np.random.default_rng(random_state)
    rows = []
    for (ds, E, s), m in sorted(models.items()):
        ref = models.get((ds, e_star[ds], s))
        if ref is None:
            continue
        pool = np.asarray(m["selection"]["pool"])
        for comp in COMPONENTS:
            other = "global" if comp == "local" else "local"
            A, R = gene_set(m, comp, selection), gene_set(ref, comp, selection)
            na, nr = min(len(A), len(pool)), min(len(R), len(pool))
            null = [
                _jaccard(set(rng.choice(pool, na, replace=False)), set(rng.choice(pool, nr, replace=False)))
                for _ in range(n_draws)
            ]
            R_other, A_other = gene_set(ref, other, selection), gene_set(m, other, selection)
            rows.append(
                {
                    "dataset": ds,
                    "E": E,
                    "seed": s,
                    "component": comp,
                    "n_dims_selected": len(m["meta"][f"dims_{comp}"]),
                    "n_genes_selected": len(A),
                    "jaccard_with_Estar": _jaccard(A, R),
                    "jaccard_null_mean": float(np.nanmean(null)),
                    # Of the genes this component selects at E*, the fraction the OTHER component
                    # selects at E: how many genes switch scale when only the width changes.
                    f"frac_Estar_{comp}_in_E_{other}": len(R & A_other) / len(R) if R else np.nan,
                    "pool_size": len(pool),
                }
            )
    return pd.DataFrame(rows)


def table_a3(models: dict) -> pd.DataFrame:
    """A3: Moran's I local index of every selected dimension."""
    rows = []
    for (ds, E, s), m in sorted(models.items()):
        li = m["moran"].set_index("feature")["local_index"]
        for comp in COMPONENTS:
            for d in m["meta"][f"dims_{comp}"]:
                rows.append(
                    {
                        "dataset": ds,
                        "E": E,
                        "seed": s,
                        "component": comp,
                        "dimension": int(d),
                        "local_index": float(li[f"dim_{comp}_{int(d)}"]),
                    }
                )
    return pd.DataFrame(rows)


def test_a3(a3: pd.DataFrame) -> pd.DataFrame:
    """Per dataset x E: median local index of local and global dimensions, two-sided Mann-Whitney U.

    Dimensions are pooled over seeds. Each dimension is one observation.
    """
    rows = []
    for (ds, E), g in a3.groupby(["dataset", "E"]):
        loc = g.loc[g.component == "local", "local_index"].to_numpy()
        glo = g.loc[g.component == "global", "local_index"].to_numpy()
        res = mannwhitneyu(loc, glo, alternative="two-sided") if len(loc) and len(glo) else None
        rows.append(
            {
                "dataset": ds,
                "E": E,
                "n_local_dims": len(loc),
                "n_global_dims": len(glo),
                "median_local_index_local_dims": float(np.median(loc)) if len(loc) else np.nan,
                "median_local_index_global_dims": float(np.median(glo)) if len(glo) else np.nan,
                "local_above_global": bool(np.median(loc) > np.median(glo)) if res else None,
                "U": float(res.statistic) if res else np.nan,
                "p_mannwhitney": float(res.pvalue) if res else np.nan,
            }
        )
    return pd.DataFrame(rows)


def resolve_gene(name: str, var_names) -> str | None:
    """The panel's spelling of a gene name (``NKX6-1`` is ``NKX6.1`` in legnini23)."""
    var = set(var_names)
    for cand in (name, name.replace("-", "."), name.replace(".", "-")):
        if cand in var:
            return cand
    return None


def table_a4(models: dict, named_genes: dict, selection: str) -> pd.DataFrame:
    """A4: status of each manuscript gene per dataset x E x seed: local / global / both / none."""
    rows = []
    for (ds, E, s), m in sorted(models.items()):
        L, G = gene_set(m, "local", selection), gene_set(m, "global", selection)
        for name in named_genes[ds]:
            g = resolve_gene(name, m["var_names"])
            status = "not in panel" if g is None else {
                (True, True): "both", (True, False): "local", (False, True): "global", (False, False): "none"
            }[(g in L, g in G)]
            rows.append({"dataset": ds, "E": E, "seed": s, "gene": name, "panel_name": g, "status": status})
    return pd.DataFrame(rows)


def summarise_a4(a4: pd.DataFrame) -> pd.DataFrame:
    """Per gene x E: the most frequent status over seeds and how many seeds have it."""
    def mode(g):
        vc = g["status"].value_counts()
        return pd.Series({"status": vc.index[0], "n_seeds": int(vc.iloc[0]), "n_models": int(len(g))})

    out = a4.groupby(["dataset", "gene", "E"]).apply(mode, include_groups=False).reset_index()
    stable = out.groupby(["dataset", "gene"])["status"].agg(lambda v: v.nunique() == 1 and v.iloc[0] != "none")
    out["same_status_all_E"] = out.set_index(["dataset", "gene"]).index.map(stable)
    return out


# ------------------------------------------------------------------------------------------
# B. seed stability at E*
# ------------------------------------------------------------------------------------------
def seed_sets(models: dict, ds: str, E: int, comp: str, selection: str) -> dict[int, list[str]]:
    """``{seed: genes}`` for one dataset, width and component."""
    return {s: sorted(gene_set(m, comp, selection)) for (d, e, s), m in models.items() if d == ds and e == E}


def table_b1(models: dict, e_star: dict, selection: str, n_draws: int = 1000) -> pd.DataFrame:
    """B1: mean intersection size over all k-subsets of seeds, against nulls A and B.

    Null A draws size-matched sets uniformly from the pool. Null B draws them with probability
    proportional to each gene's expression variance (mean over seeds), so that a selection that
    simply prefers high-variance genes does not count as stable.
    """
    rows = []
    for ds, E in e_star.items():
        ms = [m for (d, e, s), m in models.items() if d == ds and e == E]
        if not ms:
            continue
        pool = list(ms[0]["selection"]["pool"])
        idx = pd.Index(ms[0]["var_names"]).get_indexer(pool)
        var = np.mean([m["x_var"][idx] for m in ms], axis=0)
        for comp in COMPONENTS:
            sets = seed_sets(models, ds, E, comp, selection)
            a = intersection_null_test(sets, pool, n_draws=n_draws, random_state=1)
            b = intersection_null_test(sets, pool, weights=var, n_draws=n_draws, random_state=2)
            t = a.rename(columns={"null_mean": "nullA_mean", "null_q025": "nullA_q025", "null_q975": "nullA_q975", "p": "p_nullA"})
            for c in ("null_mean", "null_q025", "null_q975"):
                t[c.replace("null", "nullB")] = b[c].to_numpy()
            t["p_nullB"] = b["p"].to_numpy()
            t.insert(0, "component", comp)
            t.insert(0, "E", E)
            t.insert(0, "dataset", ds)
            t["n_seeds"] = len(sets)
            t["mean_set_size"] = float(np.mean([len(v) for v in sets.values()]))
            t["pool_size"] = len(pool)
            rows.append(t)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def table_b2(models: dict, e_star: dict, selection: str, named_genes: dict, min_seeds: int = 4) -> pd.DataFrame:
    """B2: genes selected in at least ``min_seeds`` seeds, with their standardized loading.

    Dimensions are not aligned across seeds, so a gene's loading in one seed is its largest
    absolute standardized loading over that seed's selected dimensions, with its sign. The sign
    of a latent dimension is arbitrary and differs between seeds, so the signed mean tends to
    zero; ``mean_abs_std_loading`` is the magnitude to report.
    """
    rows = []
    for ds, E in e_star.items():
        keys = sorted(k for k in models if k[0] == ds and k[1] == E)
        named = {resolve_gene(n, models[keys[0]]["var_names"]) for n in named_genes[ds]} if keys else set()
        for comp in COMPONENTS:
            counts: dict[str, int] = {}
            for k in keys:
                for g in gene_set(models[k], comp, selection):
                    counts[g] = counts.get(g, 0) + 1
            for g, c in counts.items():
                if c < min_seeds:
                    continue
                vals = []
                for k in keys:
                    m = models[k]
                    if g not in gene_set(m, comp, selection):
                        continue
                    gi = int(np.where(m["var_names"] == g)[0][0])
                    S = m[f"S_{comp}"][gi, m["meta"][f"dims_{comp}"]]
                    vals.append(float(S[np.argmax(np.abs(S))]))
                rows.append(
                    {
                        "dataset": ds,
                        "E": E,
                        "component": comp,
                        "gene": g,
                        "n_seeds": c,
                        "in_all_seeds": c == len(keys),
                        "mean_std_loading": float(np.mean(vals)),
                        "sd_std_loading": float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan,
                        "mean_abs_std_loading": float(np.mean(np.abs(vals))),
                        "sd_abs_std_loading": float(np.std(np.abs(vals), ddof=1)) if len(vals) > 1 else np.nan,
                        "named_in_manuscript": g in named,
                    }
                )
    cols = ["dataset", "E", "component", "gene", "n_seeds", "in_all_seeds", "mean_std_loading", "sd_std_loading", "mean_abs_std_loading", "sd_abs_std_loading", "named_in_manuscript"]
    return pd.DataFrame(rows, columns=cols).sort_values(["dataset", "component", "n_seeds", "gene"], ascending=[True, True, False, True])


def table_b3(models: dict, e_star: dict, selection: str) -> pd.DataFrame:
    """B3: genes selected as local in one seed and as global in another seed."""
    rows = []
    for ds, E in e_star.items():
        L = seed_sets(models, ds, E, "local", selection)
        G = seed_sets(models, ds, E, "global", selection)
        union = set().union(*map(set, L.values()), *map(set, G.values()))
        switch = {
            g for s1, s2 in combinations(sorted(L), 2) for a, b in ((s1, s2), (s2, s1)) for g in set(L[a]) & set(G[b])
        }
        rows.append(
            {
                "dataset": ds,
                "E": E,
                "n_genes_selected_any": len(union),
                "n_genes_switching": len(switch),
                "frac_switching": len(switch) / len(union) if union else np.nan,
                "genes_switching": ";".join(sorted(switch)),
            }
        )
    return pd.DataFrame(rows)


def table_b_counts(models: dict, e_star: dict, selection: str) -> pd.DataFrame:
    """Number of genes selected in exactly 1..n seeds, per dataset and component (plot B2)."""
    rows = []
    for ds, E in e_star.items():
        for comp in COMPONENTS:
            sets = seed_sets(models, ds, E, comp, selection)
            counts = pd.Series([g for v in sets.values() for g in v]).value_counts()
            for k in range(1, len(sets) + 1):
                rows.append({"dataset": ds, "component": comp, "n_seeds": k, "n_genes": int((counts == k).sum())})
    return pd.DataFrame(rows)
