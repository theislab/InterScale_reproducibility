"""Per-model extraction for the embedding-dimension sweep (R1.5) and the seed stability (R2.4).

For one dataset, one embedding width E and one seed, this loads the trained model, runs the
manuscript gene-program pipeline and writes what `emb_sweep_stability.qmd` reads:

- ``seed<N>_arrays.npz`` and ``seed<N>_meta.json`` in the format
  :func:`src.loading_stability.load_seed_arrays` reads (decoder weights, standardized loadings,
  embeddings, per-gene sd, selected dimensions, the top-K program);
- ``seed<N>_permutation_<component>.csv.gz``: the permutation test of every selected dimension;
- ``seed<N>_selection.json``: the top-K program (a) and the size-matched permutation set (c);
- ``seed<N>_moran.csv``: Moran's I scale statistics of every latent dimension;
- ``seed<N>_metrics.json``: the validation metrics wandb logged, and r(H_local, H_global).

The settings below are the manuscript's (Fig. 3 for legnini23, Fig. 4 for melton25), with the
corrected standardization (local loadings scaled by the local embedding).

Usage, inside the interscale container::

    run_interscale.sh notebooks/figures/SF_X_emb_sweep_stability/extract_emb_sweep.py \
        --dataset legnini23 --E 32 --seed 40
"""

# %%
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src import load, load_sweep_models  # noqa: E402
from src.decoder_stability import dim_embedding_adata  # noqa: E402
from src.loading_stability import permutation_test_loadings, size_matched_selection  # noqa: E402

# %%
# Analysis parameters, copied from the manuscript figure notebooks
# (notebooks/figures/F3_legnini_analysis/gene_loadings.qmd, F4_melton_anlaysis/gene_loadings.qmd).
SETTINGS = {
    "legnini23": {"task": "node_reg", "cumulative_cutoff": 0.4, "condition": "SHH"},
    "melton25": {"task": "node_reg", "cumulative_cutoff": 0.2, "condition": "T1D"},
}
N_TOP = 5  # genes per dimension
RANK_BY = "loading_x_sd"  # |loading| x sd(expression)
MIN_FRAC = 0.2  # fraction of cells with expression > 0 a gene needs to be ranked
SPECIFICITY_MIN = 1.5
KS = (4, 8, 16, 32, 64, 128)  # Moran's I neighbourhood sizes
K_SPLIT = 16  # k <= 16 local, k >= 16 global
N_PERMUTATIONS = 1000
ALPHA = 0.05  # FDR, per dimension
COMPONENTS = ("local", "global")
METRICS = (
    "val_loss",
    "val_local_loss",
    "val_global_loss",
    "val_cosine_similarity",
    "val_r2",
    "val_masked_r2",
    "val_pearson_corr",
    "epoch",
)


def dense(m) -> np.ndarray:
    """Dense float64 copy of a layer that may be sparse."""
    return np.asarray(m.toarray() if hasattr(m, "toarray") else m, dtype=np.float64)


def cross_corr_abs_mean(A: np.ndarray, B: np.ndarray) -> float:
    """Mean |Pearson r| over all (column of A, column of B) pairs; constant columns are dropped."""
    A = A[:, A.std(0) > 0]
    B = B[:, B.std(0) > 0]
    A = (A - A.mean(0)) / A.std(0)
    B = (B - B.mean(0)) / B.std(0)
    return float(np.abs(A.T @ B / len(A)).mean())


# %%
def extract(dataset: str, E: int, seed: int, out_root: Path, overwrite: bool = False) -> None:
    """Run the pipeline for one model and write its outputs to ``out_root/<dataset>/ne<E>/``."""
    from interscale.evaluation import calculate_dim_importance, gene_loadings, get_genes_dim
    import interscale as isc

    out = out_root / dataset / f"ne{E}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / f"seed{seed}_metrics.json").exists() and not overwrite:
        print(f"{out}/seed{seed}: done already, skipping (pass --overwrite to redo)")
        return

    t0 = time.time()
    s = SETTINGS[dataset]
    cfg = load(start=HERE)
    cols = cfg.data(dataset)
    sweep_id = cfg.sweep(dataset, "emb_sweep", f"ne{E}")

    sweep = load_sweep_models(dataset, s["task"], sweep_id, seeds=[seed])
    metrics = sweep.runs_frame(metrics=METRICS).iloc[0].to_dict()
    adata = sweep.read_adata()
    adata, model = sweep.run_inference(adata, seed, prefix=f"{seed}")
    adata.obsm.pop(f"{seed}_attn_matrix", None)
    layer = cols["layer_key"]
    n_embed = adata.obsm[f"{seed}_global_emb"].shape[1]
    if n_embed != E:
        raise ValueError(f"sweep {sweep_id} seed {seed} has n_embed {n_embed}, expected {E}")

    # --- standardized loadings, local scaled by the LOCAL embedding -------------------------
    gene_loadings(
        adata,
        model,
        layer_key=layer,
        local_latent_key=f"{seed}_local_emb",
        global_latent_key=f"{seed}_global_emb",
        local_varm_key=f"{seed}_local_std_gene_loadings",
        global_varm_key=f"{seed}_global_std_gene_loadings",
    )

    X = dense(adata.layers[layer])
    frac = (X > 0).mean(0)
    var_names = np.asarray(adata.var_names).astype(str)
    pool = var_names[frac >= MIN_FRAC]

    dims, programs, perm_tables, sel_c, importance = {}, {}, {}, {}, {}
    for which in COMPONENTS:
        res = calculate_dim_importance(
            adata,
            which=which,
            prefix=seed,
            mode="full",
            use_ratio=True,
            cumulative_cutoff=s["cumulative_cutoff"],
            spacing=2,
        )
        dims[which] = [int(d) for d in res["dims_left"]]
        imp = np.full(n_embed, np.nan)
        imp[np.asarray(res["dim_sorted"], dtype=int)] = np.asarray(res["y_sorted"], dtype=float)
        importance[which] = imp

        df = get_genes_dim(
            adata,
            which=which,
            prefix=seed,
            dims=None,  # the selection calculate_dim_importance stored at the cutoff
            n_top=N_TOP,
            X_layer=layer,
            min_frac=MIN_FRAC,
            rank_by=RANK_BY,
            enforce_specificity=True,
            specificity_min=SPECIFICITY_MIN,
            plot=False,
        )
        programs[which] = [str(g) for g in df.index]

        S = np.asarray(adata.varm[f"{seed}_{which}_std_gene_loadings"], dtype=np.float64)
        Z = np.asarray(adata.obsm[f"{seed}_{which}_emb"], dtype=np.float64)
        perm_tables[which] = permutation_test_loadings(
            Z,
            X,
            dims=dims[which],
            gene_names=var_names,
            B=N_PERMUTATIONS,
            random_state=seed,
            statistic="marginal",
            fdr_scope="per_dimension",
            decoder_loadings=S,
        )
        perm_tables[which].to_csv(out / f"seed{seed}_permutation_{which}.csv.gz", index=False)
        sel_c[which] = size_matched_selection(perm_tables[which], set(pool), len(programs[which]), alpha=ALPHA)
        print(
            f"  {which}: {len(dims[which])} dims, top-K program {len(programs[which])} genes, "
            f"size-matched permutation set {len(sel_c[which])} genes"
        )

    # --- Moran's I scale statistics of every latent dimension, on the manuscript condition ---
    emb = dim_embedding_adata(adata, seed)
    emb = emb[emb.obs[cols["condition_key"]] == s["condition"]].copy()
    isc.tl.moran_scale(emb, ks=KS, graph="knn", split=K_SPLIT, library_key=cols["sample_key"], per_library=True)
    emb.uns["moran_scale"]["stats"].to_csv(out / f"seed{seed}_moran.csv", index=False)

    # --- r(H_local, H_global) on the validation cells -----------------------------------------
    split_key = sweep.cfg_for(seed).dataset.split_key
    val = (adata.obs[split_key].astype(str) == "val").to_numpy()
    metrics["r_local_global_val"] = cross_corr_abs_mean(
        np.asarray(adata.obsm[f"{seed}_local_emb"])[val], np.asarray(adata.obsm[f"{seed}_global_emb"])[val]
    )
    metrics["n_val_cells"] = int(val.sum())

    # --- write ---------------------------------------------------------------------------------
    core = model.module.state_dict()
    np.savez_compressed(
        out / f"seed{seed}_arrays.npz",
        var_names=var_names.astype(object),
        W_local=core["local_module.decoder.decoder.weight"].detach().cpu().numpy(),
        W_global=core["global_module.decoder.decoder.weight"].detach().cpu().numpy(),
        S_local=np.asarray(adata.varm[f"{seed}_local_std_gene_loadings"]),
        S_global=np.asarray(adata.varm[f"{seed}_global_std_gene_loadings"]),
        Z_local=np.asarray(adata.obsm[f"{seed}_local_emb"], dtype=np.float32),
        Z_global=np.asarray(adata.obsm[f"{seed}_global_emb"], dtype=np.float32),
        x_std=X.std(0, ddof=1),
        x_var=X.var(0, ddof=1),
        frac=frac,
        importance_local=importance["local"],
        importance_global=importance["global"],
        dims_local=np.asarray(dims["local"], dtype=int),
        dims_global=np.asarray(dims["global"], dtype=int),
    )
    meta = {
        "dataset": dataset,
        "E": int(E),
        "seed": int(seed),
        "sweep_id": sweep_id,
        "run_id": metrics.get("run_id"),
        "n_obs": int(adata.n_obs),
        "n_vars": int(adata.n_vars),
        "n_embed": int(n_embed),
        "cumulative_cutoff": s["cumulative_cutoff"],
        "n_top": N_TOP,
        "min_frac": MIN_FRAC,
        "pool_size": int(len(pool)),
        "dims_local": dims["local"],
        "dims_global": dims["global"],
        "program_local": programs["local"],
        "program_global": programs["global"],
    }
    (out / f"seed{seed}_meta.json").write_text(json.dumps(meta, indent=2))
    selection = {
        "a_topk": programs,
        "c_size_matched": sel_c,
        "pool": pool.tolist(),
    }
    (out / f"seed{seed}_selection.json").write_text(json.dumps(selection, indent=2))
    # Written last: its presence marks the model as done.
    (out / f"seed{seed}_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    print(f"{dataset} E={E} seed={seed}: done in {time.time() - t0:.0f}s -> {out}")


# %%
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", required=True, choices=sorted(SETTINGS))
    p.add_argument("--E", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    root = Path(load(start=HERE).results_root()) / "analysis" / "emb_sweep"
    extract(args.dataset, args.E, args.seed, root, overwrite=args.overwrite)
