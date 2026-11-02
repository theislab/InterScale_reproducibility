"""
interscale_communication_score.py
=================================
Per-cell *communication score* from InterScale decoder loadings, plus the
multi-scale Moran's I linkage. Everything here is POST-HOC on already-trained
embeddings and decoders — there is NO retraining.

Score (per informative embedding dimension e, per cell i):

        s_ie = sum_{f in topN(e)}  Ghat_fe * xtilde_if

    Ghat_fe  = signed standardized loading G_fe, L1-normalized over the top-N
               gene set of dimension e   (so sum_f |Ghat_fe| = 1, signs kept)
    xtilde_if= per-cell z-scored log-normalized expression of gene f
               (x_if - mean_f) / sd_f      <-- NOTE: this is the per-cell
               expression z-score, which is a DIFFERENT object from the loading
               standardization already in G_fe. Both are needed.

    G_fe     = W_fe * sd(H_e) / sd(X_f)    (your existing standardized loading;
               pass it in, or compute with standardized_loadings()).

Why MEASURED expression and not the decoder reconstruction: the decoders are
linear, so the reconstructed contribution of a single dimension is W_fe*H_ie,
whose gene-sum is H_ie*(const) — i.e. exactly collinear with the embedding H_ie.
Using measured expression is what makes the score an independent, gene-grounded
quantity rather than a relabeled embedding.

The per-dimension scores s_ie are the product and are returned as they are, one column per
informative dimension, each built ONLY from that dimension's own top-N genes. Collapsing them
mixes programs that may have different spatial scales: on legnini23 the best single dimension
reaches Moran's I AUC 0.49 where the L2 aggregate over five dimensions reaches 0.26.

Per-scale aggregation is also provided, for the gene-set-level controls and for a single map:
    S_local  / S_global, computed BOTH as
        - L2 magnitude  : sqrt(sum_e s_ie^2)            (always >= 0; for Moran's I)
        - signed sum    : sum_e s_ie   (after orientation fix; for spatial maps)

Linkage: multi-scale Moran's I (k = 4,8,16,32,64,128) of the per-cell scores,
local vs global, with two controls to defuse gene-selection circularity:
    (1) random gene sets matched for mean expression  -> null band
    (2) local<->global gene-set swap                  -> is the separation a
                                                         property of the programs?
Optional: ligand-receptor enrichment of each dimension's top-N genes.

Dependencies: numpy, scipy, scikit-learn, pandas (anndata/scanpy only for IO,
matplotlib only for the figure). squidpy is NOT required (self-contained Moran's I)
but you may swap in your own Methods function to stay identical to the paper.

Author-facing hooks you MUST adapt to your objects are marked  # >>> ADAPT.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

KS_DEFAULT = (4, 8, 16, 32, 64, 128)
K_SPLIT = 16  # local/global crossover used in the Methods

# ----------------------------------------------------------------------------- #
# 1. Standardized loadings (skip if you already have G_local / G_global)
# ----------------------------------------------------------------------------- #
def standardized_loadings(W, H, X):
    """Standardized gene loading  G_fe = W_fe * sd(H_e) / sd(X_f).

    W : (n_genes, n_dims) decoder weight matrix for one scale.
    H : (n_cells, n_dims) latent embedding for the same scale (GCN output for
        local, transformer output for global).
    X : (n_cells, n_genes) log-normalized expression used when training.
    Returns G : (n_genes, n_dims).
    """
    sd_H = H.std(axis=0)                       # (n_dims,)
    sd_X = np.asarray(X).std(axis=0)           # (n_genes,)
    sd_X = np.where(sd_X == 0, 1.0, sd_X)
    return W * sd_H[None, :] / sd_X[:, None]


# ----------------------------------------------------------------------------- #
# 2. Per-cell score
# ----------------------------------------------------------------------------- #
def zscore_expression(X):
    """Per-gene z-score of expression. X : (n_cells, n_genes) dense array."""
    X = np.asarray(X, dtype=float)
    mu = X.mean(0)
    sd = X.std(0)
    sd = np.where(sd == 0, 1.0, sd)
    return (X - mu) / sd


def _top_n_idx(g_col, n, *, rank_col=None, gene_mask=None):
    """Indices of the n genes ranked highest for one dimension.

    rank_col  : ranking quantity, defaults to |g_col| (the method sheet's rule). Pass
                |G_fe| * sd(X_f) = |W_fe * sd(H_e)| to rank by the gene's absolute swing
                instead -- see `rank_by` in run_from_adata for why that matters.
    gene_mask : boolean over genes; False genes can never be selected.
    """
    score = np.abs(g_col if rank_col is None else rank_col).astype(float)
    if gene_mask is not None:
        score = np.where(np.asarray(gene_mask, bool), score, -np.inf)
    return np.argsort(-score)[:n]


def score_dimension(Xz, g_col, n, *, rank_col=None, gene_mask=None):
    """Per-cell score for ONE dimension (signed, loading-weighted mean of z-expr).

    Selection may be re-ranked / restricted, but the WEIGHTS are always the signed
    standardized loadings of the selected genes, L1-normalized — that is the definition.
    """
    idx = _top_n_idx(g_col, n, rank_col=rank_col, gene_mask=gene_mask)
    w = g_col[idx].astype(float)
    denom = np.abs(w).sum()
    if denom == 0:
        return np.zeros(Xz.shape[0]), idx
    w = w / denom                              # signed, L1-normalized
    return Xz[:, idx] @ w, idx


def score_dimensions(Xz, G, dims, n, *, rank=None, gene_mask=None):
    """Score a set of dimensions. Returns (S_dims (cells x len(dims)), {e: gene_idx}).

    rank : optional (n_genes x n_dims) ranking matrix, same layout as G.
    """
    cols, used = [], {}
    for e in dims:
        s, idx = score_dimension(Xz, G[:, e], n,
                                 rank_col=None if rank is None else rank[:, e],
                                 gene_mask=gene_mask)
        cols.append(s)
        used[e] = idx
    return np.column_stack(cols) if cols else np.empty((Xz.shape[0], 0)), used


def fix_orientation(S_dims, H_dims):
    """Flip each dimension's sign so corr(s_ie, H_ie) > 0 (autoencoder dims have
    arbitrary sign). Returns (oriented copy, flip mask)."""
    S = S_dims.copy()
    flips = np.ones(S.shape[1])
    for j in range(S.shape[1]):
        if np.std(S[:, j]) == 0 or np.std(H_dims[:, j]) == 0:
            continue
        if np.corrcoef(S[:, j], H_dims[:, j])[0, 1] < 0:
            S[:, j] *= -1
            flips[j] = -1
    return S, flips


def aggregate(S_dims, mode="l2"):
    """Collapse per-dimension scores to one per cell. mode in {'l2','signed'}."""
    if mode == "l2":
        return np.sqrt((S_dims ** 2).sum(1))
    if mode == "signed":
        return S_dims.sum(1)
    raise ValueError("mode must be 'l2' or 'signed'")


# ----------------------------------------------------------------------------- #
# 3. Multi-scale Moran's I (self-contained; row-standardized kNN weights)
# ----------------------------------------------------------------------------- #
def morans_I(coords, x, k):
    """Moran's I of vector x on a row-standardized kNN graph (self excluded)."""
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k + 1).fit(coords)
    _, idx = nn.kneighbors(coords)
    idx = idx[:, 1:]                           # drop self column
    z = np.asarray(x, float) - np.mean(x)
    nbr = z[idx].mean(1)                        # row-standardized neighbour mean
    denom = (z ** 2).sum()
    return float((z * nbr).sum() / denom) if denom else np.nan


def multiscale_moran(coords, x, ks=KS_DEFAULT):
    return np.array([morans_I(coords, x, k) for k in ks])


def auc_local_index(I, ks=KS_DEFAULT, k_split=K_SPLIT):
    """Area under the Moran's I curve (normalized over log2 k) plus the 'local
    index' = decay slope below vs above k_split (matches the Methods decomposition)."""
    lk = np.log2(ks)
    auc = np.trapezoid(I, lk) / (lk[-1] - lk[0])
    below = np.array(ks) <= k_split
    above = np.array(ks) >= k_split
    slope = lambda m: np.polyfit(lk[m], I[m], 1)[0] if m.sum() >= 2 else np.nan
    return {"auc": auc, "slope_local": slope(below), "slope_global": slope(above)}


# ----------------------------------------------------------------------------- #
# 4. Controls
# ----------------------------------------------------------------------------- #
def random_geneset_control(Xz, coords, n_genes, X_for_mean, ks=KS_DEFAULT,
                           n_draws=50, rng=None, gene_mask=None):
    """Null band: random gene sets matched for mean expression. Scores use equal
    weights (gene selection, not loadings, is what we null out). Returns
    (I_curves (n_draws x len(ks)), auc_draws (n_draws,)).

    gene_mask restricts the draw to the same genes the real sets could be drawn from; without
    it the null is sampled from a larger pool than the real sets and the two are not
    comparable."""
    rng = np.random.default_rng(rng)
    mean_expr = np.asarray(X_for_mean).mean(0)
    order = np.argsort(mean_expr)
    if gene_mask is not None:
        order = order[np.asarray(gene_mask, bool)[order]]
    curves, aucs = [], []
    for _ in range(n_draws):
        # stratified-by-expression draw: sample within deciles to match the
        # expression profile of a real top-N set
        pick = _expr_matched_draw(order, n_genes, rng)
        s = Xz[:, pick].mean(1)
        I = multiscale_moran(coords, s, ks)
        curves.append(I)
        aucs.append(auc_local_index(I, ks)["auc"])
    return np.array(curves), np.array(aucs)


def _expr_matched_draw(order_by_expr, n_genes, rng):
    deciles = np.array_split(order_by_expr, 10)
    per = max(1, n_genes // 10)
    pick = np.concatenate([rng.choice(d, size=min(per, len(d)), replace=False)
                           for d in deciles])
    return pick[:n_genes]


def detection_mask(X, min_frac=0.01):
    """Genes detected in at least `min_frac` of cells.

    A gene detected in almost no cell has sd(X_f) ~ 0, so its standardized loading
    G_fe = W_fe * sd(H_e) / sd(X_f) is 1/0 noise and ranks at the TOP of every dimension.
    On legnini23's 88-gene panel the unmasked |G| rule selected four genes with zero counts
    (TBR1, NKX2.1, TREM2, FOXG1) and six detected in under 1% of cells; their z-scores are
    ~0 everywhere, so the score had no spatial structure to measure. Mask before ranking."""
    X = np.asarray(X.todense()) if hasattr(X, "todense") else np.asarray(X)
    return (X > 0).mean(0) >= min_frac


def profile_decay_stats(prof, local_reach=None, sem_factor=2.0):
    """How fast each gene's distance profile changes, from `interscale.tl.profile_by_distance`.

    Operates on the OUTSIDE of the anchor only (``center >= 0``), because inside the anchor
    core is a different regime: there the cells are the ones that defined the anchor.

    Per gene, the profile is rescaled from its value in the bin nearest the border (0) to its
    value in the furthest bin (1), and

        d_half            distance at which that rescaled profile first crosses 0.5, by linear
                          interpolation between bin centres. SMALL = the gene has done most of
                          its changing close to the anchor, i.e. it varies rapidly in space.
        monotonic         False when the rescaled profile overshoots [0,1] -- it wanders rather
                          than decays, and its d_half is arbitrary. FILTER ON THIS.
        d_max             furthest bin centre, i.e. how much distance this profile had to work
                          with. REPORT IT: an anchor that is small or central leaves a shorter
                          axis, so a short d_half can be geometry rather than biology.
                          ``d_half_frac = d_half / d_max`` is the geometry-free version.
        frac_beyond_reach fraction of the total change that happens beyond ``local_reach`` --
                          past where any cell's neighbourhood can carry information.

    Both are left as NaN when the total change is smaller than ``sem_factor`` times the pooled
    SEM. They are ratios of two differences, so a gene that barely moves otherwise gets an
    arbitrary value that reads as a confident long-range result.
    """
    out = []
    for gene, g in prof.groupby("gene", sort=False):
        g = g[g["center"] >= 0].sort_values("center")
        if len(g) < 3:
            out.append({"gene": gene, "d_half": np.nan, "d_max": np.nan,
                        "frac_beyond_reach": np.nan, "total_change": np.nan,
                        "flat": True, "monotonic": False})
            continue
        d = g["center"].to_numpy(float)
        v = g["mean"].to_numpy(float)
        total = v[-1] - v[0]
        pooled_sem = float(np.sqrt(np.nanmean(g["sem"].to_numpy(float) ** 2)))
        flat = abs(total) < sem_factor * pooled_sem
        if flat or total == 0:
            out.append({"gene": gene, "d_half": np.nan, "d_max": float(d[-1]),
                        "frac_beyond_reach": np.nan, "total_change": total,
                        "flat": True, "monotonic": False})
            continue

        p = (v - v[0]) / total            # 0 at the border, 1 at the far end
        # A profile that overshoots this band is not decaying, it is wandering: it goes past its
        # own endpoint and comes back. d_half is a crossing of 0.5 either way, so it still
        # returns a number -- an arbitrary one. Flag it and filter on it; on legnini23 this is
        # 30-42% of profiles, and keeping them pulled the local/global medians together.
        monotonic = bool(p.max() <= 1.15 and p.min() >= -0.15)
        d_half = np.nan
        for i in range(1, len(p)):
            if (p[i - 1] - 0.5) * (p[i] - 0.5) <= 0 and p[i] != p[i - 1]:
                t = (0.5 - p[i - 1]) / (p[i] - p[i - 1])
                d_half = float(d[i - 1] + t * (d[i] - d[i - 1]))
                break

        frac = np.nan
        if local_reach is not None:
            beyond = d >= local_reach
            if beyond.sum() >= 2:
                frac = float((v[-1] - v[beyond][0]) / total)
        out.append({"gene": gene, "d_half": d_half, "d_max": float(d[-1]),
                    "frac_beyond_reach": frac, "total_change": total,
                    "flat": False, "monotonic": monotonic})
    return pd.DataFrame(out)


def swap_control(Xz, coords, genes_idx_local, genes_idx_global, ks=KS_DEFAULT):
    """Equal-weight aggregate scores built from each scale's SELECTED gene set.
    If the Moran's I AUC follows the GENE SET (local genes -> low AUC, global
    genes -> high AUC) regardless of the label, the spatial scale is a property
    of the gene programs themselves — which is the claim you are defending.
    Equal weights (not loadings) isolate the gene SELECTION from the loading
    weighting. genes_idx_* = 1-D array of the union of top-N gene indices for
    that scale. Returns the AUC of each scale's gene-set score."""
    def auc_of(idx):
        s = Xz[:, np.unique(idx)].mean(1)
        return auc_local_index(multiscale_moran(coords, s, ks), ks)["auc"]
    return {"local_geneset_auc": auc_of(genes_idx_local),
            "global_geneset_auc": auc_of(genes_idx_global)}


# ----------------------------------------------------------------------------- #
# 5. Ligand-receptor enrichment (post-hoc 'communication' evidence)
# ----------------------------------------------------------------------------- #
def lr_enrichment(gene_set, lr_genes, background_genes):
    """Hypergeometric enrichment of a gene set for ligand/receptor genes.

    gene_set        : iterable of gene names (one dimension's top-N)
    lr_genes        : set of LR genes (e.g. union of LIANA / Omnipath L and R)
    background_genes: the panel (all genes in the model)
    Returns dict with overlap, expected, fold, p-value (one-sided, enrichment).
    """
    from scipy.stats import hypergeom
    bg = set(background_genes)
    gs = set(gene_set) & bg
    lr = set(lr_genes) & bg
    M, n_lr, N = len(bg), len(lr), len(gs)
    k = len(gs & lr)
    expected = N * n_lr / M if M else np.nan
    p = hypergeom.sf(k - 1, M, n_lr, N) if N and n_lr else np.nan
    return {"overlap": k, "n_set": N, "n_lr": n_lr, "expected": expected,
            "fold": (k / expected) if expected else np.nan, "pval": p}


# ----------------------------------------------------------------------------- #
# 6. Driver — wire it to an AnnData
# ----------------------------------------------------------------------------- #
def run_from_adata(adata, *, G_local, G_global, dims_local, dims_global,
                   expr_layer=None, embed_local_key="X_interscale_local",
                   embed_global_key="X_interscale_global",
                   spatial_key="spatial", top_n=10, ks=KS_DEFAULT,
                   n_control_draws=50, seed=0,
                   rank_by="abs_loading", rank_local=None, rank_global=None,
                   gene_mask=None, control_n_genes=None):
    """End-to-end on one AnnData (one slide, or concatenated with a batch key).

    adata           : AnnData, cells x genes, log-normalized in .X or .layers[expr_layer]
    G_local/G_global: standardized-loading matrices (n_genes x n_dims_scale),
                      rows aligned to adata.var_names   # >>> ADAPT ordering
    dims_local/global: list/array of informative dimension indices per scale
    rank_by         : how topN(e) is chosen.
                      "abs_loading"   — largest |G_fe|, the method sheet's rule. Correct when
                                        sd(X_f) is comparable across genes.
                      "loading_x_sd"  — largest |G_fe * sd(X_f)| = |W_fe * sd(H_e)|, the gene's
                                        absolute swing per SD of the dimension. This is what
                                        `interscale.evaluation.get_genes_dim` ranks by, and it
                                        is the rule to use on a targeted panel, where |G_fe|
                                        is dominated by its 1/sd(X_f) factor and selects the
                                        barely-detected genes in EVERY dimension.
                      Weights stay the signed standardized loadings either way.
    rank_local/rank_global : explicit ranking matrices, same layout as G, overriding rank_by.
                      Pass these when scoring slide by slide: rank_by derives sd(X_f) from the
                      AnnData it is handed, so each slide would otherwise select a slightly
                      different gene set and the "program" would not be one fixed set.
    gene_mask       : boolean over genes restricting what may be selected AND what the random
                      control may draw; see `detection_mask`.
    control_n_genes : size of each random draw in the null. Default is the local union size,
                      which matches the AGGREGATE score. Pass `top_n` to match a single
                      DIMENSION's gene set, which is the right null when the per-dimension
                      scores are what you are reading.

    Writes into adata:
        obsm[f"commscore_{scale}"]            (cells x n_dims) the per-dimension scores s_ie
        obs[f"commscore_{scale}_dim{e}"]      one column per informative dimension
        obs[f"commscore_{scale}_{l2,signed}"] the collapsed aggregates
        uns[f"commscore_{scale}_dims"]        the dimension indices, in obsm column order
    Returns a results dict.
    """
    # --- expression (dense, per-gene z-scored) ---
    X = adata.layers[expr_layer] if expr_layer else adata.X
    X = np.asarray(X.todense()) if hasattr(X, "todense") else np.asarray(X)
    Xz = zscore_expression(X)
    coords = np.asarray(adata.obsm[spatial_key])
    H_local = np.asarray(adata.obsm[embed_local_key])
    H_global = np.asarray(adata.obsm[embed_global_key])

    if rank_by not in ("abs_loading", "loading_x_sd"):
        raise ValueError('rank_by must be "abs_loading" or "loading_x_sd"')
    sd_X = X.std(0)

    out = {"ks": list(ks), "top_n": top_n, "rank_by": rank_by}
    tidy_rows = []
    genes_idx_by_scale = {}
    for scale, G, dims, H, rank_given in [
        ("local", G_local, list(dims_local), H_local, rank_local),
        ("global", G_global, list(dims_global), H_global, rank_global),
    ]:
        if rank_given is not None:
            rank = np.asarray(rank_given)
        else:
            rank = None if rank_by == "abs_loading" else G * sd_X[:, None]
        S_dims, used = score_dimensions(Xz, G, dims, top_n, rank=rank, gene_mask=gene_mask)
        S_dims, flips = fix_orientation(S_dims, H[:, dims])
        # per-dimension scores ARE the product: one column per informative dimension, each built
        # only from that dimension's own top-N genes. They are written out before anything
        # collapses them, because a dimension is the unit a gene program is read off -- the
        # aggregates below mix programs with different spatial scales into one number.
        adata.obsm[f"commscore_{scale}"] = S_dims
        adata.uns[f"commscore_{scale}_dims"] = [int(e) for e in dims]
        for j, e in enumerate(dims):
            adata.obs[f"commscore_{scale}_dim{int(e)}"] = S_dims[:, j]
            I = multiscale_moran(coords, S_dims[:, j], ks)
            m = auc_local_index(I, ks)
            tidy_rows.append({"scale": scale, "dim": int(e), **{f"I_k{ks[t]}": I[t] for t in range(len(ks))}, **m})
        # aggregates (both flavours), kept for the gene-set-level controls only
        for agg in ("l2", "signed"):
            S = aggregate(S_dims, agg)
            adata.obs[f"commscore_{scale}_{agg}"] = S
            I = multiscale_moran(coords, S, ks)
            out[f"{scale}_{agg}"] = {"I": I.tolist(), **auc_local_index(I, ks)}
        out[f"{scale}_dims_used"] = [int(e) for e in dims]
        out[f"{scale}_orientation_flips"] = flips.tolist()
        out[f"{scale}_genes"] = {int(e): adata.var_names[used[e]].tolist() for e in dims}
        genes_idx_by_scale[scale] = np.unique(np.concatenate([used[e] for e in dims])) \
            if dims else np.array([], dtype=int)

    # --- control: null band from random expression-matched gene sets ---
    # n_genes is the ACTUAL size of the local union set, not top_n * n_dims: dimensions share
    # genes, so the product overstates it (20 vs 8 on legnini23) and the null would average
    # more genes than the real score does, which on its own raises its Moran's I.
    ctrl_curves, ctrl_auc = random_geneset_control(
        Xz, coords,
        n_genes=control_n_genes or len(genes_idx_by_scale.get("local", [])) or top_n,
        X_for_mean=X, ks=ks, n_draws=n_control_draws, rng=seed, gene_mask=gene_mask)
    out["control_n_genes"] = int(control_n_genes or len(genes_idx_by_scale.get("local", [])) or top_n)
    out["control_I_band"] = np.percentile(ctrl_curves, [2.5, 50, 97.5], axis=0).tolist()
    out["control_auc"] = {"mean": float(ctrl_auc.mean()), "p95": float(np.percentile(ctrl_auc, 95))}

    # --- control: local<->global gene-set swap ---
    if len(genes_idx_by_scale.get("local", [])) and len(genes_idx_by_scale.get("global", [])):
        out["swap_control"] = swap_control(
            Xz, coords, genes_idx_by_scale["local"], genes_idx_by_scale["global"], ks=ks)

    out["per_dim_table"] = pd.DataFrame(tidy_rows)
    return out


if __name__ == "__main__":
    print(__doc__)
