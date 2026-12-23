# InterScale communication score + Moran's I linkage

Method sheet for `src/interscale_communication_score.py`. The module is the reference
implementation; call it rather than re-deriving. Worked example for this repo:
`notebooks/legnini_23/4_d_communication_score.ipynb`.

**How this repo fills the inputs** (the `# >>> ADAPT` hooks in the module):

| module argument | this repo |
|---|---|
| `expr_layer` | `cfg.dataset.layer_key` (`log1p_norm` on legnini23) |
| `embed_local_key` / `embed_global_key` | `f"{seed}_local_emb"` / `f"{seed}_global_emb"`, written by `src.decoder_stability.run_seed_inference` |
| `G_local` / `G_global` | `adata.varm[f"{seed}_{which}_std_gene_loadings"]`, written by `interscale.evaluation.gene_loadings` |
| `dims_local` / `dims_global` | `calculate_dim_importance(..., cumulative_cutoff=...)["dims_left"]` |

## What this produces

1. A **per-cell score** `s_ie` for each informative embedding dimension `e` — a
   gene-grounded, signed quantity you can plot on the tissue.
2. Two **per-cell aggregates per scale** — `S_local` and `S_global` — each in two
   flavours: an **L2 magnitude** (for the Moran's I curves) and a **signed sum**
   (for the spatial maps).
3. **Multi-scale Moran's I** of those scores (k = 4, 8, 16, 32, 64, 128), with
   AUC and the local/global decay decomposition at `k_split = 16`.
4. Two **controls** (random expression-matched gene sets; local↔global gene-set
   swap) and an optional **ligand–receptor enrichment** per dimension.

The headline figure: global-program scores retain autocorrelation at larger
neighbourhoods (high AUC, slow decay); local-program scores decay fast — stated
at the level of a measured, named gene program rather than the embedding.

## The score (exact definition)

For an informative dimension `e` at scale `s ∈ {local, global}`:

```
s_ie = Σ_{f ∈ topN(e)}  Ĝ_fe · x̃_if
```

- `topN(e)`  : the N genes with the largest |G_fe| for dimension `e`.
- `Ĝ_fe`     : the **signed** standardized loading `G_fe`, L1-normalized over the
  top-N set so `Σ_f |Ĝ_fe| = 1`. Signs are kept, so negatively-loaded genes enter
  as a contrast.
- `x̃_if`     : **per-cell z-scored** log-normalized expression,
  `(x_if − mean_f) / sd_f`. This is a DIFFERENT standardization from the one
  already in `G_fe` (which standardizes the loading). Both are required.
- `G_fe = W_fe · sd(H_e) / sd(X_f)` — the standardized loading.

**Critical — use measured expression, not the reconstruction.** The decoders are
linear, so the reconstructed contribution of a single dimension is `W_fe·H_ie`,
and its gene-sum is `H_ie·const` — exactly collinear with the embedding. Building
the score from measured `x̃_if` is what makes it independent of `H_ie`.

## Choosing N

The method sheet's default is N = 10, assuming a transcriptome-scale panel. On a
**targeted panel** N must come down: legnini23 has 88 genes, so N = 10 over ~5
informative dimensions makes a scale's gene set half the panel — and the
expression-matched null draws the same number of genes, so the "random" control
would be almost the panel itself. Report the union size as a fraction of the
panel, and sweep N.

## Choosing *which* genes — `rank_by` (read this before trusting a null result)

`topN(e)` is defined above as the largest `|G_fe|`. That is only right when
`sd(X_f)` is comparable across genes. `G_fe = W_fe · sd(H_e) / sd(X_f)`, so on a
targeted panel the `1/sd(X_f)` factor dominates the ranking and the **least
detected** genes come top in *every* dimension.

Measured on legnini23 (88 genes, cell-masking seed 40): the `|G|` rule selected
`TBR1, NKX2.1, TREM2, FOXG1` — **zero counts in the whole slide**, so their
z-score is 0 in every cell — plus six genes detected in 0.2–0.9% of cells. Every
dimension returned nearly the same set. The resulting scores had Moran's I ≈ 0 at
all k, while the random-gene-set null sat at AUC ≈ 0.20 — i.e. the "null" beat
the signal, which is the signature of this artefact and not a real negative.

Use `rank_by="loading_x_sd"` (rank by `|G_fe · sd(X_f)| = |W_fe · sd(H_e)|`, the
gene's absolute swing per SD of the dimension) together with
`gene_mask=detection_mask(X, 0.01)`. That is also what
`interscale.evaluation.get_genes_dim` ranks by, so the gene sets match the
published gene-loadings figures. **Weights stay the signed standardized
loadings** either way — only selection changes.

Pass `rank_local` / `rank_global` computed on the whole dataset when scoring
slide by slide, or each slide's own `sd(X_f)` picks a slightly different set and
the "program" is not one fixed gene set.

## Multiple slides

Run per slide and build the kNN graph **within** slide, never across slides, then
average the Moran's I curves across slides and show the spread. Scoring per slide
also z-scores expression within slide, which removes slide-level offsets.

**To stay identical to the paper**, replace the self-contained `morans_I` with
your Methods function (same k grid, same graph construction) — the module's
Moran's I is row-standardized kNN and will track it closely but is not guaranteed
bit-identical.

## Expected result and the two controls

- **Expected:** `res["global_l2"]["auc"]` ≫ `res["local_l2"]["auc"]`;
  `slope_local` (below k_split) is steeply negative for local scores, near-flat
  for global scores.
- **Control 1 — random gene sets** (`control_I_band`): both real curves must sit
  **above** this null band. This shows the autocorrelation is not a generic
  property of any expression-matched gene set.
- **Control 2 — gene-set swap** (`swap_control`): the local vs global AUC gap
  must **follow the gene set**, not the label — `local_geneset_auc` low,
  `global_geneset_auc` high. This shows the spatial scale is a property of the
  programs, defusing the worry that local genes were selected *because* the
  GCN-smoothed embedding reconstructs them.

## Reading a dimension: combination and sign, not gene membership

A dimension is a weighted combination with signs. Two dimensions sharing genes are **not**
redundant — on legnini23 `IRX3`, `MAP2` and `NKX6.1` each enter different dimensions with
*opposite* signs, and `local 13` (NKX6.1/NKX6.2 up, IRX3/GLI2 down) and `global 9`
(IRX3/PAX6/DBX2 up) are near mirror images of the same dorsoventral axis. Report the
high-score-minus-low-score contrast per dimension over the union gene set, with the selected
genes marked, rather than gene lists per scale.

## Distance decay — `profile_decay_stats`

Anchor on the per-dimension **score** (`find_anchor_cells` on `obsm["commscore_{scale}"]`,
`sign="+"` since the scores are orientation-fixed), take `anchor_signed_distance`, profile the
dimension's own top-N genes with `profile_by_distance`, then `profile_decay_stats` gives per
gene:

- `d_half` — distance at which the gene has completed half its change away from the anchor
  border. Small = varies rapidly in space.
- `d_half_frac = d_half / d_max` — the geometry control. A small or central anchor leaves a
  shorter distance axis, so always check this before reading `d_half` as biology.
- `frac_beyond_reach` — fraction of the change happening past `local_reach_um(cfg)`.

Profiles whose total change is within `sem_factor` × pooled SEM return NaN rather than an
arbitrary ratio. Note `d_half` and the Moran's I AUC measure different things and rank
dimensions differently: AUC is *how much* spatial structure a score carries, `d_half` is *over
what distance* its genes turn over.

Caveat to state: the anchor comes from the same score whose genes are then profiled, so this
describes how a program varies in space; it is not independent evidence that it exists.

## Circularity guard — do not violate

Build `s_ie` from **cell-intrinsic** (un-aggregated) expression. Do NOT feed
neighbourhood-averaged expression into the score if you then run Moran's I on it
— that reintroduces the exact spatial smoothing Moran's I measures and makes the
result circular. Any neighbour-smoothed variant is for **visualization only**.

## Orientation

Autoencoder dimensions have arbitrary sign. The module flips each dimension so
`corr(s_ie, H_ie) > 0` (`fix_orientation`); the flips are reported in
`res["{scale}_orientation_flips"]`. Keep this fixed before the signed aggregate
or the spatial maps, or the "positive communication" direction is random per
dimension.

## "Communication" is evidence, not a label

The score is per-cell **program activity**, not a directional sender/receiver LR
score. To call a dimension a *communication* program, run `M.lr_enrichment()` on
its top-N genes against a ligand–receptor resource (LIANA consensus / Omnipath),
with the full panel as background:

```python
lr = M.lr_enrichment(res["local_genes"][e], lr_gene_set, adata.var_names.tolist())
# -> {"overlap","expected","fold","pval"}
```

Report LR-enriched dimensions as the communication programs. State the honest
limit: any LIANA/CellPhoneDB cross-check compares spatial patterns, not identical
quantities. On a targeted panel both the gene set and the background are small,
so read the fold change and treat the p-value as weak evidence.

## Reviewer framing

This is the interpretable, per-cell complement to the embedding-dimension
Moran's I (Fig. 4I / Suppl. Fig. 6E). Use identical local/global length-scale
language across the gene-loadings result, this score, and the R1-major-4 /
R3-major-4 responses. Lead the communication claim with the LR-enrichment
evidence, not the word "communication".
