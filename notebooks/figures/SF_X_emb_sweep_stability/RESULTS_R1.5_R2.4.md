# Results for reviewer points R1.5 and R2.4

Embedding-dimension sweep (R1.5) and gene-loading stability across seeds (R2.4), InterScale,
cell-masking models. Prepared 2026-11-25 for integration into the response to reviewers.

## Status and task

Both analyses are complete for all 40 models: 2 datasets × E ∈ {16, 32, 64, 128} × seeds 40–44.
All tables, plots and settings are written. Nothing in the manuscript or the response has been
changed yet.

The task is to integrate these results into:

- R1.5, paragraph 203: replace option A ("not evaluated") with option B, reporting the sweep.
- R2.4, paragraph 464: fill the [GAP] with the stability numbers, the settings and both nulls.
- The Figure EV1/EV2 legends: the gene-loading panels, with n, the nulls and the test.
- The Discussion: rephrase "hyperparameter-independent" (see "Framing").
- Optional: an Appendix or response-only figure for the E sweep. R1.5 asks only for a summary.

Some secondary details are in `RESULTS_R1.5_R2.4_sidenotes.md`, in the same folder. The full
computation, with a "Values for the text" section, is `emb_sweep_stability.html`.

## Settings (state these in the text)

**Settings sentence.** "We retrained the manuscript models with embedding dimension E ∈ {16, 32,
64, 128}, keeping all other hyperparameters fixed, with five seeds (40–44) per width (Legnini
E* = 16, Melton E* = 64; cell masking). Gene programs were derived with the manuscript pipeline
(standardized decoder loadings, local loadings scaled by the local embedding; dimensions
selected by cumulative importance; ranking by |loading| × expression SD), and a gene was kept
for a dimension only if its association passed a cell-permutation test (1,000 permutations,
Benjamini–Hochberg FDR < 0.05 per dimension)."

| Setting | Legnini et al., 2023 | Melton et al., 2025 |
|---|---|---|
| E* (manuscript model) | 16 (sweep txiad640) | 64 (sweep p5q4yr1n) |
| E tested | 16, 32, 64, 128 | 16, 32, 64, 128 |
| Seeds per E | 5 (40–44) | 5 (40–44) |
| Fixed | all hyperparameters except E: radius, layers, heads, loss, learning rate, schedule, masking | same |
| Cumulative importance cutoff | 0.4 | 0.2 |
| Genes per dimension | 5 | 5 |
| Expression filter (min fraction of cells expressing) | 0.2, leaving a pool of 51 of 88 genes | 0.2, leaving a pool of 78 of 678 genes |
| Specificity (best/second-best dimension) | ≥ 1.5 | ≥ 1.5 |
| Moran's I | k = 4–128, k_split = 16, per library, SHH cells | same, T1D cells |

**Gene selection differs from the manuscript figures, and the text must say so.** The
manuscript ranks genes by |loading| × SD without a significance test. Here a gene is kept only
if it is significant in the permutation test. The set is then cut by |loading| to the size the
manuscript rule gives. This rule is used for every result below. The user decided this and
will state it in the ablation results.

**Nulls.**
- Null A: size-matched gene sets drawn uniformly from the pool.
- Null B: size-matched gene sets drawn with probability proportional to expression variance.
  Null B controls for the review's finding D-005, that stability was driven by expression
  variance.
- Both nulls use 1,000 draws, with P = (#null ≥ observed + 1)/1,001. The smallest attainable
  P is therefore 0.001.

## A. Embedding-dimension sweep (R1.5)

**A1. Reconstruction barely depends on E.** Validation loss, mean ± SD over 5 seeds:

| E | Legnini | Melton |
|---|---|---|
| 16 | **0.1169 ± 0.0020** (E*) | 0.0134 |
| 32 | 0.1182 ± 0.0013 | 0.0133 |
| 64 | 0.1145 ± 0.0037 | **0.0133** (E*) |
| 128 | 0.1123 ± 0.0022 | 0.0133 |

For Melton, the SD is below 0.0001 at every E. The validation loss is a Smooth-L1 loss for
both datasets.

**A2. Gene sets overlap with E* far above chance, but are not identical.** Jaccard index with
the E* set of the same seed, mean over seeds, against a size-matched null:

| E | Legnini local | Legnini global | Melton local | Melton global |
|---|---|---|---|---|
| 16 | E* | E* | 0.41 (null 0.09) | 0.47 (null 0.07) |
| 32 | 0.46 (null 0.13) | 0.33 (null 0.11) | 0.58 (null 0.11) | 0.44 (null 0.07) |
| 64 | 0.47 (null 0.12) | 0.43 (null 0.16) | E* | E* |
| 128 | 0.44 (null 0.13) | 0.42 (null 0.15) | 0.47 (null 0.10) | 0.54 (null 0.09) |

**A3. Local dimensions are more local than global dimensions at every E.** This is the main
R1.5 result. The table gives the median Moran's I local index of the selected dimensions, local
vs global, with a two-sided Mann–Whitney U test. Dimensions are pooled over seeds.

| E | Legnini local / global | P | Melton local / global | P |
|---|---|---|---|---|
| 16 | −0.049 / −0.057 | 0.042 | −0.002 / −0.011 | 0.061 |
| 32 | −0.047 / −0.050 | 0.0027 | −0.007 / −0.016 | 5.6 × 10⁻⁵ |
| 64 | −0.045 / −0.047 | 0.50 | −0.009 / −0.021 | 7.3 × 10⁻⁸ |
| 128 | −0.046 / −0.052 | 4.5 × 10⁻⁵ | −0.011 / −0.027 | 2.3 × 10⁻¹² |

- The direction (local > global) is the same in all 8 cases. P < 0.05 in 6 of 8.
- The exceptions are Legnini E=64 and Melton E=16. Melton E=16 has only 12 and 11 dimensions.
- In Melton the separation grows with E.

**A4. Named genes.** Only 1 of 10 Legnini genes (NKX6-1) and 1 of 7 Melton genes (REG1A) keep
the same assignment at every E, and both are "both" (selected by the local and the global
decoder). Status at E*, most frequent over seeds:
- Legnini: NKX6-1 both, PTCH1 both, GLI2 both. DBX1, HHIP, JUNB, FOS, TUBB3, CUX2 and NEUROG2
  are not selected.
- Melton: INS both, REG1A both, TYK2 not selected at E* (selected at other E). CD74, IFNGR1,
  IL6ST and HLA-DQB1 are not selected.

## B. Gene-loading stability at E* (R2.4)

**B1. Many more genes recur across seeds than either null predicts.**

| | Genes per seed (mean ± SD) | In all 5 seeds | Null A | Null B | In ≥ 4 seeds (mean over 4-seed subsets) | Null A | Null B |
|---|---|---|---|---|---|---|---|
| Legnini local | 12.0 ± 2.9 | **6** | 0.03 | 0.20 | 6.4 | 0.14 | 0.46 |
| Legnini global | 13.8 ± 2.4 | **7** | 0.06 | 0.38 | 7.2 | 0.27 | 0.76 |
| Melton local | 15.4 ± 3.9 | **6** | 0.01 | 0.10 | 7.0 | 0.10 | 0.29 |
| Melton global | 12.0 ± 5.0 | **5** | 0.01 | 0.02 | 5.6 | 0.03 | 0.10 |

P = 0.001 against both nulls for every dataset, component and k ≥ 2. This is the smallest
attainable P. The upper 97.5% quantile of every null at k = 5 is at most 2 genes.

**B2. Consensus genes, selected in all 5 seeds.** The loading is mean |standardized loading|
± SD over seeds.

- Legnini local: GLI3 0.10 ± 0.01, NKX6.1 0.10 ± 0.01, PAX6 0.12 ± 0.02, PAX7 0.11 ± 0.03,
  PTCH1 0.11 ± 0.02, SOX2 0.11 ± 0.02.
- Legnini global: Circ.RMST 0.15 ± 0.04, GLI3 0.14 ± 0.03, IRX3 0.12 ± 0.05, NKX6.1
  0.12 ± 0.04, PAX7 0.17 ± 0.02, PTPRZ1 0.16 ± 0.04, SOX2 0.19 ± 0.04.
- Melton local: CPB1 0.11 ± 0.02, MT1X 0.19 ± 0.07, MT2A 0.18 ± 0.06, PRSS2 0.12 ± 0.04,
  REG1A 0.13 ± 0.03, SERPINA3 0.14 ± 0.04.
- Melton global: CPB1 0.11 ± 0.00, INS 0.16 ± 0.05, MT2A 0.11 ± 0.04, PRSS2 0.11 ± 0.02,
  REG1A 0.12 ± 0.02.

Genes in 4 of 5 seeds:
- Legnini: MSX2 (global); Circ.RMST, IRX3 (local).
- Melton: MT1X, SERPINA3, SOD2 (global); ANXA4, CUZD1, INS, MEG3, SPINK1 (local).

Manuscript genes among these:
- NKX6.1: local and global, 5/5.
- PTCH1: local, 5/5.
- REG1A: local and global, 5/5.
- INS: global 5/5, local 4/5.

The other named genes (Fig. 3G, H; Fig. 4H–J) are not consensus genes. The list of named genes
used here is the one in the reviewer brief; check it against the figures.

**B3. Many genes switch scale between seeds.**
- Legnini: 19 of the 29 selected genes (66%) are local in at least one seed and global in
  another.
- Melton: 18 of the 31 selected genes (58%).

Most consensus genes are in both the local and the global set: GLI3, NKX6.1, PAX7 and SOX2 in
Legnini; CPB1, MT2A, PRSS2 and REG1A in Melton.

## Framing (recommended)

The user asked for the most positive presentation that is still defensible. The CSVs will be
supplementary material, so a reviewer can check every number.

1. **Lead with A3.** The separation of spatial scales by the two decoders holds at every E.
   Reconstruction varies by less than 5% across a fourfold range of E.
2. **Present B1 against null B.** Five to seven genes per component recur in all five seeds,
   against fewer than 0.4 expected even when genes are drawn in proportion to their variance.
   This answers D-005 directly.
3. **Describe genes that are local in some seeds and global in others as "multi-scale" genes**,
   with "consistent with", not "shows". GLI3, PTCH1, NKX6.1, PAX7 and SOX2 are Shh-pathway and
   patterning genes, which plausibly act within the niche and across the tissue.
4. **Keep "hyperparameter-independent" only in a narrower form.** Suggested: "the separation
   of spatial scales is robust to the embedding dimension, and a core set of genes is recovered
   across seeds and widths." Gene sets agree substantially across E (Jaccard 0.33–0.58 against
   about 0.1 by chance). They are not independent of E.
5. **Recommend to the user:** replace single-seed gene examples in Fig. 3G/H and 4H–J with
   consensus genes, keeping NKX6.1, PTCH1, INS and REG1A. Most other named genes are not
   reproduced across seeds or E.

Do not:
- Call individual named genes stable.
- Leave out the scale-switching fraction (B3).
- Report Jaccard values without their null.
- Leave out that the selection rule differs from the manuscript figures.
- Leave out the poorly calibrated Legnini E=128 seed (see sidenotes). Report it in the legend.

Suggested sentences:
- R1.5: "The separation of spatial scales does not depend on the embedding dimension: across
  E = 16–128, local-decoder dimensions had a higher Moran's I local index than global-decoder
  dimensions in both datasets and at every width (two-sided Mann–Whitney U, P < 0.05 in 6 of 8
  comparisons), while validation loss varied by less than 5%."
- R2.4: "Six local and seven global genes (Legnini) and six local and five global genes
  (Melton) were selected in all five seeds, against fewer than 0.4 expected when size-matched
  gene sets are drawn in proportion to expression variance (P = 0.001, 1,000 draws)."

## Figures

Every panel is a PNG in
`/ictstr01/home/icb/francesca.drummer/1-Projects/A3_InterScale/InterScale_reproducibility/figures/SF_X_emb_sweep_stability/`,
one per dataset, with suffix `_legnini23` or `_melton25`. The links below are relative to this
file. Error bars and shaded bands are described per panel.

### For Figure EV1/EV2 (R2.4): replace the existing "legnini" and "melton" stability graphs

![Intersection across seeds, Legnini](../../../figures/SF_X_emb_sweep_stability/loading_stability_intersection_legnini23.png)
![Intersection across seeds, Melton](../../../figures/SF_X_emb_sweep_stability/loading_stability_intersection_melton25.png)

`loading_stability_intersection_<dataset>.png`
- Axes: x = number of seeds k; y = |intersection|, the mean over all C(5, k) seed subsets, on a
  symlog axis (linear below 1, because the nulls reach 0).
- Lines: observed (solid with dots), null A (dashed), null B (dotted); local orange, global
  teal. Shaded bands are the 95% intervals of the nulls.
- What it shows: the observed curves stay at 5–7 genes at k = 5, while both nulls fall to
  about 0.

Legend facts:
- n = 5 seeds.
- Gene pool: 51 (Legnini) and 78 (Melton) genes.
- 1,000 null draws; P = 0.001 for k ≥ 2.

![Genes per number of seeds, Legnini](../../../figures/SF_X_emb_sweep_stability/loading_stability_seed_counts_legnini23.png)
![Genes per number of seeds, Melton](../../../figures/SF_X_emb_sweep_stability/loading_stability_seed_counts_melton25.png)

`loading_stability_seed_counts_<dataset>.png`
- Bars: number of genes selected in exactly 1, 2, 3, 4 or 5 seeds, local and global.

### For R1.5 (Appendix or response-only figure)

![Moran local index vs E, Legnini](../../../figures/SF_X_emb_sweep_stability/emb_sweep_moran_legnini23.png)
![Moran local index vs E, Melton](../../../figures/SF_X_emb_sweep_stability/emb_sweep_moran_melton25.png)

`emb_sweep_moran_<dataset>.png` (the key R1.5 panel)
- Boxes: Moran's I local index of the selected dimensions per E, local vs global. Points are
  individual dimensions pooled over 5 seeds. "*" marks E*.

![Jaccard with E*, Legnini](../../../figures/SF_X_emb_sweep_stability/emb_sweep_jaccard_legnini23.png)
![Jaccard with E*, Melton](../../../figures/SF_X_emb_sweep_stability/emb_sweep_jaccard_melton25.png)

`emb_sweep_jaccard_<dataset>.png`
- Lines: Jaccard index with the E* gene set of the same seed, mean ± SD over seeds.
- Dashed lines: the size-matched random null.

![Performance vs E, Legnini](../../../figures/SF_X_emb_sweep_stability/emb_sweep_performance_legnini23.png)
![Performance vs E, Melton](../../../figures/SF_X_emb_sweep_stability/emb_sweep_performance_melton25.png)

`emb_sweep_performance_<dataset>.png`
- Points: validation loss vs E (log2 axis), mean ± SD over 5 seeds.
- Dashed vertical line: E*.

`emb_sweep_named_genes_<dataset>.png`
- Dots: status of each manuscript gene per E (local, global, both, none), the most frequent
  status over seeds. Dot size = number of seeds with that status.
- Use it only if the reviewer asks about specific genes. It shows that most named genes are
  not reproduced.

## Data files

Same folder as the figures:

| File | Contents |
|---|---|
| `emb_sweep_performance.csv` | A1, one row per dataset × E × seed |
| `emb_sweep_genes.csv` | A2, Jaccard with E*, null, n dims, n genes, cross-scale fractions |
| `emb_sweep_moran.csv`, `emb_sweep_moran_test.csv` | A3, local index per dimension; medians and Mann–Whitney U per E |
| `emb_sweep_named_genes.csv` | A4, status per gene × E, for both selection rules |
| `loading_stability_counts.csv` | B1, observed and both nulls per k, with quantiles and P |
| `loading_consensus_genes.csv` | B2, genes in ≥ 4 seeds with loadings; use `mean_abs_std_loading` |
| `loading_scale_switch.csv` | B3, counts and the list of genes that switch scale |
| `settings.json` | the full settings block |

Code: `notebooks/figures/SF_X_emb_sweep_stability/` (`emb_sweep_stability.qmd`,
`extract_emb_sweep.py`, `emb_sweep_tables.py`). Sweep ids: `config_files/sweeps.yml` →
`emb_sweep`.
