# Sidenotes to RESULTS_R1.5_R2.4.md

Details that may matter if a reviewer asks, but that the main text does not need.

## Model and run details

- One Legnini model reconstructs poorly: E=128, seed 43, val_masked_r2 = −0.18. The other four
  E=128 seeds have 0.08–0.17. It is kept in all results. That is why Legnini val_masked_r2 at
  E=128 is 0.07 ± 0.14.
- Validation metrics are those wandb logged for the best checkpoint (monitor:
  val_pearson_corr).
- The Melton E=16 sweep is rn46znyl. The first attempt, yhjsmamd, died on a node with a full
  /tmp and was replaced. Sweep ids: Legnini E=32 wztx1br9, E=64 9ksf2f51, E=128 fbffh0xz;
  Melton E=32 a4jvqr3c, E=128 qu7rs8sp.
- E* models were not retrained. Their five seeds are the manuscript sweeps.
- The Legnini E=64 models are new runs with the E*=16 configuration. They are not the earlier
  E=64 seed sweep, which used a different configuration (MSE loss, other layers).

## Methods details

- **r(H_local, H_global).** Mean |Pearson r| over all pairs of a local and a global dimension,
  on validation cells. It falls with E:
  - Legnini: 0.34 (E=16) → 0.25 (E=128).
  - Melton: 0.22 → 0.15.
- **Number of selected dimensions.** It grows with E, for example Legnini local 4.8 at E=16 and
  21 at E=128. The number of selected genes stays at about 8–16 per component. The cumulative
  cutoff is fixed, so wider models spread importance over more dimensions.
- **Selection rule (c), step by step.**
  1. Keep the selected dimensions of the model.
  2. Run a permutation test per (gene, dimension), with the marginal statistic and the cell
     order of the dimension permuted.
  3. Keep the genes significant at FDR < 0.05 within the min_frac pool.
  4. Raise the per-dimension cut by |loading| until the union over dimensions reaches the
     top-K rule's set size for that model.

  The sets are therefore about the same size as the manuscript rule's.
- **Top-K rule (manuscript) across seeds.** Earlier analysis on older models found that this
  rule selects no gene in all 5 seeds, at or below chance. That analysis is in
  `stability_outputs/`, not in this notebook. Under this notebook's settings, Table A4 gives
  the top-K status of the named genes.
- **Signs of loadings.** The sign of a latent dimension is arbitrary and differs between seeds,
  so the signed mean loading of a consensus gene is close to 0 (column `mean_std_loading`).
  Report `mean_abs_std_loading`.
- **Moran local index.** It is slope_local − slope_global of Moran's I against log2 k. All
  medians are negative, so "higher" means less negative.
- **Cross-scale agreement in A2.** Of the genes a component selects at E*, the fraction that
  the other component selects at E is 0.50–0.86. This is the same multi-scale behaviour as B3.

## What was not done

- No gene-masking models were analysed. The manuscript uses cell masking only.
- No HVG-restricted variant of null B. The variance-weighted draw was used instead, because
  the panels are small (88 and 678 genes).
- Pathway enrichment of the consensus genes was not run.
- The banners in the interscale sweep yaml and in RECORD.md that call the Melton cell arm a
  "negative control" were not changed. The user confirmed that the banner is wrong.
