# XGBoost vs linear: headline results

All numbers are validation results on March to June 2021 (4 monthly folds, 86 trading days). July has not been touched.
R² is measured against the persistence baseline `log(rv_H)`. `ridge_pool` is Ridge on Lasso-selected features in the pooled set-up. `avg` is 0.5 × XGBoost + 0.5 × `ridge_pool`.
`ridge_pool` predictions are her own (`model_linear/val_predictions_linear.parquet`), scored on exactly the same rows as XGBoost.
Intervals are 95% day-level intervals: fixed-b Diebold-Mariano for R² and QLIKE, and a 5-day moving-block bootstrap for average precision.
Holm p-values correct within each horizon over 10 tests (5 set-ups × 2 comparisons).
Two normalized set-ups appear: pooled+id+rollz (rolling 20-day z-scores) and pooled+id+norm (her new static per-asset standardization).
Full details are in `XGB_SECTION.md`.

| # | Result | Estimate (95% CI) | p |
|----|----|----|----|
| 1 | `avg` − `ridge_pool`, R², pooled, H = 5 / 15 / 30 (same pattern in pooled+id and rollz) | +0.007 (+0.005 to +0.008) / +0.008 (+0.003 to +0.014) / +0.013 (+0.004 to +0.020) | Holm < 0.001 / 0.040 / 0.085 |
| 2 | XGBoost − `ridge_pool`, R², pooled, H = 15 | −0.008 (−0.025 to +0.007) | Holm 0.75 |
| 3 | XGBoost − `ridge_pool`, R², pooled+id+rollz, H = 15 | +0.011 (+0.006 to +0.015) | Holm 0.002 |
| 4 | XGBoost − `ridge_pool`, R², pooled+id+norm (static), H = 30 | −0.029 (−0.054 to −0.002) | 0.040, Holm 0.16 |
| 5 | XGBoost − `ridge_pool`, R², per_asset, H = 15 | −0.043 (−0.055 to −0.030) | Holm < 0.001 |
| 6 | Top-decile average precision, XGBoost − `ridge_pool`, pooled, H = 15 | +0.018 (+0.006 to +0.025) | 0.001 |
| 7 | R² lost when the price block is removed and XGBoost retrained, pooled, H = 15 | −0.006 (−0.017 to +0.004); Ridge loses 0.022 | Holm 1.00 |
| 8 | Gain from giving Ridge XGBoost's top 20 SHAP interactions, pooled+id+rollz, H = 15 | +0.001 (0.000 to +0.003), 12% of the gap | 0.045 |

**What each result means.**

1. **Headline.** The linear + XGBoost average has a higher R² than `ridge_pool` in all 9 pooled, pooled+id and pooled+id+rollz cells; unadjusted 95% CIs exclude zero in all 9; significant after Holm in 7 of 9 (squared error; not pooled or pooled+id at H = 30). The two models make partly different errors that cancel when combined. In the 3 static pooled+id+norm cells it is higher in all 3, with CIs excluding zero and Holm significance in 2.
2. Pooled XGBoost and pooled Ridge are statistically tied on R², and no pooled XGBoost vs Ridge difference in squared error survives the Holm correction at any horizon (on QLIKE, XGBoost is better at H = 5, Holm p = 0.040).
3. With rolling normalization XGBoost beats Ridge, which fits the SHAP finding that the trees keep much more of the standardized price information (42% of attribution against 19%).
4. With her static normalization, which costs Ridge little, XGBoost has no advantage and falls behind at H = 30, though not significantly after correction; retuning depth and child weight on the static features left the settings unchanged.
5. XGBoost trained on one asset at a time is clearly worse than Ridge, because a single asset has too little data to grow and stop trees reliably.
6. XGBoost ranks the most volatile intervals better than Ridge, and its average precision gain is significant at all three horizons (+0.021 at H = 5 and +0.017 at H = 30).
7. No single feature block is essential to XGBoost, because the trees rebuild lost information from correlated features in other blocks, while Ridge depends much more on the price block.
8. Twenty product terms close only a small part of XGBoost's rollz lead, so its advantage comes from many small interactions and nonlinear thresholds, not from a few pairs that a linear model could copy.

**On her significance tests.** Her tests also work at the day level, but they use plain Newey-West p-values and an independent-days bootstrap. On her 21 pipeline comparisons our point estimates match hers exactly, our intervals are about twice as wide, and 13 of her 17 significant results survive. The four that do not include static pooled+id+norm vs pooled at every horizon.

**Bottom line.** On R², XGBoost alone matches Ridge rather than beating it, but the two combined have the highest R² of any model in every set-up except per_asset (only the gain over `ridge_pool` has been tested: significant after Holm in 7 of the 9 pooled, pooled+id and rollz cells). XGBoost's clear wins are in ranking extreme volatility and in the rolling-normalized set-up.

Results 6 to 8 use a refit of `ridge_pool` with her code, which matches her pooled predictions to within 1e-6 per row and her rollz fold R² to within 2e-4.
