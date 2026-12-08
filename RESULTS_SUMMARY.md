# XGBoost vs linear: headline results

All numbers are validation results on March to June 2021 (4 monthly folds, 86 trading days). July has not been touched.
R² is measured against the persistence baseline `log(rv_H)`. `ridge_pool` is Ridge on Lasso-selected features in the pooled set-up. `avg` is 0.5 × XGBoost + 0.5 × `ridge_pool`.
Intervals are 95% day-level intervals: fixed-b Diebold-Mariano for R² and QLIKE, and a 5-day moving-block bootstrap for average precision.
Holm p-values correct within each horizon over 8 tests (4 set-ups × 2 comparisons).

**PROVISIONAL.** Results 1 to 4 and 7 use `ridge_pool` refit with her code. In 47 of 48 fold scores the refit matches her published R² to within 1e-4, and the 48th is off by 0.001. They will be rerun on her per-row predictions when they arrive. Full details are in `XGB_SECTION.md`.

| # | Result | Estimate (95% CI) | p |
|----|----|----|----|
| 1 | `avg` − `ridge_pool`, pooled, R², H = 5 / 15 / 30 (PROVISIONAL) | +0.007 (+0.005 to +0.008) / +0.008 (+0.003 to +0.014) / +0.013 (+0.004 to +0.020) | Holm < 0.001 / 0.032 / 0.064 |
| 2 | XGBoost − `ridge_pool`, pooled, R², H = 15 (PROVISIONAL) | −0.008 (−0.025 to +0.007) | Holm 0.57 |
| 3 | XGBoost − `ridge_pool`, normalized (pooled+id+norm), R², H = 15 (PROVISIONAL) | +0.011 (+0.006 to +0.015) | Holm 0.001 |
| 4 | XGBoost − `ridge_pool`, per_asset, R², H = 15 (PROVISIONAL) | −0.043 (−0.055 to −0.030) | Holm < 0.001 |
| 5 | Top-decile average precision, XGBoost − `ridge_pool`, pooled, H = 15 | +0.018 (+0.006 to +0.025) | 0.001 |
| 6 | R² lost when the price block is removed and XGBoost retrained, pooled, H = 15 | −0.006 (−0.017 to +0.004); Ridge loses 0.022 | Holm 1.00 |
| 7 | Gain from giving Ridge XGBoost's top 20 SHAP interactions, normalized, H = 15 (PROVISIONAL) | +0.001 (0.000 to +0.003), 12% of the gap | 0.045 |

**What each result means.**

1. An equal-weight average of XGBoost and Ridge beats Ridge at every horizon, with every interval above zero, so the two models make partly different errors that cancel when combined.
2. Pooled XGBoost and pooled Ridge are statistically tied on R² at H = 15, and no pooled XGBoost vs Ridge difference in squared error survives the Holm correction at any horizon (on QLIKE, XGBoost is better at H = 5, Holm p = 0.027).
3. After each asset's features are standardized, XGBoost beats Ridge, which fits the SHAP finding that the trees keep much more of the standardized price information (42% of attribution against 19%).
4. XGBoost trained on one asset at a time is clearly worse than Ridge, because a single asset has too little data to grow and stop trees reliably.
5. XGBoost ranks the most volatile intervals better than Ridge, and its average precision gain is significant at all three horizons (it is +0.021 and +0.017 at H = 5 and H = 30).
6. No single feature block is essential to XGBoost, because the trees rebuild lost information from correlated features in other blocks, while Ridge depends much more on the price block.
7. Twenty product terms close only a small part of XGBoost's lead, so its advantage comes from many small interactions and nonlinear thresholds, not from a few pairs that a linear model could copy.

**Bottom line.** On R², XGBoost alone matches Ridge rather than beating it, but the two combined have the highest R² of any model in every pooled and normalized set-up (only the gain over Ridge has been tested). XGBoost's clear wins are in ranking extreme volatility and in the normalized set-up.
