# Note on significance testing (linear and XGBoost sections)

Resolved: as of 7 Dec, Zhaojing's significance tests use this procedure (dm_pair + holm, block bootstrap for AP), and her results now match ours exactly.

For Zhaojing. This note compares the day-level tests in `XGB_SECTION.md` with those in `Analysis /significance_tests.py`. It describes both procedures and lists the comparisons where they reach different conclusions. Nothing in her files was changed.

## Our procedure

1. **Same rows.** Both forecasts are scored on the rows that both predict.
2. **Row losses.** For each row, the loss difference between the two forecasts is computed (squared error on the log target, and QLIKE).
3. **Day level.** Differences are averaged within each asset and day, then averaged across assets with equal weight. This gives one value per trading day (86 days over the four validation months).
4. **Test.** Diebold-Mariano test of a zero mean daily difference. The variance uses a Bartlett kernel with bandwidth 20% of the sample (17 lags at 86 days). Inference is fixed-b (Kiefer and Vogelsang): critical values come from 20,000 simulations at the actual sample size, not from the normal distribution. This is the small-sample correction.
5. **Confidence interval.** Mean ± fixed-b critical value × HAC standard error. Dividing by the mean daily baseline loss gives the interval in R² units.
6. **Multiple tests.** Holm step-down correction within each horizon, over all tests in the family (10 per horizon in section 10). Intervals are not adjusted.
7. **Block bootstrap.** A moving-block bootstrap over days (blocks of 5 consecutive trading days, within each month, 2,000 draws) is used for differences in average precision (top-decile classification), where no DM statistic applies. It is not used for the DM tests.

**Why fixed-b.** In simulations with daily autocorrelation like ours, a standard Newey-West test with normal critical values rejected a true null about 13% of the time at the 5% level. The fixed-b test rejected it 5.4% of the time, and its 95% intervals covered the true value 94.8% of the time.

## Her procedure (`Analysis /significance_tests.py`)

1. **Day level.** Row loss differences are summed over all assets and minutes of each day. Rows are not treated as independent. Summing weights each asset and day by its number of rows.
2. **Test.** Newey-West t-statistic on the daily series with lag 4(T/100)^(2/9), which is 3 lags at 86 days, and two-sided normal p-values. Clark-West is added for nested comparisons.
3. **Confidence interval.** Bootstrap that resamples days independently (2,000 draws), with the ratio of summed loss difference to summed baseline loss.
4. **Multiple tests.** No correction.
5. **Point estimate.** Mean over folds of the fold-level R² difference. This is the same as ours.

## How the results compare

We ran our test on the 21 `ridge_pool` pipeline comparisons in her `model_linear/sig_pipeline_tests.csv`. We used her per-row predictions (`val_predictions_linear.parquet`) and her row set (rows predicted by all five pipelines). Results are in `model_xgb/method_check_her_pairs.csv`, made by `Analysis /run_method_check.py`.

- The point estimates agree to 1e-12, and every direction agrees.
- Our standard Newey-West p-values are close to hers (largest difference 0.061, most much smaller). The remaining gap comes from the day aggregation and the lag choice.
- Our fixed-b intervals are 1.2 to 3.0 times as wide as her bootstrap intervals (median 2.2). Her bootstrap treats days as independent, but the daily differences have first-order autocorrelation of 0.07 to 0.44.
- She finds 17 of the 21 comparisons significant at 5% (uncorrected). We find 13. All 13 of ours are among her 17.

## The four comparisons where the conclusions differ

| **H** | **Comparison (`ridge_pool`)** | **ΔR²** | **Her 95% CI** | **Her p** | **Our 95% CI** | **Our p** | **Daily autocorrelation** |
|----|----|----|----|----|----|----|----|
| 5 | pooled+id vs per_asset | +0.0017 | +0.0004 to +0.0031 | 0.028 | −0.0003 to +0.0038 | 0.088 | 0.07 |
| 5 | pooled+id+norm vs pooled | −0.0026 | −0.0042 to −0.0011 | 0.012 | −0.0068 to +0.0016 | 0.190 | 0.34 |
| 15 | pooled+id+norm vs pooled | −0.0060 | −0.0093 to −0.0034 | 0.004 | −0.0151 to +0.0026 | 0.142 | 0.36 |
| 30 | pooled+id+norm vs pooled | −0.0089 | −0.0144 to −0.0038 | 0.007 | −0.0196 to +0.0015 | 0.083 | 0.28 |

*ΔR² is candidate minus reference, in R² vs baseline. All p-values are uncorrected. Her p is two-sided Newey-West with normal critical values. Our p is fixed-b.*

In all four, both methods give the same point estimate and the same sign. They differ only in whether the interval excludes zero. Three of the four are static pooled+id+norm against pooled, one per horizon. Under the fixed-b test, the loss from static normalization relative to pooled is not significant at 5% at any horizon. Against pooled+id, the static version's loss remains significant under both methods (p = 0.031 / 0.018 / 0.009 for ours).

## Not covered

Her ablation tests (`sig_ablation_tests.csv`) and interaction tests (`sig_interaction_tests.csv`) were not rerun with our method. Given the interval widths above, results there with p between about 0.005 and 0.05 may also change.
