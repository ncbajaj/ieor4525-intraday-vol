# Numbers for the XGBoost section

All numbers use the pooled set-up and the four validation folds (March, April, May, June). The target is log(RV_fwd_H + 1e-4) and the baseline is log(rv_H + 1e-4). R² vs baseline = 1 − MSE(model)/MSE(baseline). "Ridge" means `ridge_pool`. The July test set was not touched and RUN_TEST stays False.

No existing file was changed. The new scripts and their outputs are in `scratch/`:

| Script | Item | Outputs |
|---|---|---|
| `scratch/q123_tables.py` | 1, 2, 3 | `q1_other_measures.csv`, `q2_per_asset.csv`, `q3_cls_by_fold.csv`, `q3_cls_mean.csv` |
| `scratch/q4_quotes_vs_trades.py` | 4 | `q4_quotes_vs_trades_dm.csv`, `q4_quotes_vs_trades_daily.csv`, `q4_quotes_vs_trades_predictions.parquet`, `q4_runtime.csv`, `q4_repro_check.json`, `q4_log.txt` |
| `scratch/q5_figures_v2.py` | 5 | nine `*_v2.png` files (listed under item 5) |
| `scratch/make_fragments.py` | 1 to 4 | prints the tables and LaTeX rows below from the CSVs above |

---

## 1. Other measures for pooled XGBoost

Mean of the four folds. Each cell is baseline / Ridge / XGBoost.

| Measure | H = 5 | H = 15 | H = 30 |
|---|---|---|---|
| R² vs baseline | 0.000 / 0.459 / 0.462 | 0.000 / 0.426 / 0.418 | 0.000 / 0.454 / 0.446 |
| RMSE (log units) | 0.777 / 0.571 / 0.570 | 0.430 / 0.326 / 0.328 | 0.335 / 0.248 / 0.249 |
| MAE (log units) | 0.510 / 0.384 / 0.380 | 0.300 / 0.227 / 0.227 | 0.251 / 0.182 / 0.183 |
| QLIKE | 19.227 / 0.715 / 0.672 | 2.510 / 0.213 / 0.208 | 0.389 / 0.137 / 0.134 |
| Spearman | 0.581 / 0.716 / 0.720 | 0.783 / 0.854 / 0.853 | 0.839 / 0.893 / 0.893 |
| Spearman, within asset | 0.456 / 0.607 / 0.611 | 0.648 / 0.736 / 0.734 | 0.709 / 0.775 / 0.772 |

XGBoost minus Ridge: R² +0.003 / −0.008 / −0.007, RMSE −0.002 / +0.002 / +0.002, MAE −0.004 / +0.001 / +0.001, QLIKE −0.043 / −0.005 / −0.003, Spearman +0.004 / −0.001 / −0.000, within-asset Spearman +0.004 / −0.002 / −0.003. XGBoost has the lower QLIKE at every horizon. On every other measure it is ahead only at H = 5.

**Sources**
- `model_xgb/val_metrics_by_fold_with_avg.csv`, rows `pipeline == "pooled"`, `fold` in fold1 to fold4, `model` in baseline / ridge_pool / xgb.
- Columns `r2_vs_base`, `rmse`, `mae`, `qlike`, `spearman`, `spearman_asset_mean`, each the mean over the four folds.
- These columns were written by `metrics` (`Analysis /xgb_lib.py`, part A, a verbatim copy of Zhaojing's function). Nothing had to be recomputed.

**Checks**
- `r2_vs_base`, `rmse` and `qlike` equal `model_xgb/val_summary_with_avg.csv` (max difference 1e-16). That file has no MAE or Spearman columns.
- The baseline and Ridge rows equal her `model_linear/val_metrics_by_fold.csv` (max difference 7e-12).

**Mismatches and assumptions**
- Her Table `tab:measures` shows RMSE 0.778 / 0.572 at H = 5. The saved values are 0.77746 and 0.57146, which round to 0.777 and 0.571. Her table seems to round a 4-decimal print a second time (0.7775 → 0.778). Only these two cells are affected. All XGBoost values round the same either way.
- Her table prints QLIKE as 19.2 / 0.72, 2.51 / 0.21, 0.39 / 0.14. In her format the XGBoost values are 0.67 / 0.21 / 0.13. The rows below use 3 decimals as requested.
- "Spearman, within asset" is `spearman_asset_mean`: the mean over assets of the within-asset Spearman, computed per fold, then averaged over folds. This is the same column her table uses.

**LaTeX rows** (cells: baseline / Ridge / XGBoost)
```latex
RMSE (log units) & 0.777 / 0.571 / 0.570 & 0.430 / 0.326 / 0.328 & 0.335 / 0.248 / 0.249 \\
MAE (log units) & 0.510 / 0.384 / 0.380 & 0.300 / 0.227 / 0.227 & 0.251 / 0.182 / 0.183 \\
QLIKE & 19.227 / 0.715 / 0.672 & 2.510 / 0.213 / 0.208 & 0.389 / 0.137 / 0.134 \\
Spearman & 0.581 / 0.716 / 0.720 & 0.783 / 0.854 / 0.853 & 0.839 / 0.893 / 0.893 \\
Spearman, within asset & 0.456 / 0.607 / 0.611 & 0.648 / 0.736 / 0.734 & 0.709 / 0.775 / 0.772 \\
```
Optional first row: `$R^2$ vs baseline & 0.000 / 0.459 / 0.462 & 0.000 / 0.426 / 0.418 & 0.000 / 0.454 / 0.446 \\`

Optional XGBoost − Ridge version (one number per cell):
```latex
RMSE (log units) & $-$0.002 & +0.002 & +0.002 \\
MAE (log units) & $-$0.004 & +0.001 & +0.001 \\
QLIKE & $-$0.043 & $-$0.005 & $-$0.003 \\
Spearman & +0.004 & $-$0.001 & $-$0.000 \\
Spearman, within asset & +0.004 & $-$0.002 & $-$0.003 \\
```

---

## 2. Per-asset results, pooled

All four months are combined per asset: squared errors are summed over the four folds, then R² = 1 − SSE/SSE_base. RMSE is computed on the combined rows.

| Asset | XGB R² 5 | 15 | 30 | XGB RMSE 5 | 15 | 30 | XGB − Ridge 5 | 15 | 30 |
|---|---|---|---|---|---|---|---|---|---|
| ABR | 0.461 | 0.433 | 0.479 | 0.450 | 0.282 | 0.229 | +0.009 | -0.003 | -0.016 |
| AMZN | 0.443 | 0.389 | 0.389 | 0.358 | 0.248 | 0.219 | +0.010 | +0.010 | -0.014 |
| ASML | 0.451 | 0.401 | 0.393 | 0.434 | 0.280 | 0.235 | +0.021 | -0.000 | -0.010 |
| BA | 0.452 | 0.394 | 0.452 | 0.357 | 0.253 | 0.219 | +0.009 | -0.019 | -0.011 |
| COIN | 0.391 | 0.344 | 0.343 | 0.448 | 0.330 | 0.290 | +0.003 | -0.017 | -0.029 |
| GS | 0.458 | 0.434 | 0.502 | 0.367 | 0.246 | 0.211 | +0.014 | +0.019 | +0.019 |
| NET | 0.440 | 0.432 | 0.518 | 0.396 | 0.262 | 0.218 | +0.006 | +0.002 | +0.002 |
| NFLX | 0.449 | 0.395 | 0.433 | 0.373 | 0.257 | 0.223 | +0.003 | +0.005 | -0.002 |
| NIO | 0.470 | 0.422 | 0.498 | 0.363 | 0.233 | 0.197 | +0.032 | +0.023 | +0.028 |
| NKE | 0.429 | 0.415 | 0.462 | 0.367 | 0.256 | 0.213 | +0.000 | -0.013 | -0.020 |
| NVDA | 0.453 | 0.404 | 0.453 | 0.364 | 0.241 | 0.206 | +0.007 | +0.003 | +0.004 |
| TGP | 0.463 | 0.424 | 0.431 | 1.294 | 0.726 | 0.457 | -0.003 | -0.022 | -0.022 |
| TSLA | 0.459 | 0.379 | 0.423 | 0.371 | 0.247 | 0.208 | +0.012 | -0.003 | +0.006 |
| UAL | 0.464 | 0.438 | 0.517 | 0.371 | 0.245 | 0.206 | +0.014 | +0.013 | +0.011 |
| UBS | 0.456 | 0.402 | 0.378 | 0.436 | 0.248 | 0.200 | +0.003 | -0.009 | -0.015 |
| USX | 0.479 | 0.431 | 0.448 | 1.196 | 0.536 | 0.361 | -0.000 | -0.013 | -0.006 |
| ZNGA | 0.471 | 0.457 | 0.484 | 0.461 | 0.263 | 0.210 | +0.002 | +0.005 | -0.001 |

**Summary of XGB − Ridge**
- H = 5: XGBoost ahead for 15 of 17 assets. Mean +0.008, median +0.007, range TGP −0.003 to NIO +0.032.
- H = 15: XGBoost ahead for 8 of 17. Mean −0.001, median −0.000, range TGP −0.022 to NIO +0.023.
- H = 30: XGBoost ahead for 6 of 17. Mean −0.004, median −0.006, range COIN −0.029 to NIO +0.028.
- XGBoost is ahead at all three horizons for NIO, GS, NET, NVDA and UAL. It is clearly ahead (0.011 to 0.032) for NIO, GS and UAL.

**Sources**
- XGB R² and RMSE: `model_xgb/metrics_by_asset.csv`, rows `pipeline == "pooled"`, `model == "xgb"`, columns `r2_vs_base`, `rmse`. That file was built with `group_metrics` over the four folds' predictions.
- Ridge R²: her `model_linear/metrics_by_asset.csv`, rows `pipeline == "pooled"`, `model == "ridge_pool"`, column `r2_vs_base`. This is the file behind her Table `tab:byasset`.
- XGB − Ridge: the difference of the two.

**Aggregation of `per_asset_r2_xgb_vs_ridge_pool.csv`**
- The CSV was built in `xgb_model.ipynb` (cell 34) with `xgb_lib.by_asset`. That function concatenates the four folds' predictions, sums squared errors per asset and returns 1 − SSE/SSE_base. So it uses all four months combined, not a mean of fold R² values.
- Her per-asset table uses `group_metrics` on the four folds combined (her `model.ipynb`, cell 51). The two aggregations are the same.
- Checked: the CSV columns "xgb pooled", "ridge_pool pooled" and "xgb − ridge (pooled)" match the table above to 2e-16.
- I also recomputed the XGB R² and RMSE with `xgb_lib.group_metrics` on `model_xgb/val_predictions.parquet`. They match to 1e-16.
- The Ridge column reproduces her Table `tab:byasset` (ABR 0.452 / 0.436 / 0.495, AMZN 0.433 / 0.379 / 0.403, COIN 0.388 / 0.361 / 0.372).

**Mismatches and assumptions**
- The CSV has no RMSE. RMSE comes from `metrics_by_asset.csv`, as described above.
- The CSV's "xgb norm" and "ridge_pool norm" columns are the rolling z-score set-up (old naming). They are not used here.
- Per-asset R² values on combined months do not average to the headline fold-mean R² (0.462 / 0.418 / 0.446). That is expected.
- COIN is included. Both models are pooled and score COIN on the same rows, so the caveat in her caption (pooled vs per_asset) does not apply.
- TGP and USX have large RMSE because many of their minutes have no trade. Their R² is in line with the other assets.
- Her table prints RMSE to 2 decimals. The LaTeX rows below do the same. The markdown table above keeps 3 decimals.

**LaTeX rows** (same column layout as her `tab:byasset`: R² 5/15/30, RMSE 5/15/30, XGB − Ridge 5/15/30)
```latex
ABR & 0.461 & 0.433 & 0.479 & 0.45 & 0.28 & 0.23 & +0.009 & $-$0.003 & $-$0.016 \\
AMZN & 0.443 & 0.389 & 0.389 & 0.36 & 0.25 & 0.22 & +0.010 & +0.010 & $-$0.014 \\
ASML & 0.451 & 0.401 & 0.393 & 0.43 & 0.28 & 0.23 & +0.021 & $-$0.000 & $-$0.010 \\
BA & 0.452 & 0.394 & 0.452 & 0.36 & 0.25 & 0.22 & +0.009 & $-$0.019 & $-$0.011 \\
COIN & 0.391 & 0.344 & 0.343 & 0.45 & 0.33 & 0.29 & +0.003 & $-$0.017 & $-$0.029 \\
GS & 0.458 & 0.434 & 0.502 & 0.37 & 0.25 & 0.21 & +0.014 & +0.019 & +0.019 \\
NET & 0.440 & 0.432 & 0.518 & 0.40 & 0.26 & 0.22 & +0.006 & +0.002 & +0.002 \\
NFLX & 0.449 & 0.395 & 0.433 & 0.37 & 0.26 & 0.22 & +0.003 & +0.005 & $-$0.002 \\
NIO & 0.470 & 0.422 & 0.498 & 0.36 & 0.23 & 0.20 & +0.032 & +0.023 & +0.028 \\
NKE & 0.429 & 0.415 & 0.462 & 0.37 & 0.26 & 0.21 & +0.000 & $-$0.013 & $-$0.020 \\
NVDA & 0.453 & 0.404 & 0.453 & 0.36 & 0.24 & 0.21 & +0.007 & +0.003 & +0.004 \\
TGP & 0.463 & 0.424 & 0.431 & 1.29 & 0.73 & 0.46 & $-$0.003 & $-$0.022 & $-$0.022 \\
TSLA & 0.459 & 0.379 & 0.423 & 0.37 & 0.25 & 0.21 & +0.012 & $-$0.003 & +0.006 \\
UAL & 0.464 & 0.438 & 0.517 & 0.37 & 0.24 & 0.21 & +0.014 & +0.013 & +0.011 \\
UBS & 0.456 & 0.402 & 0.378 & 0.44 & 0.25 & 0.20 & +0.003 & $-$0.009 & $-$0.015 \\
USX & 0.479 & 0.431 & 0.448 & 1.20 & 0.54 & 0.36 & $-$0.000 & $-$0.013 & $-$0.006 \\
ZNGA & 0.471 & 0.457 & 0.484 & 0.46 & 0.26 & 0.21 & +0.002 & +0.005 & $-$0.001 \\
```
Values shown as $-$0.000 are small negatives (for example ASML H = 15 is −0.0003). Write them as 0.000 if you prefer.

---

## 3. Recall for the top-decile task

Recall and precision among the 10% of intervals with the highest score. Each value is the mean of fold1 to fold4.

| Scorer | Recall 5 | 15 | 30 | Precision 5 | 15 | 30 |
|---|---|---|---|---|---|---|
| Trailing-RV baseline | 0.526 | 0.628 | 0.577 | 0.320 | 0.354 | 0.323 |
| Ridge regression forecast | 0.634 | 0.721 | 0.727 | 0.385 | 0.401 | 0.387 |
| XGBoost regression forecast | 0.639 | 0.736 | 0.740 | 0.388 | 0.405 | 0.391 |
| XGBoost classifier | 0.666 | 0.743 | 0.743 | 0.395 | 0.404 | 0.387 |

- The XGBoost regression forecast catches 64% / 74% / 74% of the volatile intervals. That is 0.5 / 1.5 / 1.3 points more than Ridge.
- Precision is 39% / 41% / 39%.
- Recall is much lower in fold1 (March) for every scorer: 0.48 / 0.53 / 0.54 for XGBoost. In folds 2 to 4 it is 0.66 to 0.84. Per-fold values are in `scratch/q3_cls_by_fold.csv`.

**Method (same as the linear part)**
- Labels: each asset's 90th percentile of forward RV in the fold's training window. Only assets with at least 500 training rows are used.
- Score: forecast − log(threshold + 1e-4).
- Metric: `cls_metrics` (`xgb_lib.py`, part A, her function), using `recall_top10` and `precision_top10`.
- Averaging: mean over fold1 to fold4. The "all folds pooled" rows are excluded, as in her reported numbers.

**Sources**
- XGBoost regression forecast and classifier: `model_xgb/classification_scores.parquet` (columns `label`, `s_xgbreg`, `p_xgb`, `s_base`) and `model_xgb/classification_metrics.csv` (scorers "xgb regression forecast", "xgb classifier", "trailing-RV baseline").
- I recomputed every value with `L.cls_metrics` in `scratch/q123_tables.py`. The recomputed values equal the saved file.
- The XGBoost classifier was saved, so its recall is given above.

**Linear check (reproduced)**
- I rebuilt her score from her saved Ridge predictions (`model_linear/val_predictions_linear.parquet`, `pipeline == "pooled"`, `model == "ridge_pool"`).
- The threshold log(thr + 1e-4) was recovered as log(rv_H + 1e-4) − `s_base`.
- With `cls_metrics`:
  - Ridge recall is 0.634 / 0.721 / 0.727, which rounds to 63% / 72% / 73%.
  - Baseline recall is 0.526 / 0.628 / 0.577, which rounds to 53% / 63% / 58%.
  - Both match her text and her `model_linear/classification_metrics.csv`.
- Her text also says that 38 to 40% of flagged intervals are volatile, against 32 to 35% for the baseline. This also matches (0.385 to 0.401 and 0.320 to 0.354).
- Her label frame and the XGBoost label frame have the same number of rows in every fold and horizon (for example 142,048 at H = 5, fold1). Because her recall is reproduced exactly with the XGBoost labels, the labels are the same.

**Extra (not asked):** average precision (PR-AUC), mean of four folds.
- XGBoost regression forecast: 0.495 / 0.593 / 0.599.
- XGBoost classifier: 0.507 / 0.588 / 0.580.
- Ridge: 0.474 / 0.575 / 0.582.
- Baseline: 0.366 / 0.443 / 0.395.

**LaTeX rows** (recall 5/15/30, then precision 5/15/30)
```latex
Trailing-RV baseline & 0.526 & 0.628 & 0.577 & 0.320 & 0.354 & 0.323 \\
Ridge regression forecast & 0.634 & 0.721 & 0.727 & 0.385 & 0.401 & 0.387 \\
XGBoost regression forecast & 0.639 & 0.736 & 0.740 & 0.388 & 0.405 & 0.391 \\
XGBoost classifier & 0.666 & 0.743 & 0.743 & 0.395 & 0.404 & 0.387 \\
```

---

## 4. Quotes vs trades for XGBoost

**Does it already exist at H = 15?** No.
- The only related XGBoost output is the drop-one-block ablation (`model_xgb/ablation_dm_H15.csv`). It removes one block from the full model. Dropping quote changes R² by −0.000 and dropping order flow by +0.003, both not significant.
- That answers a different question. No trade-only or trade+quote+orderflow XGBoost run existed, so I ran one.

**Set-up**
- Pooled, frozen pooled parameters from `xgb_params.json`: depth 6, learning rate 0.05, min_child_weight 500, subsample 1, colsample 1, alpha 0, lambda 1.
- `xgb_lib.fit_unit` per fold: early stopping on the inner split (last 20% of training days), then a refit on the full training window with trees scaled by n_train/n_inner.
- Four folds, seed 0.
- (a) price + activity + liquidity = 152 features.
- (b) (a) + quote + orderflow = 237 features.
- These are the same two sets as her `ablation_all.csv` rows "trade only" and "trade + quote + orderflow".
- Day-level DM test: `xgb_compare.dm_pair`, the helper the block ablation (`xgb_step6.ablation`) uses. The squared-error difference is averaged within asset and day, then across assets (86 days). Fixed-b inference: Bartlett kernel, M = 17, simulated null.

**Reproduction check**
- The same code with all 285 features at H = 15 gives predictions identical to `model_xgb/val_predictions.parquet` (535,565 rows, max difference 0.0).

| H | R² (a) trades | R² (b) + quotes | (b) − (a) | 95% CI for daily R² gain | DM p (MSE) | Holm p | Days (b) better | QLIKE p |
|---|---|---|---|---|---|---|---|---|
| 5 | 0.454 | 0.456 | +0.003 | +0.001 to +0.004 | 0.002 | 0.002 | 66% | 0.057 |
| 15 | 0.398 | 0.406 | +0.008 | +0.005 to +0.012 | < 0.001 | < 0.001 | 71% | 0.120 |
| 30 | 0.409 | 0.422 | +0.013 | +0.009 to +0.017 | < 0.001 | < 0.001 | 76% | 0.017 |

- Adding quote and order-flow features raises R² by 0.003 / 0.008 / 0.013. The gain is significant at every horizon, also after Holm correction over the three horizons.
- QLIKE also improves (0.664 → 0.653, 0.208 → 0.206, 0.138 → 0.136), but that is significant only at H = 30 before correction (Holm p 0.05 to 0.12).
- Compared with Ridge on the same sets (her `model_linear/ablation_all.csv`, pooled, ridge):
  - Ridge (a) → (b): 0.455 → 0.458, 0.400 → 0.414, 0.410 → 0.430.
  - Ridge gains: +0.003 / +0.014 / +0.020.
  - So XGBoost gains the same as Ridge at H = 5 and somewhat less at the longer horizons.
  - Her report gives the gain without a DM test. Her `sig_ablation_tests.csv` has no test for this pair.

**Runtime** (10 CPUs, `scratch/q4_runtime.csv`)

| Fit (4 folds) | H = 5 | H = 15 | H = 30 |
|---|---|---|---|
| (a) 152 features | 28 s | 27 s | 31 s |
| (b) 237 features | 44 s | 54 s | 46 s |

- The full 285-feature reproduction took 65 s.
- The whole script took 5.0 min, including loading the data.
- Mean refit trees: (a) 129 / 140 / 189, (b) 137 / 211 / 179.

**Sources:** `scratch/q4_quotes_vs_trades.py`. The output columns of `scratch/q4_quotes_vs_trades_dm.csv` map to the table as follows:
- `r2_ref`, `r2_alt`, `r2_gain`
- `r2gain_ci_lo`, `r2gain_ci_hi`
- `mse_p` (fixed-b), `mse_days_alt_better`
- `qlike_p`, `qlike_ref`, `qlike_alt`
- Holm values from `xgb_step6.holm`.

**Mismatches and assumptions**
- p-values shown as < 0.001 come from the simulated null with 20,000 draws. H = 30 sits at the simulation floor (p = 0.00005).
- The H = 5 test uses 549,815 common rows, H = 15 uses 535,565 and H = 30 uses 514,190. These are the full pooled validation rows at each horizon.
- One seed only. The seed noise in the pooled set-up is about 0.003 in R² (`xgb_vs_linear_summary.csv`, `noise_floor_sd`). So at H = 5 the gain is about one seed sd. The paired DM test still finds it, because both runs use the same seed and rows.

---

## 5. Figures with wrong legends

Each figure was redrawn from its saved CSV. The plotting code was copied from `Analysis /xgb_model.ipynb` (cells 1, 15, 24, 37). The only change is the label "pooled+id+norm" → "pooled+id+rollz". Colours, markers, data and layout are unchanged. The three copies of each original (in `model_xgb/`, `report_team/figures/`, `report_merged/figures/`) were identical, so each v2 is saved next to every copy:

| Original | New file(s) | Data |
|---|---|---|
| `figures/xgb_tuning_sensitivity_multiseed.png` | `report_team/figures/xgb_tuning_sensitivity_multiseed_v2.png`, `report_merged/figures/xgb_tuning_sensitivity_multiseed_v2.png`, `model_xgb/tuning_sensitivity_multiseed_v2.png` | `model_xgb/tuning_sensitivity_multiseed.csv` |
| `figures/xgb_xgb_vs_linear.png` | `report_team/figures/xgb_xgb_vs_linear_v2.png`, `report_merged/figures/xgb_xgb_vs_linear_v2.png`, `model_xgb/xgb_vs_linear_v2.png` | `model_xgb/xgb_vs_linear_summary.csv` |
| `figures/xgb_block_importance.png` | `report_team/figures/xgb_block_importance_v2.png`, `report_merged/figures/xgb_block_importance_v2.png`, `model_xgb/block_importance_v2.png` | `model_xgb/block_importance.csv` |

**Check that the relabel is correct**
- In `xgb_vs_linear_summary.csv` the "pooled+id+norm" rows hold XGBoost R² 0.458 / 0.419 / 0.438 and Ridge 0.453 / 0.408 / 0.428.
- These are the rolling z-score values in the current `val_metrics_by_fold_with_avg.csv` (pipeline "pooled+id+rollz") and in her `val_metrics_by_fold.csv`. The static values are XGBoost 0.460 / 0.414 / 0.417 and Ridge 0.457 / 0.421 / 0.445.
- So both bars in that figure are rollz, and the new label is right.
- The tuning and block-importance CSVs only exist for the old "pooled+id+norm" tag, which was the rolling set-up when they were made (`xgb_params.json` and `build_pipes` use the same old name).

**Would adding static pooled+id+norm as a separate series be easy?** (not added)

| Figure | Easy? | Reason |
|---|---|---|
| xgb vs linear | Yes | Static XGBoost R² is in `val_metrics_by_fold_with_avg.csv` (pipeline "pooled+id+norm"). Static best linear is in her `val_metrics_by_fold.csv`. The static seed sd (0.0038) is in `model_xgb/tuning_static_norm.json`. It means adding a fifth bar pair and a few lines of code, with no refitting. |
| Tuning sensitivity | No | `model_xgb/tuning_static_norm.csv` has one pass from a different starting point (colsample 0.5, min_child_weight 1). It covers only max_depth, min_child_weight and one learning-rate point. The curves would not be comparable. A full static sweep needs new multi-seed tuning runs. |
| Block importance | No | No static models are saved. The 12 "pooled+id+norm" models in `model_xgb/models/` are the rolling ones. It needs static refits (about 1 min per H) and a permutation importance run, so new computation. |

---

## Could not be found or not done

- Static pooled+id+norm block importance and full static tuning sensitivity: no saved data (see item 5).
- A DM test for quotes vs trades in the linear part: her outputs report the Ridge gain but no test for this pair.
- RMSE per asset is not in `per_asset_r2_xgb_vs_ridge_pool.csv`. It was taken from `model_xgb/metrics_by_asset.csv` instead, so nothing is missing.
- Everything else asked for was found or computed.
