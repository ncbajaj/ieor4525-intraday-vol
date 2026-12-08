# XGBoost

This section adds a gradient-boosted tree model (XGBoost) to the linear study.
It uses the same data, features, folds, row masks, target and baseline as the linear models.
The main comparison is with Ridge on selected features in the pooled set-up (`ridge_pool`), the model the linear report uses in all later sections.
The other five linear models are secondary.
All numbers are validation results on March to June 2021. July has not been touched.

## 1. Summary

- On R² vs baseline, pooled XGBoost and pooled Ridge are close. XGBoost is 0.003 ahead at H = 5 and 0.008 behind at H = 15 and H = 30.
- XGBoost is better at the top-decile task. Ranking by its regression forecast gives an average precision of 0.50 / 0.59 / 0.60, against 0.47 / 0.58 / 0.58 for the linear regression forecast.
- Normalization hurts XGBoost much less than it hurts the linear models. In the normalized set-up XGBoost leads Ridge at every horizon.
- XGBoost gains where the linear model gains most: the first half hour and volatile markets. It loses ground in calm markets and in the early afternoon.
- XGBoost trained on one asset at a time is weak. It needs the pooled data.
- Significance tests with confidence intervals are built and tested. They will run when the per-row linear predictions arrive.

## 2. Set-up

**Same pipeline.** The XGBoost code imports the linear notebook's helpers unchanged: `load()`, the four set-ups, the folds, the row masks, the target `log(RV_fwd_H + 1e-4)`, the baseline `log(rv_H + 1e-4)` and the scoring function. Every one of the 48 baseline scores (4 set-ups × 3 horizons × 4 folds) matches the linear results exactly. The two studies therefore score the same rows.

**Features.** XGBoost receives all 285 features. `ridge_pool` uses the 70 to 100 features a Lasso keeps in each fold. Both start from the same candidate set and each does its own selection: Lasso for Ridge, the tree splits for XGBoost. The linear report shows that Ridge on the selected features and Ridge on all features score the same, so this difference does not drive the comparison.

**Missing values.** XGBoost takes the raw features with missing values left in. It learns a default direction for missing values at each split. No winsorizing or imputing is needed.

**Fitting.** Trees are grown with the histogram method (`tree_method = "hist"`, 256 bins). The loss is squared error on the log target, as for the linear models.

**Number of trees.** In each fold the model is first fit on the inner split (training days minus the last 20%). Early stopping on the inner validation part (the last 20% of training days) gives a tree count. The final model is refit on the full training window with

`n_refit = round(trees_inner × training rows / inner-training rows)`

The validation month is never used to choose anything. The average refit size is about 150 to 230 trees for the pooled set-up and 330 to 420 for the normalized one.

**per_asset.** The per_asset set-up uses the pooled settings without separate tuning. The number of trees is set per asset by early stopping on that asset's own inner split.

**Seeds.** The main run uses one seed. The seed standard deviation from the tuning study (0.003 for pooled, 0.0009 for normalized, in R² vs baseline) is the noise floor for single-seed differences.

## 3. Results

*R² vs baseline by training set-up and horizon (H = 5 / 15 / 30), mean over 4 folds.*

| **Model** | **per_asset** | **pooled** | **pooled+id** | **pooled+id+norm** |
|----|----|----|----|----|
| Ridge, selected (`ridge_pool`) | 0.459 / 0.413 / 0.425 | 0.459 / 0.426 / 0.454 | 0.460 / 0.428 / 0.454 | 0.453 / 0.408 / 0.428 |
| Best linear model | 0.460 / 0.413 / 0.425 | 0.463 / 0.429 / 0.457 | 0.463 / 0.430 / 0.456 | 0.456 / 0.412 / 0.434 |
| **XGBoost** | 0.444 / 0.370 / 0.340 | 0.462 / 0.418 / 0.446 | 0.462 / 0.421 / 0.446 | 0.458 / 0.419 / 0.438 |

![XGBoost vs linear](model_xgb/xgb_vs_linear.png)

**Pooled.** XGBoost and Ridge are close. At H = 5 XGBoost is 0.003 ahead, which is the size of the seed noise. At H = 15 and H = 30 it is 0.008 behind. A gap of 0.008 is about two and a half seed standard deviations, so it is probably real, but the formal test is still to come (section 10).

**pooled+id.** As for the linear models, the asset intercepts change nothing.

**per_asset.** XGBoost on one asset is clearly worse than Ridge on one asset. The loss grows with the horizon: 0.015, 0.043 and 0.085. Each asset has 4,500 to 39,000 training rows per fold (median 23,000), and its inner validation part has 1,000 to 8,000 rows. The pooled set-up has seventeen times as much. That is too little data to grow and stop trees reliably. This mirrors the linear finding that OLS on all features fails on one asset: a flexible model needs the pooled data.

**Per asset in the pooled set-up.** At H = 5 XGBoost beats Ridge on 15 of 17 assets. At H = 15 it wins on 8 and at H = 30 on 6. NIO gains most at every horizon (+0.023 to +0.032). TGP and COIN lose most (down to −0.029). The full table is in `model_xgb/per_asset_r2_xgb_vs_ridge_pool.csv`.

## 4. Normalization hurts XGBoost less

The linear report finds that standardizing each asset's features (pooled+id+norm) costs 0.006 / 0.018 / 0.026 against pooled. Its explanation is that differences in magnitude between assets carry information, which standardization removes.

XGBoost loses much less.

*Change in R² vs baseline from pooled to pooled+id+norm.*

| **Model** | **H = 5** | **H = 15** | **H = 30** |
|----|----|----|----|
| Ridge, selected | −0.006 | −0.018 | −0.026 |
| XGBoost | −0.004 | +0.001 | −0.009 |

In the normalized set-up XGBoost leads Ridge by 0.005 / 0.011 / 0.010. This is the only set-up where it leads at every horizon.

The feature importance results (section 11) fit the linear report's explanation. After normalization, XGBoost relies more on two blocks that still carry magnitude:

- The asset identifier block becomes important (R² drop 0.057 / 0.034 / 0.022 when it is shuffled). In Ridge an asset dummy can only shift the forecast up or down. In a tree it can switch on a different relation for each asset, so the model can rebuild some of the magnitude information the standardization removed.
- The cross-asset block, which describes the whole market, grows from 0.004 / 0.017 / 0.026 to 0.017 / 0.047 / 0.075.

So magnitude does carry information, and a tree model can recover part of it from the asset identity and from interactions. A linear model cannot.

## 5. Time of day and volatility regime

*R² vs baseline by time of day (pooled, all four validation months). Ridge / XGBoost.*

| **Time** | **H = 5** | **H = 15** | **H = 30** |
|----|----|----|----|
| 09:30 to 10:00 | 0.457 / 0.466 | 0.550 / 0.570 | 0.695 / 0.718 |
| 10:00 to 11:30 | 0.468 / 0.468 | 0.428 / 0.419 | 0.550 / 0.539 |
| 11:30 to 14:00 | 0.455 / 0.458 | 0.402 / 0.390 | 0.353 / 0.341 |
| 14:00 to 15:00 | 0.466 / 0.464 | 0.432 / 0.411 | 0.358 / 0.327 |
| 15:00 to 16:00 | 0.451 / 0.465 | 0.409 / 0.415 | 0.407 / 0.427 |

*R² vs baseline by market volatility (pooled). Ridge / XGBoost.*

| **Regime** | **H = 5** | **H = 15** | **H = 30** |
|----|----|----|----|
| High vol | 0.457 / 0.462 | 0.471 / 0.477 | 0.605 / 0.613 |
| Mid vol | 0.463 / 0.465 | 0.412 / 0.405 | 0.449 / 0.441 |
| Low vol | 0.459 / 0.461 | 0.415 / 0.400 | 0.361 / 0.344 |

![Breakdowns](model_xgb/breakdowns.png)

At H = 5 the two models are within 0.009 everywhere except the last hour, where XGBoost is ahead by 0.014.

At H = 15 and H = 30 the pattern is clear. XGBoost is ahead in the first half hour (+0.021, +0.023), in the last hour (+0.005, +0.020) and in volatile markets (+0.006, +0.008). It is behind in the early afternoon (−0.021, −0.031) and in calm markets (−0.015, −0.016).

The linear report explains the gain at the open and in volatile markets as mean reversion: volatility is temporarily high and about to fall. XGBoost captures this effect better. The likely reason is that the speed of reversion depends on how high volatility is, which a tree can model and a straight line cannot. In calm periods there is less to revert, and the smoother linear forecast does better.

## 6. Top-decile classification

The task is to predict whether the next interval will be among the most volatile 10% for that asset. The labels use the linear report's thresholds (the 90th percentile of each asset's training target). The trailing-RV baseline gives exactly the linear report's numbers in every fold and horizon. This confirms that both studies use the same labels and rows.

Two XGBoost scorers are compared:

- **XGBoost classifier.** A separate model trained on the label (`binary:logistic`). Its minimum leaf size was chosen on the inner split from {1, 10, 100, 500}.
- **XGBoost regression forecast.** The regression model's forecast, used as a ranking score. This is the same approach as the linear report's regression forecast.

*Average precision (PR-AUC), mean of 4 folds.*

| **Scorer** | **H = 5** | **H = 15** | **H = 30** |
|----|----|----|----|
| Trailing-RV baseline | 0.366 | 0.443 | 0.395 |
| Linear logistic | 0.473 | 0.570 | 0.569 |
| Linear regression forecast | 0.474 | 0.575 | 0.582 |
| XGBoost classifier | **0.507** | 0.588 | 0.580 |
| XGBoost regression forecast | 0.495 | **0.593** | **0.599** |

![Classification reliability](model_xgb/classification_reliability.png)

The XGBoost regression forecast beats the linear regression forecast at every horizon, by 0.021 / 0.018 / 0.017. The XGBoost classifier is the best scorer at H = 5 (+0.033). At H = 30 it only ties with the linear regression forecast (0.580 against 0.582). Precision among the top 10% of scores rises by at most 0.010.

This fits section 5. The top decile is mostly made of volatile periods, which is where XGBoost does better.

As in the linear report, a dedicated classifier is no better than the regression forecast at H = 15 and H = 30. The XGBoost classifier's probabilities are well calibrated. Its Brier score is 0.042 / 0.033 / 0.030 against a reference of 0.061 / 0.057 / 0.055. Its calibration error (ECE) is 0.012 to 0.016, slightly lower than the logistic model's 0.017 to 0.019.

## 7. Leave-one-asset-out

The set-up is the same as in the linear report. Each asset in turn is left out of training and inner-split tuning and is then forecast with the pooled model. The tree count comes from early stopping on the other assets' inner split. The numbers below are averages over the 17 assets.

*Average R² vs baseline across assets (H = 5 / 15 / 30).*

| **Training** | **Ridge** | **XGBoost** |
|----|----|----|
| Pooled, asset seen | 0.444 / 0.412 / 0.452 | 0.452 / 0.411 / 0.447 |
| Pooled, asset left out | 0.436 / 0.394 / 0.421 | 0.439 / 0.388 / 0.412 |
| per_asset | 0.444 / 0.395 / 0.419 | 0.428 / 0.348 / 0.331 |
| Normalized, asset left out | 0.408 / 0.355 / 0.379 | 0.423 / 0.367 / 0.393 |

XGBoost transfers to an unseen asset about as well as Ridge. The loss from leaving the asset out is 0.013 / 0.023 / 0.035, a little larger than Ridge's 0.008 / 0.018 / 0.031.

For Ridge, the left-out result equals what a model trained on that asset alone achieves. For XGBoost it is clearly better than the single-asset model (0.388 against 0.348 at H = 15, 0.412 against 0.331 at H = 30). An XGBoost model that has never seen the asset is better than one trained only on it. This is the strongest evidence that XGBoost needs pooling.

With normalized features, XGBoost transfers better than Ridge (+0.015 / +0.012 / +0.014).

Assets that transfer poorly:

- **UBS.** At H = 30 it drops to 0.193 from 0.378 when seen. Ridge drops further, to 0.151.
- **TGP.** XGBoost drops to 0.343 from 0.431 at H = 30. Ridge keeps 0.435. A likely reason is that a tree cannot forecast outside the range of targets it saw in training. Most zero-volatility intervals are in TGP and USX, so without TGP the model sees few of them.
- **ASML.** It transfers better for XGBoost (0.375 at H = 30) than for Ridge (0.311).

The same caveat as in the linear report applies. The left-out asset still enters the market-wide features of the other assets.

## 8. Intervals that contain filled minutes

*R² vs baseline by filled minutes in the forecast window (pooled). Ridge / XGBoost.*

| **Forecast window** | **Share of rows, H = 5 / 15 / 30** | **H = 5** | **H = 15** | **H = 30** |
|----|----|----|----|----|
| No filled minute | 83% / 77% / 73% | 0.445 / 0.456 | 0.409 / 0.412 | 0.463 / 0.463 |
| Some filled minutes | 15% / 23% / 27% | 0.587 / 0.591 | 0.475 / 0.456 | 0.443 / 0.426 |
| All minutes filled | 1.4% / 0.1% / 0.0% | 0.139 / 0.119 | −0.015 / −0.030 | n/a |

XGBoost's result does not come from filled minutes. In windows with no filled minute it matches or beats Ridge at every horizon (+0.011 / +0.003 / 0.000). It falls behind in partly filled windows at H = 15 and H = 30 (−0.018, −0.017). In windows where every minute is filled, neither model beats the baseline by much.

## 9. Hyperparameter study

The settings were chosen on the inner split of fold 1 at H = 15, separately for the pooled and normalized set-ups. pooled+id and per_asset use the pooled settings. The validation months were not used.

**Search.** A coordinate search changes one parameter at a time while the others stay fixed, and repeats until nothing changes. Every candidate uses early stopping on the inner validation part.

**Noise check.** A single-seed search can pick settings that win by chance. Each candidate was therefore refit with three seeds. Two candidates count as tied if they differ by less than twice the seed standard deviation (0.006 for pooled, 0.0018 for normalized). A tie goes to XGBoost's default value.

**What each parameter does.**

- `max_depth`: how many splits a single tree may stack. Deeper trees capture more interactions but can memorize noise.
- `learning_rate`: how much each new tree corrects the previous ones. Smaller steps need more trees but tend to generalize better.
- `min_child_weight`: the smallest number of rows a leaf may hold. Larger values stop the tree from fitting small, noisy groups.
- `subsample`: the share of rows each tree sees. Below 1 it adds randomness that can reduce overfitting.
- `colsample_bytree`: the share of features each tree sees. Below 1 it forces the trees to use different features.
- `reg_alpha`, `reg_lambda`: penalties on the leaf values, like Lasso and Ridge penalties.

*Final settings.*

| **Parameter** | **Default** | **pooled** | **pooled+id+norm** |
|----|----|----|----|
| max_depth | 6 | 6 | 4 |
| learning_rate | 0.3 | 0.05 | 0.05 |
| min_child_weight | 1 | 500 | 1 |
| subsample | 1 | 1 | 1 |
| colsample_bytree | 1 | 1 | 0.5 |
| reg_alpha | 0 | 0 | 0 |
| reg_lambda | 1 | 1 | 1 |

![Sensitivity](model_xgb/tuning_sensitivity_multiseed.png)

**What matters.**

- **Learning rate** is the most important choice. Rates of 0.05 or less give the same result. At 0.1 and 0.2 the inner R² falls by 0.006 to 0.018. A rate of 0.05 was kept because 0.01 needs five to six times as many trees for no gain.
- **Depth** matters for the normalized set-up. Depth 4 is best there. Depth 8 loses 0.027 and depth 10 loses 0.046. In the pooled set-up depth 6 is best, and depths 3 to 10 lie within 0.010.
- **Leaf size** matters for the pooled set-up. A minimum of 500 rows per leaf is 0.007 better than the default of 1.
- **Row sampling, feature sampling and the two penalties** make little difference. Most values lie within the noise band, so the defaults were kept. The one exception is feature sampling of 0.5 in the normalized set-up.

The single-seed search had picked row sampling of 0.7, feature sampling of 0.3 and a small L1 penalty. The three-seed check showed that these gains were within noise.

The final pooled model uses all rows and all features, so it is deterministic. Its seed standard deviation is therefore measured at the single-seed search point (0.003). This is used as the noise floor.

**Tuning on one fold and one horizon** keeps the cost down. It assumes the best settings are similar in other folds and horizons. The flat sensitivity curves suggest this is reasonable.

## 10. Significance tests with confidence intervals

The linear report lists "no confidence intervals" as a limitation. This section adds them for the main comparisons:

- XGBoost (pooled) against `ridge_pool` (pooled).
- An equal-weight average of the two (`avg` = 0.5 × XGBoost + 0.5 × `ridge_pool`) against `ridge_pool`.

The other XGBoost set-ups against pooled `ridge_pool` are reported as secondary results.

**Method.**

1. Both models are scored on the rows that both predict.
2. For each row the loss difference is computed, using squared error and QLIKE.
3. Differences are averaged within each asset and day, then across assets. This gives one number per trading day over the four validation months.
4. The test asks whether the mean daily difference is zero (Diebold-Mariano). The daily series is autocorrelated, so the variance uses a Bartlett kernel with a bandwidth of 20% of the sample (fixed-b inference). Critical values come from 20,000 simulations at the actual sample size.
5. The 95% confidence interval is also divided by the baseline's mean daily loss. This puts it in R² units, so it reads as a range for the R² difference.

**Why this method.** The usual Newey-West version rejected a true null about 13% of the time in simulations with realistic autocorrelation. The fixed-b version rejected it 5.4% of the time. Its 95% intervals covered the true value 94.8% of the time.

**Status.** The code (`Analysis /xgb_compare.py`) is finished and was tested on a dummy linear file. It is waiting for the per-row linear predictions (`model_linear/val_predictions_linear.parquet`, with columns idx, fold, pipeline, H, model, y_pred). When the file arrives, section 3 of `xgb_model.ipynb` produces the tests and the `avg` results with no code changes.

**Results.** *Pending the per-row linear predictions.*

## 11. Feature importance

Two measures are reported.

- **Gain share** is the share of the loss reduction from splits on each feature, taken from the fitted trees.
- **Permutation importance** is the drop in validation R² when one feature, or a whole block, is shuffled.

Both are diagnostics only. Nothing was chosen with them.

*R² drop when a whole block is shuffled (H = 5 / 15 / 30).*

| **Block** | **pooled** | **pooled+id+norm** |
|----|----|----|
| price | 0.533 / 1.546 / 2.546 | 0.168 / 0.392 / 0.597 |
| quote | 0.022 / 0.079 / 0.087 | 0.023 / 0.057 / 0.076 |
| daily | 0.011 / 0.039 / 0.086 | 0.002 / 0.011 / 0.021 |
| calendar | 0.014 / 0.033 / 0.038 | 0.013 / 0.032 / 0.039 |
| cross | 0.004 / 0.017 / 0.026 | 0.017 / 0.047 / 0.075 |
| activity | 0.005 / 0.005 / 0.006 | 0.014 / 0.018 / 0.020 |
| asset_id | n/a | 0.057 / 0.034 / 0.022 |
| orderflow | 0.001 / 0.002 / 0.004 | 0.000 / 0.001 / 0.002 |
| liquidity | 0.001 / 0.001 / 0.002 | 0.000 / 0.000 / 0.000 |

![Block importance](model_xgb/block_importance.png)

The price block (past realized volatility and returns) dominates. A drop above 1 means the forecast becomes worse than the baseline when the block is shuffled. Price features take 85% to 89% of the gain in the pooled model. Quote data is a clear second, in line with the linear report's finding that quotes add a small but real amount at H = 15 and H = 30. Order flow and liquidity add almost nothing.

## 12. Limitations and next steps

- **Test set.** All numbers are validation results. July is untouched.
- **Significance tests and `avg`.** Pending the per-row linear predictions. The code is ready.
- **One seed** in the main run. Differences below about 0.003 should not be read as real.
- **Tuning** used one fold and one horizon. per_asset was not tuned on its own. A per-asset tuning would probably narrow its gap, but too little data per asset is the main problem.
- **Feature sets.** XGBoost uses all 285 features and `ridge_pool` uses the Lasso selection. An exact match would need the per-fold selected lists.
- **Cross-asset features in the leave-one-asset-out test** are not rebuilt without the left-out asset. This is the same as in the linear report.

## Appendix. Runtime and files

*Runtime on one laptop (all cores).*

| **Step** | **Time** |
|----|----|
| Single-seed search (both set-ups) | about 20 min |
| Three-seed check | about 47 min |
| Main run (4 set-ups × 3 horizons × 4 folds) | about 14 min |
| Feature importance | about 5 min |
| Classification | about 8 min |
| Leave-one-asset-out (raw and normalized, 3 horizons) | about 80 min |

*Files.* Code is in `Analysis /xgb_model.ipynb` with helpers in `Analysis /xgb_lib.py`, `xgb_compare.py` and `xgb_step4.py`. Settings are in `xgb_params.json`. Outputs are in `model_xgb/` and follow the file names in `model_linear/`.
