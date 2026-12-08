# XGBoost

This section adds a gradient-boosted tree model (XGBoost) to the linear study.
It uses the same data, features, folds, row masks, target and baseline as the linear models.
The main comparison is with Ridge on selected features in the pooled set-up (`ridge_pool`), the model the linear report uses in all later sections.
The other five linear models are secondary.
All numbers are validation results on March to June 2021. July has not been touched.

## 1. Summary

- On R² vs baseline, pooled XGBoost and pooled Ridge are close. XGBoost is 0.003 ahead at H = 5 and 0.008 behind at H = 15 and H = 30.
- XGBoost is better at the top-decile task. Ranking by its regression forecast gives an average precision of 0.50 / 0.59 / 0.60, against 0.47 / 0.58 / 0.58 for the linear regression forecast. A day-level bootstrap puts the gain at +0.021 / +0.018 / +0.017, and all three 95% intervals exclude zero.
- Normalization hurts XGBoost much less than it hurts the linear models. In the normalized set-up XGBoost leads Ridge at every horizon.
- XGBoost gains where the linear model gains most: the first half hour and volatile markets. It loses ground in calm markets and in the early afternoon.
- XGBoost trained on one asset at a time is weak. It needs the pooled data.
- With Holm correction within each horizon, no pooled XGBoost vs `ridge_pool` difference is significant on squared error. In the normalized set-up XGBoost's lead is significant at H = 15 (+0.011, 95% CI +0.006 to +0.015). (Provisional, section 10.)
- The equal-weight average of XGBoost and `ridge_pool` beats `ridge_pool` in every pooled and normalized cell. In the pooled set-up the gains are +0.007 / +0.008 / +0.013, and all three intervals exclude zero. (Provisional, section 10.)
- No single feature block is significant for XGBoost once the others are present. Dropping the price block costs XGBoost 0.006 and Ridge 0.022.
- XGBoost's advantage does not come from a few pairwise interactions. Twenty SHAP-chosen product terms close only 12% of the normalized gap.
- Sections 10 and 12 to 16 use a refit of `ridge_pool` with her code and are PROVISIONAL until they are rerun on her per-row predictions.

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
| `avg` = 0.5 × XGBoost + 0.5 × `ridge_pool` (PROVISIONAL) | 0.458 / 0.409 / 0.411 | 0.466 / 0.435 / 0.466 | 0.466 / 0.436 / 0.466 | 0.460 / 0.424 / 0.447 |

*The `avg` row uses the provisional `ridge_pool` refit (section 10).*

![XGBoost vs linear](model_xgb/xgb_vs_linear.png)

**Pooled.** XGBoost and Ridge are close. At H = 5 XGBoost is 0.003 ahead, which is the size of the seed noise. At H = 15 and H = 30 it is 0.008 behind. At H = 15 the day-level test puts this gap's 95% interval at −0.025 to +0.007 (provisional, section 10), so it is not significant. Most of the uncertainty comes from variation between days, which is much larger than the seed noise.

**The average.** The equal-weight average of XGBoost and `ridge_pool` beats both models in every pooled set-up. In the pooled set-up it gains 0.007 / 0.008 / 0.013 over `ridge_pool`. These gains are tested in section 10 (provisional).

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

**A possible mechanism.** In the normalized set-up two kinds of input are left unstandardized: the asset identifiers and the market-wide `mkt_*` features. The `mkt_*` features describe the level of the whole market, not the level of each asset. Our hypothesis is that trees combine the two. An asset × market interaction lets the model rebuild each asset's own level, for example "this asset when market volatility is high". A linear model can only approximate this with a fixed offset per asset.

The permutation results (section 11) are consistent with this. After normalization, shuffling the asset identifiers costs 0.057 / 0.034 / 0.022 in R², and the cross-asset block, which holds the `mkt_*` features, grows from 0.004 / 0.017 / 0.026 to 0.017 / 0.047 / 0.075. Importance alone cannot show that the two act together. The SHAP interaction analysis (section 15) tested this directly. Asset-ID × `mkt_*` pairs do not rank highly. The market level enters mainly through interactions with each asset's own standardized volatility. Section 14 also shows that XGBoost keeps much more of the information in the standardized price features than Ridge does (42% of its attribution against 19%).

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

This fits section 5. The top decile is mostly made of volatile periods, which is where XGBoost does better. Section 12 shows that the gain over the linear regression forecast is significant at every horizon.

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

For Ridge, the left-out result is about what a model trained on that asset alone achieves. For XGBoost, a model that has never seen the asset matches the single-asset model at H = 5 (0.439 against 0.444) and beats it at H = 15 (0.388 against 0.348) and H = 30 (0.412 against 0.331). This is strong evidence that XGBoost needs pooling.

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

**Status: PROVISIONAL.** Her per-row predictions have not arrived. The results below use `ridge_pool` refit with her own code (`Analysis /linear_repro.py`, run by `Analysis /run_final_grid.py`). In 47 of the 48 fold scores the refit matches her published R² to within 1e-4, and in most of them to within 1e-7. The exception is per_asset at H = 30 in fold 1, which is off by 0.001. When her file arrives, the same code reruns the grid with no changes.

Each set-up is compared with `ridge_pool` in the same set-up. Both models are scored on exactly the same rows in every cell. The Holm correction is applied within each horizon, over the 8 tests at that horizon (4 set-ups × 2 comparisons), separately for each loss. The intervals are 95% intervals and are not adjusted for multiple testing.

*Squared error, PROVISIONAL. Difference in R² vs baseline (XGBoost − `ridge_pool`), with 95% CI and Holm-adjusted p.*

| **Set-up** | **H = 5** | **H = 15** | **H = 30** |
|----|----|----|----|
| per_asset | −0.014 (−0.018 to −0.010), p < 0.001 | −0.043 (−0.055 to −0.030), p < 0.001 | −0.085 (−0.102 to −0.065), p < 0.001 |
| pooled | +0.003 (0.000 to +0.005), p = 0.106 | −0.008 (−0.025 to +0.007), p = 0.565 | −0.007 (−0.027 to +0.010), p = 0.638 |
| pooled+id | +0.002 (−0.001 to +0.004), p = 0.258 | −0.007 (−0.018 to +0.004), p = 0.565 | −0.008 (−0.031 to +0.014), p = 0.638 |
| pooled+id+norm | +0.005 (+0.001 to +0.010), p = 0.098 | +0.011 (+0.006 to +0.015), p = 0.001 | +0.010 (+0.002 to +0.018), p = 0.114 |

*Squared error, PROVISIONAL. `avg` − `ridge_pool`, same layout.*

| **Set-up** | **H = 5** | **H = 15** | **H = 30** |
|----|----|----|----|
| per_asset | −0.001 (−0.003 to +0.002), p = 0.682 | −0.005 (−0.012 to +0.003), p = 0.565 | −0.014 (−0.025 to −0.002), p = 0.114 |
| pooled | +0.007 (+0.005 to +0.008), p < 0.001 | +0.008 (+0.003 to +0.014), p = 0.032 | +0.013 (+0.004 to +0.020), p = 0.064 |
| pooled+id | +0.006 (+0.004 to +0.007), p < 0.001 | +0.009 (+0.004 to +0.013), p = 0.005 | +0.012 (+0.002 to +0.021), p = 0.114 |
| pooled+id+norm | +0.007 (+0.005 to +0.009), p < 0.001 | +0.016 (+0.014 to +0.018), p < 0.001 | +0.020 (+0.015 to +0.024), p < 0.001 |

*QLIKE, PROVISIONAL. Mean daily QLIKE of `ridge_pool` minus that of the other model. Positive means the other model is better.*

XGBoost − `ridge_pool`:

| **Set-up** | **H = 5** | **H = 15** | **H = 30** |
|----|----|----|----|
| per_asset | +0.017 (−0.009 to +0.043), p = 0.168 | −0.014 (−0.023 to −0.004), p = 0.057 | −0.016 (−0.019 to −0.012), p < 0.001 |
| pooled | +0.042 (+0.015 to +0.069), p = 0.027 | +0.004 (−0.001 to +0.009), p = 0.199 | +0.002 (−0.001 to +0.006), p = 0.554 |
| pooled+id | +0.031 (+0.009 to +0.053), p = 0.034 | +0.005 (+0.001 to +0.009), p = 0.064 | +0.003 (−0.001 to +0.006), p = 0.554 |
| pooled+id+norm | +0.020 (+0.002 to +0.037), p = 0.059 | +0.010 (+0.002 to +0.018), p = 0.064 | +0.007 (+0.001 to +0.013), p = 0.080 |

`avg` − `ridge_pool`:

| **Set-up** | **H = 5** | **H = 15** | **H = 30** |
|----|----|----|----|
| per_asset | +0.028 (+0.016 to +0.040), p = 0.001 | +0.001 (−0.003 to +0.005), p = 0.576 | −0.001 (−0.003 to +0.001), p = 0.554 |
| pooled | +0.039 (+0.025 to +0.054), p < 0.001 | +0.008 (+0.006 to +0.010), p < 0.001 | +0.005 (+0.004 to +0.007), p < 0.001 |
| pooled+id | +0.033 (+0.021 to +0.044), p < 0.001 | +0.008 (+0.007 to +0.010), p < 0.001 | +0.005 (+0.004 to +0.007), p < 0.001 |
| pooled+id+norm | +0.023 (+0.015 to +0.031), p < 0.001 | +0.010 (+0.006 to +0.014), p < 0.001 | +0.007 (+0.004 to +0.010), p < 0.001 |

**XGBoost against `ridge_pool`.** In the pooled set-ups no difference survives the Holm correction on squared error. At H = 5 the pooled interval just touches zero (0.000 to +0.005). In the normalized set-up XGBoost leads at every horizon, but only the H = 15 lead is significant after correction (+0.011, p = 0.001). per_asset XGBoost is significantly worse at every horizon. On QLIKE, pooled XGBoost is significantly better at H = 5 (p = 0.027) and not at H = 15 or H = 30.

**The average.** `avg` beats `ridge_pool` in all nine pooled, pooled+id and normalized cells. Every one of the nine intervals excludes zero. After Holm, squared error is significant in seven of them. The two exceptions are pooled and pooled+id at H = 30 (p = 0.064 and 0.114). QLIKE is significant in all nine. In the pooled set-up at H = 15, `avg` gains +0.008 (+0.003 to +0.014) and is better on 80% of days. `avg` also has a higher R² than the best linear model in all nine of these cells (section 3), but that comparison has not been tested. Per asset, the average does not help, and at H = 30 it is worse (−0.014, 95% CI −0.025 to −0.002, Holm p = 0.114).

**Why the average works.** When two forecasts have similar accuracy but make partly different errors, their average has a smaller error than either. That `avg` beats both models shows that this is the case here. This fits the earlier sections: the two models gain and lose in different segments (section 5), and they draw on the features differently (section 14).

Files: `model_xgb/dm_grid_PROVISIONAL.csv` (all tests), `dm_grid_daily_PROVISIONAL.csv` (daily differences), `val_summary_with_avg_PROVISIONAL.csv` and `val_metrics_by_fold_with_avg_PROVISIONAL.csv` (scores), `ridge_pool_refit_check.csv` (refit vs her results).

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

## 12. Is the classification gain real?

Section 6 shows that ranking by the XGBoost forecast finds the most volatile intervals better than ranking by `ridge_pool`. This section asks whether the gain could be luck.

**Method.** The validation days are resampled in blocks of five consecutive trading days, inside each month (moving-block bootstrap, 2,000 draws). Each draw recomputes average precision for both scorers in each month, and then the four-month mean. Resampling whole days keeps the dependence between assets on the same day. Resampling blocks of days keeps most of the dependence from one day to the next. The 95% interval is the middle 95% of the 2,000 differences.

*Average precision, XGBoost regression ranking against `ridge_pool` ranking (pooled, mean of 4 folds, 86 trading days).*

| **H** | **XGBoost** | **`ridge_pool`** | **Difference** | **95% CI** | **p** |
|----|----|----|----|----|----|
| 5 | 0.495 | 0.474 | +0.021 | +0.016 to +0.028 | < 0.001 |
| 15 | 0.593 | 0.575 | +0.018 | +0.006 to +0.025 | 0.001 |
| 30 | 0.599 | 0.582 | +0.017 | +0.005 to +0.026 | 0.011 |

The gain is real at every horizon. All three intervals exclude zero. It is largest and most certain at H = 5.

The `ridge_pool` predictions here come from refitting her model with her own code (`Analysis /linear_repro.py`). Its average precision matches her report to the fourth decimal, and its R² matches her results to 1e-7 in every fold and horizon. The table should still be rerun on her own export when it arrives.

## 13. Block ablation with significance tests

Each feature block is removed in turn and XGBoost is retrained from scratch at H = 15 (pooled, same settings, same early stopping, all 4 folds). The retrained model is compared with the full model on the same rows, using the day-level test of section 10. Eight blocks means eight tests, so the p-values are Holm-corrected.

*Change in R² vs baseline when a block is removed (H = 15, pooled). Negative means the block helps.*

| **Block removed** | **Features left** | **Change** | **95% CI** | **p (MSE)** | **Holm p** | **`ridge` change** |
|----|----|----|----|----|----|----|
| price | 178 | −0.006 | −0.017 to +0.004 | 0.20 | 1.00 | −0.022 |
| calendar | 274 | −0.002 | −0.006 to +0.002 | 0.23 | 1.00 | −0.004 |
| cross | 268 | 0.000 | −0.009 to +0.009 | 0.97 | 1.00 | −0.008 |
| quote | 233 | 0.000 | −0.007 to +0.007 | 0.96 | 1.00 | −0.006 |
| daily | 265 | +0.001 | −0.005 to +0.008 | 0.69 | 1.00 | −0.002 |
| orderflow | 252 | +0.003 | −0.000 to +0.005 | 0.06 | 0.46 | −0.001 |
| activity | 249 | +0.003 | −0.000 to +0.006 | 0.08 | 0.56 | −0.003 |
| liquidity | 276 | +0.003 | −0.002 to +0.009 | 0.20 | 1.00 | −0.000 |

*The `ridge` column is the linear report's own ablation (Ridge on all features of the subset), for reference. The CI is for the day-weighted change, as in section 10.*

No block is significant after the Holm correction, and none is significant before it at 5% on squared error. On QLIKE the price block is significant before the correction (p = 0.036) but not after it (Holm p = 0.29).

XGBoost depends less on any single block than Ridge does. Removing the price block costs Ridge 0.022 but XGBoost only 0.006. The trees rebuild most of what is lost from correlated features in other blocks, such as quote-based volatility and daily ranges.

This differs from the permutation results in section 11, where shuffling the price block destroys the forecast. The two measure different things. Shuffling asks how much the fitted model relies on a block. Retraining asks how much information the block adds that no other block has. For XGBoost the second is small for every block.

Removing order flow, activity or liquidity raises R² by about 0.003. This is not significant, and it is the size of the seed noise (0.003). There is no evidence that these blocks help XGBoost at H = 15.

## 14. SHAP attributions by block

SHAP splits each forecast into one contribution per feature. The contributions add up to the forecast minus an average forecast. Summing them within a block and averaging the absolute value over all validation rows shows how much each block moves the forecast.

- **XGBoost:** TreeSHAP (exact for trees).
- **`ridge_pool`:** linear SHAP, coefficient times the feature's distance from its training mean, on her preprocessed features.

Both are in units of the log target, so they can be compared directly. The cross block is split into the market-wide `mkt_*` features and the rest.

*Share of the total mean |block SHAP| (H = 15, all validation rows, 4 folds). XGBoost / `ridge_pool`.*

| **Block** | **pooled** | **pooled+id+norm** |
|----|----|----|
| price | 63% / 55% | 42% / 19% |
| quote | 13% / 9% | 14% / 10% |
| daily | 9% / 7% | 6% / 4% |
| cross: `mkt_*` | 6% / 9% | 17% / 21% |
| calendar | 5% / 9% | 7% / 14% |
| activity | 2% / 7% | 6% / 12% |
| orderflow | 2% / 3% | 1% / 3% |
| liquidity | 1% / 1% | 1% / 3% |
| cross: other | 1% / 0% | 0% / 6% |
| asset_id | n/a | 6% / 9% |

In the pooled set-up the two models use the blocks in a similar way. XGBoost leans a little more on price and quote volatility. Ridge spreads more weight over calendar, activity and market features.

Normalization separates them. Ridge's reliance on the price block falls from 55% to 19%, and it moves weight to market-wide features, calendar, activity and the asset dummies. XGBoost still takes 42% from the price block. The mean absolute price contribution is 0.171 for XGBoost and 0.094 for Ridge. Once the asset's own volatility is standardized, a straight line gets much less out of it. Trees still do.

Ridge uses the asset dummies more than XGBoost does (9% against 6%). The asset identity does not seem to be where XGBoost's advantage comes from. Section 15 looks at this more closely.

The two kinds of SHAP use slightly different reference points: tree structure for TreeSHAP, the training mean for linear SHAP. Correlated features can also share credit differently. The shares are a guide, not an exact decomposition.

## 15. SHAP interactions

SHAP interaction values split each feature's contribution further into a main effect and pairwise interaction effects. They were computed for XGBoost at H = 15 on 2,000 random validation rows per fold (8,000 in total). The strength of a pair is its mean absolute interaction effect.

**Interactions are spread out.** The top 20 pairs carry only 10% of the total pair strength in the pooled model and 9% in the normalized one.

**Pooled.** All of the top 20 pairs combine volatility measures of the same asset over different windows, for example `logrv_15` × `rv_30` and `rv_30` × `parkinson_15`. The trees combine short and long windows in a non-linear way.

**Normalized.** Six of the top 20 pairs combine one of the asset's standardized volatility features with the market's volatility level (`mkt_logrv_15`, `mkt_logrv_30`). Examples are `rv_since_open_z` × `mkt_logrv_15` (rank 4) and `gk_5_z` × `mkt_logrv_15` (rank 6). At block level, price × `mkt_*` is the strongest interaction between two different blocks (0.0135). It is six times the asset ID × `mkt_*` interaction (0.0022).

**The asset-ID hypothesis is not supported in its stated form.** The best single asset dummy × `mkt_*` pair ranks 91st (`id_UBS` × `mkt_logrv_15`). All 240 such pairs together carry 1.3% of the pair strength. If the 16 dummies are treated as one input, asset ID × `mkt_logrv_15` ranks 27th, and all asset ID pairs together carry 6.4%.

**What the data support instead.** The market level does enter through interactions, but with the asset's own standardized volatility, not with its identity. One reading is that the trees rebuild an asset's level from how far its volatility is from its own norm together with how volatile the market is. This is a description of the fitted model, not a proof of the mechanism.

## 16. Porting the interactions into `ridge_pool`

If XGBoost's advantage came from a few pairwise interactions, giving them to Ridge as product terms should close the gap.

**Method.** All choices use the inner split only.

1. In each fold, XGBoost is fitted on the inner-training days with early stopping on the inner-validation days.
2. SHAP interactions are computed on 2,000 inner-validation rows, and the 20 strongest pairs are taken.
3. The products of the 20 pairs are added to the features. `ridge_pool` is refit with her code: the same Lasso selection on the original features, with the 20 products always included and λ re-chosen on the inner split.

This was done in the pooled set-up as asked, and in the normalized set-up, where XGBoost leads.

*R² vs baseline at H = 15 (mean of 4 folds) and day-level tests.*

| | **pooled** | **pooled+id+norm** |
|----|----|----|
| `ridge_pool` | 0.426 | 0.408 |
| `ridge_pool` + 20 products | 0.428 | 0.409 |
| XGBoost | 0.418 | 0.419 |
| Gain from products (95% CI) | +0.002 (−0.001 to +0.004), p = 0.16 | +0.001 (0.000 to +0.003), p = 0.045 |
| XGBoost − `ridge_pool` (95% CI) | −0.008 (−0.025 to +0.007), p = 0.23 | +0.011 (+0.006 to +0.015), p < 0.001 |
| XGBoost − `ridge_pool` + products (95% CI) | −0.010 (−0.025 to +0.004), p = 0.13 | +0.010 (+0.006 to +0.013), p < 0.001 |
| Share of the gap closed | n/a (Ridge already ahead) | 12% |
| Top-decile AP: Ridge / Ridge + products / XGBoost | 0.575 / 0.576 / 0.593 | 0.568 / 0.567 / 0.592 |

**Normalized.** The products help Ridge a little, and the gain is just significant (p = 0.045). They close only 12% of the gap. XGBoost stays ahead by 0.010, and the gap is clearly significant. The products do not help with ranking the top decile. They add about 0.002 in each time-of-day and regime segment. That closes 6% of the gap at the open and 12% in volatile markets, where XGBoost's lead is largest.

**Pooled.** Ridge is already ahead of XGBoost on R², so there is no gap to close. The products add a non-significant 0.002. In the segments where XGBoost leads Ridge (the open, the last hour, volatile markets), they close 5% to 50% of a gap of 0.005 to 0.021. All of these gains are 0.003 or less.

**What this means.** XGBoost's advantage does not come from a few pairwise interactions that a linear model could copy. The interactions are not small in total. In a check on fold 1, the summed absolute pairwise effects were 1.1 to 1.4 times the summed absolute main effects. But they are spread thinly over thousands of pairs (section 15), and the trees also use thresholds and curvature that a product term cannot express. A linear model would need far more than 20 terms to copy this.

The XGBoost − `ridge_pool` rows also give the first real confidence intervals for the main comparison at H = 15. They use the refit `ridge_pool` (see section 12).

## 17. Limitations and next steps

- **Test set.** All numbers are validation results. July is untouched.
- **Refit `ridge_pool` (PROVISIONAL).** Sections 10 and 12 to 16, and the `avg` row of section 3, use `ridge_pool` refit with her code. In 47 of 48 fold scores it matches her published R² to within 1e-4. The exception is per_asset at H = 30 in fold 1, which is off by 0.001. All of these results should be rerun on her own per-row export when it arrives.
- **One seed** in the main run and in the ablation. Differences below about 0.003 should not be read as real. The day-level tests capture uncertainty over days, not over seeds.
- **Tuning** used one fold and one horizon. per_asset was not tuned on its own. A per-asset tuning would probably narrow its gap, but too little data per asset is the main problem.
- **Feature sets.** XGBoost uses all 285 features and `ridge_pool` uses the Lasso selection. An exact match would need the per-fold selected lists.
- **SHAP interactions** use 2,000 rows per fold. The pairs chosen in section 16 vary between folds: 62% of the pooled choices and 38% of the normalized ones recur in at least three of the four folds. Lower ranks are noisy.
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
| PR-AUC bootstrap (with `ridge_pool` refit, 3 horizons) | about 3 min |
| Block ablation (8 retrains × 4 folds) | about 7 min |
| SHAP by block | about 2 min |
| SHAP interactions | about 10 min |
| Porting pairs into `ridge_pool` | about 10 min |
| Section 10 grid (refit `ridge_pool`, 12 cells, DM tests) | about 16 min |

*Files.* Code is in `Analysis /xgb_model.ipynb` with helpers in `Analysis /xgb_lib.py`, `xgb_compare.py` and `xgb_step4.py`. Sections 12 to 16 are run by `Analysis /run_step6.py` with `xgb_step6.py`, and the section 10 grid by `Analysis /run_final_grid.py`; `linear_repro.py` is an unchanged copy of her linear fitting code. Settings are in `xgb_params.json`. Outputs are in `model_xgb/` and follow the file names in `model_linear/`.
