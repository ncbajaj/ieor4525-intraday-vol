# Quantile forecasts and conformal calibration

## Methods

Linear quantile regression fits Lasso-selected features with an L1 penalty. XGBoost fits boosted trees for nonlinear quantiles. Both are machine learning models trained with the pinball loss at quantiles 0.1, 0.5, 0.9. The benchmark centers its band on log trailing realized volatility. Its endpoints use training-window residuals.

Conformalized quantile regression (CQR) is a model-agnostic calibration layer. Split adjusts the band from the inner-trained model. Refit applies the same adjustment after training on the full window. Mondrian estimates a correction by asset and uses the pooled correction when an asset has too few calibration rows. When the conformal rank exceeds the calibration sample size, the band is unbounded.

Conformal guarantees assume exchangeable observations. Intraday volatility is serially dependent and its distribution can shift across sessions or months. Inner-validation days are used for tuning and early stopping as well as CQR calibration. The specification allows this reuse, which can make coverage estimates slightly optimistic.

### Deviations from the specification

> Use sklearn.linear_model.QuantileRegressor(solver="highs") ... Fit on a random subsample of training rows (start at 150k) if the full set is too slow.

- **Subsampling.** The specification allows random subsampling when full fits are too slow. Its 150k starting point sets no lower bound. We use up to 50,000 rows for each fit and refit and up to 20,000 rows for alpha tuning. On the real pooled fold1/H=15 data with 86 selected features, one `highs` solve took 11 s at 10k rows and 61 s at 25k. Roughly quadratic scaling gives about 25 to 30 min per fit at 133k rows, with 18 fits per unit on the default alpha grid. One `highs-ipm` solve took 17 s at 25k rows and 37 s at 50k. We chose these row settings. Both caps are below the specification's 150k starting point. The specification does not endorse these exact settings.
- **Solver.** The specification calls for `solver="highs"`. We chose `solver="highs-ipm"`, the interior-point method in the same HiGHS library. The timings above motivated this choice. Both settings solve the same linear program. The specification does not explicitly allow changing the solver string, so this choice is a deviation.
- **XGBoost.** The default run leaves `xgb_params.json` unused and tunes a small grid over `max_depth`, `learning_rate` and `min_child_weight` with early stopping. XGBoost parameters were tuned independently within each fold's training window, not reused from Neil's settings. Grid tuning uses at most 400,000 inner-train rows. The optional `XGB_PARAMS_PATH` hook supplies a single candidate. Parameters outside the grid and the explicit quantile, evaluation, tree method, tree budget, seed and threading settings use XGBoost library defaults. XGBoost uses all eligible inner-train and train rows for its split fit and refit. LQR uses up to 50,000 sampled rows for each, including the full-window refit. Keep the different fitting sample sizes in mind when comparing the models.
- **Lasso-selected features.** Split variants use the inner-train selection (`sel_in`). Refit variants use the full-train selection (`sel`). This is stricter than the specification, which only mentions `sel`.
- **Benchmark endpoints.** The residual quantile offsets are clamped with `min(low, 0)` and `max(high, 0)` to keep the naive forecast inside the raw band.
- **Mondrian fallback.** Assets with `n < 50` calibration rows use the pooled correction.

## Validation results

Each row weights the available monthly folds equally. Coverage includes unbounded intervals. Mean CQR width and Winkler use finite intervals and show infinity when all intervals in the group are unbounded. Widths are in log units. Empty intervals contribute zero width and retain their miss penalties.

### H=5 minutes

| Pipeline | Model | Folds | Raw coverage | CQR coverage | Raw width | CQR width | Unbounded | Empty CQR rate | CQR Winkler | Median MAE | Median R² vs naive |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pooled | bench | 4 | 0.792 | 0.797 | 1.414 | 1.436 | 0 | 0.000 | 2.702 | 0.510 | 0.000 |
| pooled | bench_mondrian | 4 | 0.792 | 0.799 | 1.414 | 1.691 | 0 | 0.000 | 2.448 | 0.510 | 0.000 |
| pooled | bench_refit | 4 | 0.793 | 0.799 | 1.419 | 1.441 | 0 | 0.000 | 2.702 | 0.510 | 0.000 |
| pooled | lqr | 4 | 0.799 | 0.801 | 1.222 | 1.226 | 0 | 0.000 | 1.729 | 0.378 | 0.413 |
| pooled | lqr_mondrian | 4 | 0.799 | 0.801 | 1.222 | 1.235 | 0 | 0.000 | 1.728 | 0.378 | 0.413 |
| pooled | lqr_refit | 4 | 0.799 | 0.801 | 1.227 | 1.231 | 0 | 0.000 | 1.727 | 0.378 | 0.418 |
| pooled | xgb | 4 | 0.793 | 0.801 | 1.172 | 1.191 | 0 | 0.000 | 1.702 | 0.377 | 0.412 |
| pooled | xgb_mondrian | 4 | 0.793 | 0.802 | 1.172 | 1.197 | 0 | 0.000 | 1.701 | 0.377 | 0.412 |
| pooled | xgb_refit | 4 | 0.791 | 0.800 | 1.171 | 1.190 | 0 | 0.000 | 1.686 | 0.375 | 0.418 |

For bench (pooled, averaged over folds), CQR coverage moved closer to the 0.80 target (0.792 → 0.797), with mean width 1.414 → 1.436 log units.

For lqr (pooled, averaged over folds), CQR coverage stayed equally close to the 0.80 target (0.799 → 0.801), with mean width 1.222 → 1.226 log units.

For xgb (pooled, averaged over folds), CQR coverage moved closer to the 0.80 target (0.793 → 0.801), with mean width 1.172 → 1.191 log units.

### H=15 minutes

| Pipeline | Model | Folds | Raw coverage | CQR coverage | Raw width | CQR width | Unbounded | Empty CQR rate | CQR Winkler | Median MAE | Median R² vs naive |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pooled | bench | 4 | 0.795 | 0.795 | 0.889 | 0.890 | 0 | 0.000 | 1.465 | 0.300 | 0.000 |
| pooled | bench_mondrian | 4 | 0.795 | 0.795 | 0.889 | 0.919 | 0 | 0.000 | 1.400 | 0.300 | 0.000 |
| pooled | bench_refit | 4 | 0.795 | 0.795 | 0.889 | 0.891 | 0 | 0.000 | 1.465 | 0.300 | 0.000 |
| pooled | lqr | 4 | 0.797 | 0.799 | 0.699 | 0.703 | 0 | 0.000 | 1.063 | 0.227 | 0.415 |
| pooled | lqr_mondrian | 4 | 0.797 | 0.799 | 0.699 | 0.707 | 0 | 0.000 | 1.062 | 0.227 | 0.415 |
| pooled | lqr_refit | 4 | 0.801 | 0.803 | 0.705 | 0.709 | 0 | 0.000 | 1.059 | 0.226 | 0.419 |
| pooled | xgb | 4 | 0.785 | 0.796 | 0.683 | 0.701 | 0 | 0.000 | 1.072 | 0.229 | 0.399 |
| pooled | xgb_mondrian | 4 | 0.785 | 0.797 | 0.683 | 0.707 | 0 | 0.000 | 1.071 | 0.229 | 0.399 |
| pooled | xgb_refit | 4 | 0.783 | 0.795 | 0.674 | 0.692 | 0 | 0.000 | 1.059 | 0.226 | 0.411 |

For bench (pooled, averaged over folds), CQR coverage was unchanged at 0.795, with mean width 0.889 → 0.890 log units.

For lqr (pooled, averaged over folds), CQR coverage moved closer to the 0.80 target (0.797 → 0.799), with mean width 0.699 → 0.703 log units.

For xgb (pooled, averaged over folds), CQR coverage moved closer to the 0.80 target (0.785 → 0.796), with mean width 0.683 → 0.701 log units.

### H=30 minutes

| Pipeline | Model | Folds | Raw coverage | CQR coverage | Raw width | CQR width | Unbounded | Empty CQR rate | CQR Winkler | Median MAE | Median R² vs naive |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pooled | bench | 4 | 0.803 | 0.797 | 0.759 | 0.749 | 0 | 0.000 | 1.167 | 0.251 | 0.000 |
| pooled | bench_mondrian | 4 | 0.803 | 0.796 | 0.759 | 0.760 | 0 | 0.000 | 1.128 | 0.251 | 0.000 |
| pooled | bench_refit | 4 | 0.801 | 0.796 | 0.756 | 0.746 | 0 | 0.000 | 1.168 | 0.251 | 0.000 |
| pooled | lqr | 4 | 0.808 | 0.806 | 0.588 | 0.585 | 0 | 0.000 | 0.853 | 0.184 | 0.439 |
| pooled | lqr_mondrian | 4 | 0.808 | 0.806 | 0.588 | 0.586 | 0 | 0.000 | 0.852 | 0.184 | 0.439 |
| pooled | lqr_refit | 4 | 0.807 | 0.803 | 0.579 | 0.576 | 0 | 0.000 | 0.847 | 0.182 | 0.452 |
| pooled | xgb | 4 | 0.775 | 0.796 | 0.554 | 0.582 | 0 | 0.000 | 0.876 | 0.186 | 0.421 |
| pooled | xgb_mondrian | 4 | 0.775 | 0.796 | 0.554 | 0.587 | 0 | 0.000 | 0.874 | 0.186 | 0.421 |
| pooled | xgb_refit | 4 | 0.769 | 0.791 | 0.536 | 0.564 | 0 | 0.000 | 0.860 | 0.183 | 0.443 |

For bench (pooled, averaged over folds), CQR coverage stayed equally close to the 0.80 target (0.803 → 0.797), with mean width 0.759 → 0.749 log units.

For lqr (pooled, averaged over folds), CQR coverage moved closer to the 0.80 target (0.808 → 0.806), with mean width 0.588 → 0.585 log units.

For xgb (pooled, averaged over folds), CQR coverage moved closer to the 0.80 target (0.775 → 0.796), with mean width 0.554 → 0.582 log units.

## Benchmark at matched coverage

Compare raw and CQR bands on shared folds. Interpolate widths at the common coverage closest to the nominal target within the observed ranges. NA marks an unavailable match or ratio. The coverage gap is model minus benchmark for the CQR bands. This diagnostic leaves the forecasts and calibration unchanged.

### H=5 minutes

| Pipeline | Model | Paired folds | CQR coverage gap vs benchmark | Matched coverage | Model / benchmark width |
| --- | --- | --- | --- | --- | --- |
| pooled | lqr | 4 | +0.004 | NA | NA |
| pooled | xgb | 4 | +0.004 | 0.797 | 0.824 |

xgb (pooled) was better than the benchmark on width at 0.797 coverage (ratio 0.824). The CQR coverage gap for xgb (pooled) was +0.004.

### H=15 minutes

| Pipeline | Model | Paired folds | CQR coverage gap vs benchmark | Matched coverage | Model / benchmark width |
| --- | --- | --- | --- | --- | --- |
| pooled | lqr | 4 | +0.004 | NA | NA |
| pooled | xgb | 4 | +0.001 | 0.795 | 0.786 |

xgb (pooled) was better than the benchmark on width at 0.795 coverage (ratio 0.786). The CQR coverage gap for xgb (pooled) was +0.001.

### H=30 minutes

| Pipeline | Model | Paired folds | CQR coverage gap vs benchmark | Matched coverage | Model / benchmark width |
| --- | --- | --- | --- | --- | --- |
| pooled | lqr | 4 | +0.008 | NA | NA |
| pooled | xgb | 4 | -0.002 | NA | NA |

The scored bands did not yield a defined width ratio at common coverage. The CQR coverage gap for lqr (pooled) was +0.008.

## Quantile hits and pinball loss

Hits and median pinball loss use all rows. CQR tail pinball loss uses finite intervals.

### H=5 minutes

| Pipeline | Model | Band | Hit 0.1 | Pinball 0.1 | Hit 0.5 | Pinball 0.5 | Hit 0.9 | Pinball 0.9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pooled | bench | RAW | 0.104 | 0.134 | 0.510 | 0.255 | 0.896 | 0.136 |
| pooled | bench | CQR | 0.101 | 0.134 | 0.510 | 0.255 | 0.899 | 0.136 |
| pooled | lqr | RAW | 0.099 | 0.099 | 0.493 | 0.189 | 0.898 | 0.074 |
| pooled | lqr | CQR | 0.098 | 0.099 | 0.493 | 0.189 | 0.899 | 0.074 |
| pooled | xgb | RAW | 0.109 | 0.097 | 0.510 | 0.188 | 0.902 | 0.073 |
| pooled | xgb | CQR | 0.105 | 0.097 | 0.510 | 0.188 | 0.906 | 0.073 |

The closest hit rate to its nominal quantile was 0.899 at τ=0.9. The largest gap was bench (pooled, RAW) at τ=0.5, with a hit rate of 0.510.

### H=15 minutes

| Pipeline | Model | Band | Hit 0.1 | Pinball 0.1 | Hit 0.5 | Pinball 0.5 | Hit 0.9 | Pinball 0.9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pooled | bench | RAW | 0.103 | 0.071 | 0.550 | 0.150 | 0.897 | 0.075 |
| pooled | bench | CQR | 0.102 | 0.071 | 0.550 | 0.150 | 0.898 | 0.075 |
| pooled | lqr | RAW | 0.103 | 0.056 | 0.493 | 0.113 | 0.900 | 0.051 |
| pooled | lqr | CQR | 0.102 | 0.056 | 0.493 | 0.113 | 0.902 | 0.051 |
| pooled | xgb | RAW | 0.120 | 0.057 | 0.523 | 0.114 | 0.904 | 0.051 |
| pooled | xgb | CQR | 0.114 | 0.056 | 0.523 | 0.114 | 0.910 | 0.051 |

The closest hit rate to its nominal quantile was 0.900 at τ=0.9. The largest gap was bench (pooled, RAW) at τ=0.5, with a hit rate of 0.550.

### H=30 minutes

| Pipeline | Model | Band | Hit 0.1 | Pinball 0.1 | Hit 0.5 | Pinball 0.5 | Hit 0.9 | Pinball 0.9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pooled | bench | RAW | 0.099 | 0.056 | 0.608 | 0.126 | 0.902 | 0.061 |
| pooled | bench | CQR | 0.102 | 0.056 | 0.608 | 0.126 | 0.899 | 0.061 |
| pooled | lqr | RAW | 0.097 | 0.041 | 0.499 | 0.092 | 0.905 | 0.044 |
| pooled | lqr | CQR | 0.100 | 0.042 | 0.499 | 0.092 | 0.905 | 0.044 |
| pooled | xgb | RAW | 0.129 | 0.043 | 0.535 | 0.093 | 0.905 | 0.044 |
| pooled | xgb | CQR | 0.118 | 0.043 | 0.535 | 0.093 | 0.914 | 0.044 |

The closest hit rate to its nominal quantile was 0.100 at τ=0.1. The largest gap was bench (pooled, RAW) at τ=0.5, with a hit rate of 0.608.

## Primary split breakdowns for pooled H=15

Each cell reads from raw to CQR. Breakdowns weight observations equally.

### Asset

| Asset | lqr coverage | lqr width | xgb coverage | xgb width | bench coverage | bench width |
| --- | --- | --- | --- | --- | --- | --- |
| ABR | 0.818 → 0.820 (n=32336) | 0.728 → 0.732 | 0.792 → 0.803 (n=32336) | 0.692 → 0.710 | 0.784 → 0.784 (n=32336) | 0.889 → 0.890 |
| AMZN | 0.795 → 0.798 (n=32336) | 0.613 → 0.618 | 0.782 → 0.794 (n=32336) | 0.599 → 0.617 | 0.852 → 0.853 (n=32336) | 0.889 → 0.890 |
| ASML | 0.799 → 0.802 (n=32336) | 0.702 → 0.707 | 0.790 → 0.801 (n=32336) | 0.684 → 0.703 | 0.793 → 0.793 (n=32336) | 0.889 → 0.890 |
| BA | 0.805 → 0.807 (n=31584) | 0.600 → 0.604 | 0.799 → 0.811 (n=31584) | 0.595 → 0.614 | 0.852 → 0.852 (n=31584) | 0.889 → 0.890 |
| COIN | 0.722 → 0.723 (n=20445) | 0.677 → 0.678 | 0.708 → 0.720 (n=20445) | 0.680 → 0.698 | 0.735 → 0.741 (n=20445) | 0.884 → 0.896 |
| GS | 0.811 → 0.815 (n=31584) | 0.634 → 0.638 | 0.796 → 0.808 (n=31584) | 0.603 → 0.621 | 0.838 → 0.838 (n=31584) | 0.889 → 0.890 |
| NET | 0.805 → 0.807 (n=32336) | 0.655 → 0.660 | 0.794 → 0.806 (n=32336) | 0.645 → 0.663 | 0.817 → 0.817 (n=32336) | 0.889 → 0.890 |
| NFLX | 0.805 → 0.809 (n=32336) | 0.630 → 0.635 | 0.792 → 0.804 (n=32336) | 0.610 → 0.629 | 0.843 → 0.842 (n=32336) | 0.889 → 0.890 |
| NIO | 0.802 → 0.805 (n=32336) | 0.592 → 0.597 | 0.801 → 0.814 (n=32336) | 0.594 → 0.612 | 0.872 → 0.873 (n=32336) | 0.889 → 0.890 |
| NKE | 0.799 → 0.802 (n=32336) | 0.626 → 0.630 | 0.769 → 0.783 (n=32336) | 0.596 → 0.614 | 0.827 → 0.828 (n=32336) | 0.889 → 0.890 |
| NVDA | 0.801 → 0.805 (n=32336) | 0.606 → 0.611 | 0.802 → 0.814 (n=32336) | 0.600 → 0.618 | 0.861 → 0.860 (n=32336) | 0.889 → 0.890 |
| TGP | 0.736 → 0.737 (n=32336) | 1.182 → 1.186 | 0.725 → 0.733 (n=32336) | 1.151 → 1.169 | 0.495 → 0.496 (n=32336) | 0.889 → 0.890 |
| TSLA | 0.792 → 0.796 (n=32336) | 0.598 → 0.602 | 0.798 → 0.811 (n=32336) | 0.618 → 0.636 | 0.859 → 0.860 (n=32336) | 0.889 → 0.890 |
| UAL | 0.790 → 0.794 (n=31584) | 0.598 → 0.602 | 0.799 → 0.812 (n=31584) | 0.607 → 0.625 | 0.845 → 0.845 (n=31584) | 0.889 → 0.890 |
| UBS | 0.835 → 0.837 (n=32336) | 0.658 → 0.662 | 0.779 → 0.791 (n=32336) | 0.588 → 0.606 | 0.844 → 0.844 (n=32336) | 0.889 → 0.890 |
| USX | 0.783 → 0.784 (n=32336) | 1.079 → 1.083 | 0.785 → 0.791 (n=32336) | 1.084 → 1.102 | 0.574 → 0.574 (n=32336) | 0.889 → 0.890 |
| ZNGA | 0.821 → 0.823 (n=32336) | 0.697 → 0.701 | 0.805 → 0.816 (n=32336) | 0.665 → 0.684 | 0.804 → 0.804 (n=32336) | 0.889 → 0.890 |

For xgb in NKE at H=15, CQR coverage moved closer to the 0.80 target (0.769 → 0.783), with mean width 0.596 → 0.614 log units.

### Time of day

| Time of day | lqr coverage | lqr width | xgb coverage | xgb width | bench coverage | bench width |
| --- | --- | --- | --- | --- | --- | --- |
| 09:30-10:00 | 0.814 → 0.817 (n=42720) | 0.731 → 0.735 | 0.800 → 0.812 (n=42720) | 0.683 → 0.701 | 0.740 → 0.742 (n=42720) | 0.889 → 0.890 |
| 10:00-11:30 | 0.801 → 0.804 (n=128160) | 0.667 → 0.672 | 0.791 → 0.803 (n=128160) | 0.660 → 0.678 | 0.819 → 0.819 (n=128160) | 0.889 → 0.890 |
| 11:30-14:00 | 0.795 → 0.798 (n=213635) | 0.713 → 0.717 | 0.784 → 0.795 (n=213635) | 0.700 → 0.718 | 0.793 → 0.794 (n=213635) | 0.889 → 0.890 |
| 14:00-15:00 | 0.784 → 0.787 (n=85500) | 0.701 → 0.706 | 0.768 → 0.780 (n=85500) | 0.688 → 0.706 | 0.789 → 0.789 (n=85500) | 0.889 → 0.890 |
| 15:00-16:00 | 0.800 → 0.802 (n=65550) | 0.696 → 0.700 | 0.787 → 0.798 (n=65550) | 0.670 → 0.689 | 0.796 → 0.796 (n=65550) | 0.889 → 0.890 |

For xgb in 14:00-15:00 at H=15, CQR coverage moved closer to the 0.80 target (0.768 → 0.780), with mean width 0.688 → 0.706 log units.

### Volatility regime

| Volatility regime | lqr coverage | lqr width | xgb coverage | xgb width | bench coverage | bench width |
| --- | --- | --- | --- | --- | --- | --- |
| high vol | 0.805 → 0.812 (n=128838) | 0.684 → 0.694 | 0.796 → 0.811 (n=128838) | 0.664 → 0.686 | 0.800 → 0.801 (n=128838) | 0.892 → 0.892 |
| low vol | 0.792 → 0.791 (n=257070) | 0.716 → 0.715 | 0.774 → 0.783 (n=257070) | 0.693 → 0.709 | 0.783 → 0.784 (n=257070) | 0.887 → 0.889 |
| mid vol | 0.798 → 0.802 (n=149657) | 0.684 → 0.692 | 0.794 → 0.807 (n=149657) | 0.683 → 0.703 | 0.811 → 0.810 (n=149657) | 0.891 → 0.891 |

For xgb in low vol at H=15, CQR coverage moved closer to the 0.80 target (0.774 → 0.783), with mean width 0.693 → 0.709 log units.

### Liquidity group

| Liquidity group | lqr coverage | lqr width | xgb coverage | xgb width | bench coverage | bench width |
| --- | --- | --- | --- | --- | --- | --- |
| illiquid | 0.759 → 0.760 (n=64672) | 1.130 → 1.135 | 0.755 → 0.762 (n=64672) | 1.117 → 1.136 | 0.534 → 0.535 (n=64672) | 0.889 → 0.890 |
| rest | 0.802 → 0.805 (n=470893) | 0.640 → 0.644 | 0.789 → 0.801 (n=470893) | 0.624 → 0.642 | 0.831 → 0.831 (n=470893) | 0.889 → 0.890 |

For xgb in rest at H=15, CQR coverage moved closer to the 0.80 target (0.789 → 0.801), with mean width 0.624 → 0.642 log units.

### Liquidity across horizons

| H (min) | Liquidity group | lqr coverage | lqr width | xgb coverage | xgb width | bench coverage | bench width |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | illiquid | 0.777 → 0.778 (n=66392) | 2.934 → 2.939 | 0.766 → 0.773 (n=66392) | 2.748 → 2.767 | 0.483 → 0.488 (n=66392) | 1.414 → 1.435 |
| 5 | rest | 0.802 → 0.804 (n=483423) | 0.986 → 0.991 | 0.796 → 0.805 (n=483423) | 0.955 → 0.974 | 0.834 → 0.840 (n=483423) | 1.414 → 1.436 |
| 15 | illiquid | 0.759 → 0.760 (n=64672) | 1.130 → 1.135 | 0.755 → 0.762 (n=64672) | 1.117 → 1.136 | 0.534 → 0.535 (n=64672) | 0.889 → 0.890 |
| 15 | rest | 0.802 → 0.805 (n=470893) | 0.640 → 0.644 | 0.789 → 0.801 (n=470893) | 0.624 → 0.642 | 0.831 → 0.831 (n=470893) | 0.889 → 0.890 |
| 30 | illiquid | 0.782 → 0.781 (n=62092) | 0.923 → 0.921 | 0.723 → 0.737 (n=62092) | 0.829 → 0.858 | 0.568 → 0.561 (n=62092) | 0.760 → 0.748 |
| 30 | rest | 0.812 → 0.809 (n=452098) | 0.541 → 0.539 | 0.783 → 0.804 (n=452098) | 0.516 → 0.544 | 0.835 → 0.830 (n=452098) | 0.759 → 0.749 |

For xgb in illiquid at H=30, CQR coverage moved closer to the 0.80 target (0.723 → 0.737), with mean width 0.829 → 0.858 log units.

## CQR recommendation

Rank LQR and XGBoost variants by their mean absolute gap from 0.80 within each pipeline, horizon and model. Use fewer unbounded intervals and then smaller mean width to break exact ties in the ranking. This comparison is descriptive and uses the validation months.

| CQR variant | Mean absolute coverage gap | Mean width (log units) | Unbounded |
| --- | --- | --- | --- |
| Mondrian | 0.0027 | 0.8363 | 0 |
| split | 0.0027 | 0.8314 | 0 |
| refit | 0.0035 | 0.8271 | 0 |

The three CQR variants (Mondrian, split and refit) are effectively tied on coverage. The difference in mean coverage gaps is negligible (less than 0.001).

## Scope

HAR and EWMA are covered in the linear report §7.1. The July test was not run (RUN_TEST=False).
