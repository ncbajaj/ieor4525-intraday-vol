# Two facts about the neural-network part

The four scripts are not in a `src/` folder in this repo. The copies are in `NN/NN_group_features/code/`. Its README says the originals live in `../src` on Xinhao's machine. All file and line references below are to `NN/NN_group_features/code/`. No existing file was changed. The only new script is `scratch/nn_zero_rv_team_pipeline.py`.

The code reads two things that are not in the repo or anywhere on this machine:
- `cache/features.parquet`, which holds the target `y{H}`, the baseline `base{H}` and forward RV `RV_f{H}`. It is built by a "stage 02" script that is also missing.
- The `out/` folder, which holds the metric CSVs and prediction parquets.

So the answers below come from reading the code. The row counts and the validation-month averages cannot be computed here.

---

## 1. Zero-volatility windows

### Short answer

- **There is an epsilon.** `common.py` sets `EPS = 1e-8` (line 13). The code comments say that a zero trailing RV makes the baseline "predict log(eps) = −18.4" (`common.py` lines 125–126 and 157–158), and log(1e-8) = −18.42. So the baseline is log(RV + 1e-8), and zero rows become −18.42, not −inf.
- **The target formula cannot be confirmed here.** `y{H}` is read ready-made from `cache/features.parquet` (`s12_nn.py` lines 221–225 and 238; `s15_group_reference.py` lines 89–91 and 100), and the stage-02 code that builds it is missing.
  - The scoring code could not work with −inf targets. `reg_metrics` would return an infinite SSE and R² = NaN (`common.py` lines 133–141), yet every reported R² is finite.
  - So zero-RV target rows are either finite (most likely log(0 + 1e-8) = −18.42, the same as the baseline) or were dropped in stage 02. Both are consistent with the code here.
- **No rows are dropped in the modelling or scoring code.** Training uses every row of the training window (`s12_nn.py` lines 270–276). Scoring uses every row of the evaluation month (`s12_nn.py` line 274 and lines 334–342; `s15_group_reference.py` lines 112 and 145–153). The only exclusion is inside QLIKE, which skips rows with RV = 0 (`common.py` lines 101–103).
- **The clip is applied after the log**, to log-volatility values:
  - `clip_forecast` is `np.clip(p, lo, hi)` on the log forecast (`common.py` lines 152–162).
  - The bounds are the 0.5% and 99.5% quantiles of the log target over the whole training window, `forecast_range(y[tr])` with `FLOOR_Q = 0.005` (`common.py` lines 165–170; `s12_nn.py` line 338; `s15_group_reference.py` line 147). They are recomputed for every fold and horizon.
- **What is clipped: the forecasts and the baseline. Not the target.**
  - Baseline: `base_f = clip_forecast(base, flo, fhi)` (`s12_nn.py` line 339; `s15_group_reference.py` line 148).
  - Forecasts: `p = clip_forecast(P[:, k], flo, fhi)` (`s12_nn.py` line 340; `s15_group_reference.py` line 150).
  - Target: `y[ev_idx]` is passed to `reg_metrics` unclipped (`s12_nn.py` line 341; `s15_group_reference.py` line 152).
  - The headline `R2_vs_base` uses the clipped baseline. `R2_vs_base_raw` uses the unclipped one (`common.py` lines 121–142).
- **Training rows and scored rows are not treated the same way.**
  - In training, the target is used unclipped. The MLP and Seq-CNN standardise it with the mean and sd of the fit rows and train on MSE (`s12_nn.py` lines 238 and 275–276, then `train` at line 148). Ridge and XGBoost also fit the raw target (`s15_group_reference.py` lines 100, 115–116 and 129–131). So any zero-RV rows at about −18.4 stay in the training loss as extreme values.
  - In scoring, the target is also unclipped, but the forecast and the baseline are clipped to the training 0.5–99.5% range. A zero-RV row in the evaluation month therefore has a target far below the clip floor. It adds the same large squared error to every model and to the baseline.
  - The clip is a post-processing step at scoring time only. It is never applied to training targets or to training-time predictions.

### How many rows

**In the NN pipeline: not computable here.** That needs `cache/features.parquet`.

The only number in the NN code is a comment: at H = 5, "0.134% of forward windows have exactly zero realized vol" (`common.py` lines 165–166). It is the reason the clip quantile is 0.5% and not 0.1%. Its months and its exact definition are not stated.

**Context from the team pipeline** (`features_ffill/features.parquet`, not the NN data):

| Months | H | Rows | Forward RV = 0 | Trailing RV = 0 |
|---|---|---|---|---|
| Mar–Jun (validation) | 5 | 549,815 | 12,152 (2.18%) | 12,196 (2.19%) |
| Mar–Jun (validation) | 15 | 535,565 | 851 (0.15%) | 852 (0.15%) |
| Mar–Jun (validation) | 30 | 514,190 | 39 (0.01%) | 39 (0.01%) |
| Jan–Feb | 5 | 186,437 | 2,420 (1.28%) | 2,425 (1.28%) |

Source: `scratch/nn_zero_rv_team_pipeline.py`.
- The "about 2% at H = 5" in the question matches the team pipeline, not the NN code's own 0.134%.
- In the team data, almost all zero windows are in TGP (21.6% of its H = 5 windows) and USX (12.0%).
- The NN pipeline rebuilt the data from the raw files with a different session and filling rule (team report, Section 11, "Comparability with the other sections"). That could explain its much lower zero share, but I can't check it without the NN cache.

### Mismatch with the team report

The team report's Section 11 paragraph "Comparability with the other sections" (`report_team/IEOR4500_Team_Report.tex` line 2562) says: "The target is the log of realised volatility without the constant ε, clipped as described above, and the baseline is clipped in the same way."

The code does not support this:
- The baseline uses ε = 1e-8. The target very likely uses the same ε, although that can't be confirmed from the code here.
- The target is not clipped. Only the forecasts and the baseline are.

`NN_report.tex` lines 41–45 say the same thing correctly: "Every forecast and the baseline are clipped". That line does not mention the target. A more accurate wording would be: "The target is log realised volatility with ε = 10⁻⁸ instead of 10⁻⁴. Forecasts and the baseline, but not the target, are clipped to the 0.5–99.5% range of the training targets."

---

## 2. Equal-weight averages on the validation months

**Cannot be computed.** The validation predictions for Ridge and XGBoost are never saved, so these averages would need a retraining run.

| Model | Validation (Mar–Jun) per-row predictions saved? | Source |
|---|---|---|
| MLP | Yes, by the code: every fold goes to `out/nn_predictions_gmlp.parquet`. The file is not in the repo or on this machine. | `s12_nn.py` lines 345–353 (rows for every `fname`), line 365 (written) |
| Seq-CNN | Same: `out/nn_predictions_cnn.parquet`, not available here. | `s12_nn.py` lines 345–353 and 365 |
| Ridge (285 features) | **No.** Predictions are kept only when `fname == "final"` (July). | `s15_group_reference.py` lines 154–157 and 167–168 |
| XGBoost (285 features) | **No.** Same `if fname == "final"` block. | `s15_group_reference.py` lines 154–157 |

- The single-model validation numbers (Ridge 0.270 / 0.405 / 0.467 and the others) come from per-fold metric CSVs. These are `out/group_ref_metrics.csv` and `out/nn_metrics_*.csv`, read in `s16_group_nn_report.py` lines 46–51 (`CV = M[M.fold != "final"]`). They are not built from row-level predictions, and those CSVs are also not in the repo.
- The July averages in Section 11 are built in `s16_group_nn_report.py` lines 84–125:
  - `nnp` keeps `fold == "final"` only (line 88).
  - Ridge and XGBoost come from `group_ref_predictions.parquet` (line 95).
  - The average is the plain row mean of the clipped forecasts. It is scored with `reg_metrics` against the clipped baseline (line 118) and is not clipped again.
  - The same recipe would apply to the validation months if the predictions existed.
- Even with Xinhao's `out/` folder, only **MLP + Seq-CNN** could be computed on the validation months. Ridge + MLP, Ridge + Seq-CNN, Ridge + MLP + Seq-CNN and the four-model average all need Ridge (and XGBoost) validation predictions. Getting those means rerunning `s15_group_reference.py` with the `if fname == "final"` condition removed, which is a retraining run, so it was not done.
- No single-model check could be run, for the same reason.

---

## Could not find

- `cache/features.parquet` for the NN pipeline, and the stage-02 script that builds `y{H}` and `base{H}`. Without them the exact target formula (ε = 1e-8 vs dropped rows) can't be confirmed, and the zero-RV row counts at H = 5, 15 and 30 can't be computed.
- The stage-03 code and `out/metrics_all.csv`, which `s12_nn.py` cites as the source of "folds, target, forecast floor and metrics".
- The `out/` folder: `nn_predictions_gmlp.parquet`, `nn_predictions_cnn.parquet`, `group_ref_predictions.parquet`, `group_ref_metrics.csv` and `nn_metrics_*.csv`.
- Ridge and XGBoost validation-month predictions. These were never saved by design (`s15_group_reference.py` line 154), so the validation-month averages cannot be built without retraining.
- The `src/` folder named in the question. Only the copies in `NN/NN_group_features/code/` exist in this repo.
