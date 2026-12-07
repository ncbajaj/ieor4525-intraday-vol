# IEOR 4525: Intraday volatility forecasting

We forecast realized volatility over the next H = 5, 15 and 30 minutes for 17 stocks, using minute data.
Every model is scored against a trailing-RV baseline, using R² vs baseline on four monthly validation folds (Mar to Jun 2021).

## Layout

| Path | What it is |
|---|---|
| `Analysis /eda and data preprocessing.ipynb` | Cleaning and forward-filling of the minute data |
| `Analysis /features.ipynb` | Feature construction (285 features) |
| `Analysis /model.ipynb` | Linear models (Lasso, OLS, Ridge), 4 pipelines, folds, scoring helpers |
| `Analysis /xgb_model.ipynb` | XGBoost: tuning, main run, comparison with ridge_pool, breakdowns, classification, LOAO |
| `Analysis /xgb_lib.py`, `xgb_compare.py`, `xgb_step4.py` | Helpers for the XGBoost notebook (Part A copies the helpers from `model.ipynb` verbatim) |
| `IEOR4500_Linear_Models_Report.docx` | Linear models report |
| `xgb_params.json` | Frozen XGBoost hyperparameters |
| `intraday_clean_ffill/` | Cleaned minute data, one CSV per asset |
| `features_ffill/` | Feature matrices (`features.parquet`, `features_norm.parquet`) |
| `model_linear/` | Linear model outputs |
| `model_xgb/` | XGBoost outputs (file names mirror `model_linear/`) |

## Setup

Large files (`*.parquet`, saved models `*.ubj`) are stored with Git LFS. Install it before cloning:

```
brew install git-lfs   # or see https://git-lfs.com
git lfs install
git clone <repo url>
```

Run the notebooks from inside `Analysis /`. They read data from the parent folder.

## Conventions

- Target: `log(RV_fwd_H + 1e-4)`. Baseline: `log(rv_H + 1e-4)`.
- Hyperparameters are chosen only on the inner split (the last 20% of each fold's training days). Validation months are never used for any choice. The test set is not touched (`RUN_TEST = False`).
- The main linear model is `ridge_pool` in the `pooled` pipeline.
