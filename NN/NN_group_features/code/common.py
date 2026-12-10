"""Shared definitions: folds, feature groups, metrics."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"
OUT = ROOT / "out"
FIGS = ROOT / "figs"
HORIZONS = (5, 15, 30)
EPS = 1e-8

# ----------------------------------------------------------------------
# Validation design (project brief, Table 1).  Months are 2021 calendar
# months.  August is excluded: only 6 of 17 assets have August data and the
# brief's design ends with a July test month.
# ----------------------------------------------------------------------
FOLDS = [
    ("fold1", (1, 2), 3),
    ("fold2", (1, 3), 4),
    ("fold3", (1, 4), 5),
    ("fold4", (1, 5), 6),
]
FINAL = ("final", (1, 6), 7)
INNER_HOLDOUT = 0.15   # last 15% of each training window, by time, for tuning


def month(df: pd.DataFrame) -> pd.Series:
    return df["ts"].dt.month


def split(df: pd.DataFrame, train_months: tuple[int, int], eval_month: int):
    """Row masks for one fold.

    The forward target of a training row never leaves that row's own trading
    session (stage 02 enforces this), so the last training target ends at the
    close of the final training day while evaluation starts at the next
    month's open.  The realised gap is therefore a full overnight, far more
    than the H minutes the brief requires.
    """
    m = month(df)
    lo, hi = train_months
    tr = (m >= lo) & (m <= hi)
    ev = m == eval_month
    return tr, ev


def inner_split(idx: np.ndarray, ts: pd.Series, frac: float = INNER_HOLDOUT):
    """Time-ordered split of a training window into fit / tuning parts."""
    order = np.argsort(ts.to_numpy()[idx], kind="stable")
    k = int(len(idx) * (1.0 - frac))
    return idx[order[:k]], idx[order[k:]]


# ----------------------------------------------------------------------
# Feature groups, used for the quote-value ablation
# ----------------------------------------------------------------------
PREFIX_GROUPS = {
    "price": ("ret_", "rv_", "logrv_", "absret_mean_", "hl_", "parkinson",
              "dist_high", "dist_low", "range_pos", "dn_share"),
    "activity": ("lvol", "lval", "ltick", "trade_size", "vol_tod_z",
                 "tick_tod_z"),
    "quote": ("spread", "log_spread", "d_spread", "mret_", "mrv_", "q_imb_",
              "lq_", "trade_quote_ratio", "trade_vs_mid", "eff_spread"),
    "calendar": ("min_since_open", "dow", "tod_", "is_open_30", "is_close_30"),
    "cross": ("x_",),
}


def group_of(col: str) -> str:
    for g, pref in PREFIX_GROUPS.items():
        if col.startswith(pref):
            return g
    return "other"


def feature_groups(features: list[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for c in features:
        out.setdefault(group_of(c), []).append(c)
    return out


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------
def qlike(rv_true: np.ndarray, y_pred_log: np.ndarray) -> float:
    """QLIKE loss on the variance scale.

    QLIKE(sigma2_hat; RV2) = RV2/sigma2_hat - log(RV2/sigma2_hat) - 1

    It is zero only at a perfect forecast, is minimised in expectation by the
    true conditional variance even when RV is a noisy proxy for it, and is
    strongly asymmetric: under-forecasting variance is penalised far more
    heavily than over-forecasting, which matches the loss profile of a risk
    manager.  Forecasts enter as sigma2_hat = exp(2 * y_pred_log) because the
    models target y = log(RV).
    """
    rv2 = rv_true.astype(np.float64) ** 2
    ok = rv2 > 0
    if ok.sum() == 0:
        return np.nan
    s2 = np.exp(2.0 * y_pred_log.astype(np.float64)[ok])
    r = rv2[ok] / s2
    return float(np.mean(r - np.log(r) - 1.0))


def rank_corr(y: np.ndarray, p: np.ndarray) -> float:
    """Spearman rank correlation: does the forecast order intervals correctly?"""
    if len(y) < 10:
        return np.nan
    return float(spearmanr(y, p).statistic)


def reg_metrics(y: np.ndarray, p: np.ndarray, base_raw: np.ndarray,
                base_floor: np.ndarray, rv_true: np.ndarray) -> dict:
    """Accuracy of forecast p against target y.

    Two baseline denominators are reported.  `R2_vs_base` uses the FLOORED
    historical-volatility forecast and is the headline number: the floor is a
    post-processing step applied identically to every forecast, so the
    benchmark must receive it too, and the baseline's own row is then zero by
    construction.  `R2_vs_base_raw` uses the literal baseline of the project
    brief, which occasionally predicts log(eps) = -18.4 when an illiquid name
    has not moved for H minutes; it is reported for completeness and is always
    the more flattering of the two.
    """
    y, p = np.asarray(y, np.float64), np.asarray(p, np.float64)
    base_raw = np.asarray(base_raw, np.float64)
    base_floor = np.asarray(base_floor, np.float64)
    e = y - p
    sse = float(e @ e)
    sseb_f = float((y - base_floor) @ (y - base_floor))
    sseb_r = float((y - base_raw) @ (y - base_raw))
    return {
        "n": int(len(y)),
        "MAE": float(np.abs(e).mean()),
        "RMSE": float(np.sqrt(sse / len(y))),
        "R2_vs_base": float(1.0 - sse / sseb_f) if sseb_f > 0 else np.nan,
        "R2_vs_base_raw": float(1.0 - sse / sseb_r) if sseb_r > 0 else np.nan,
        "R2_vs_mean": float(1.0 - sse / float(((y - y.mean()) ** 2).sum())),
        "QLIKE": qlike(rv_true, p),
        "Spearman": rank_corr(y, p),
    }


# ----------------------------------------------------------------------
# Forecast flooring
# ----------------------------------------------------------------------
def clip_forecast(p: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Winsorise a log-volatility forecast to a training-period range.

    Applied identically to every forecast, including the baseline.  It matters
    only for the historical-volatility baseline: when an asset's price is
    unchanged for H minutes the trailing RV is exactly zero, the baseline
    predicts log(eps) = -18.4, and the implied variance exp(2*(-18.4)) ~ 1e-16
    makes the QLIKE ratio RV^2/sigma2_hat diverge.  Flooring keeps QLIKE finite
    and comparable across models without giving any model an advantage.
    """
    return np.clip(p, lo, hi)


FLOOR_Q = 0.005   # 0.1% is too loose at H=5, where 0.134% of
                  # forward windows have exactly zero realized vol


def forecast_range(y_train: np.ndarray, q: float = FLOOR_Q) -> tuple[float, float]:
    return (float(np.quantile(y_train, q)), float(np.quantile(y_train, 1.0 - q)))
