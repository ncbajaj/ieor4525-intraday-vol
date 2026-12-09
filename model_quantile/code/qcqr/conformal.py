"""CQR corrections and the three prediction variants."""

from math import ceil

import numpy as np
import pandas as pd

from .config import ALPHA, MONDRIAN_MIN_N
from .data import before_july

PREDICTION_COLUMNS = [
    "idx", "fold", "pipeline", "H", "model", "q10", "q50", "q90", "q10_cqr", "q90_cqr",
]


def correction(scores, alpha=ALPHA):
    """Use the exact conformal rank. A rank beyond the sample gives an unbounded band."""
    n = len(scores)
    if not 0 < alpha < 1 or not np.isfinite(scores).all():
        raise ValueError("Calibration needs finite scores and alpha strictly between 0 and 1")
    k = ceil((n + 1) * (1 - alpha))
    return np.inf if k > n else float(np.partition(scores, k - 1)[k - 1])


def calibrate(fold, predictions, model, pipeline, min_n=MONDRIAN_MIN_N):
    fold.check(fold.inner_val, fold.train)
    before_july(fold.timestamps[fold.val])
    y = fold.y[fold.inner_val] + fold.offset[fold.inner_val]
    inner = predictions.inner_val
    scores = np.maximum(inner[:, 0] - y, y - inner[:, 2])
    pooled_q = correction(scores)
    assets = fold.meta.asset.to_numpy()
    inner_assets = assets[fold.inner_val]
    val_assets = assets[fold.val]
    by_asset, records = {}, []
    for asset in np.union1d(inner_assets, val_assets):
        asset_scores = scores[inner_assets == asset]
        n_cal = len(asset_scores)
        fallback = n_cal < min_n
        q = pooled_q if fallback else correction(asset_scores)
        by_asset[asset] = q
        records.append(dict(asset=asset, n_cal=n_cal, fallback=fallback, q=q))
    asset_q = np.array([by_asset[asset] for asset in val_assets])

    parts = []
    for name, pred, q in (
        (model, predictions.split_val, pooled_q),
        (f"{model}_refit", predictions.refit_val, pooled_q),
        (f"{model}_mondrian", predictions.split_val, asset_q),
    ):
        parts.append(pd.DataFrame(dict(
            idx=fold.meta.index.to_numpy()[fold.val], fold=fold.name, pipeline=pipeline, H=fold.H,
            model=name, q10=pred[:, 0], q50=pred[:, 1], q90=pred[:, 2],
            q10_cqr=pred[:, 0] - q, q90_cqr=pred[:, 2] + q,
        )))
    return pd.concat(parts, ignore_index=True)[PREDICTION_COLUMNS], records
