"""
Stage 15 -- Reference Ridge and XGBoost on the group's 285 features, so the
networks are compared with linear models and trees on the SAME inputs.

Same preprocessing as the MLP (per-asset z-score of the features the group
marks as normalised, then global standardisation, training statistics only)
plus an asset one-hot.  Same folds, target, floor and metrics as stage 03.
Ridge alpha and the XGBoost stopping round are chosen on the inner
validation split (last 15% of trading dates of each training window); tree
depth / min-child-weight reuse the per-horizon values tuned in stage 03.

Memory: features stay in a float32 memmap (grp_io).  Ridge is solved from
normal equations accumulated over row blocks (exact, same as sklearn Ridge
with an unpenalised intercept); XGBoost reads row blocks through a DataIter
into a QuantileDMatrix, so no full-size copy of X is ever made.
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CACHE, FINAL, FOLDS, HORIZONS, OUT, clip_forecast,
                    forecast_range, reg_metrics)
from s12_nn import inner_split_dates
import grp_io

ALPHAS = (1.0, 10.0, 100.0, 1000.0, 10000.0)


def block(Z, onehot, codes, b):
    return np.hstack([np.asarray(Z[b]), onehot[codes[b]]])


def gram(Z, onehot, codes, idx, Y):
    """n, sum x, sum y, X'X, X'Y over rows idx, float64, in row blocks."""
    D = Z.shape[1] + onehot.shape[1]
    n, sx, sy = 0, np.zeros(D), np.zeros(Y.shape[1])
    XX, XY = np.zeros((D, D)), np.zeros((D, Y.shape[1]))
    for b in grp_io.row_blocks(idx):
        x = block(Z, onehot, codes, b).astype(np.float64)
        y = Y[b]
        n += len(b); sx += x.sum(0); sy += y.sum(0)
        XX += x.T @ x; XY += x.T @ y
    return n, sx, sy, XX, XY


def ridge_solve(g, alpha):
    n, sx, sy, XX, XY = g
    mx, my = sx / n, sy / n
    C = XX - n * np.outer(mx, mx)
    b = XY - n * np.outer(mx, my)
    W = np.linalg.solve(C + alpha * np.eye(len(C)), b)
    return W, my - mx @ W


def ridge_predict(Z, onehot, codes, idx, W, c):
    return np.concatenate([block(Z, onehot, codes, b).astype(np.float64) @ W + c
                           for b in grp_io.row_blocks(idx)])


class Blocks(xgb.DataIter):
    def __init__(self, Z, onehot, codes, idx, y):
        self.Z, self.oh, self.codes, self.idx, self.y = Z, onehot, codes, idx, y
        self.chunks = list(grp_io.row_blocks(idx, 131072))
        self.i = 0
        super().__init__()

    def next(self, input_data):
        if self.i == len(self.chunks):
            return 0
        b = self.chunks[self.i]
        input_data(data=block(self.Z, self.oh, self.codes, b),
                   label=self.y[b])
        self.i += 1
        return 1

    def reset(self):
        self.i = 0


def main():
    feats, norm_cols = grp_io.spec()
    cols = (["asset", "ts"] + [f"y{H}" for H in HORIZONS]
            + [f"base{H}" for H in HORIZONS] + [f"RV_f{H}" for H in HORIZONS])
    df = pd.read_parquet(CACHE / "features.parquet", columns=cols)
    df = df.sort_values(["asset", "ts"]).reset_index(drop=True)
    Xraw = grp_io.build_aligned(df[["asset", "ts"]])
    assets = sorted(df.asset.unique())
    codes = df.asset.map({a: i for i, a in enumerate(assets)}).to_numpy()
    nA = len(assets)
    onehot = np.eye(nA, dtype=np.float32)
    mon = df.ts.dt.month.to_numpy()
    dates = df.ts.dt.normalize().to_numpy()
    Y = df[[f"y{H}" for H in HORIZONS]].to_numpy(np.float64)
    xp = json.load(open(OUT / "xgb_params.json"))
    print(f"rows {len(df):,d}, group features {len(feats)} (+{nA} asset dummies)",
          flush=True)

    rows, preds, t0 = [], [], time.time()
    for fname, (lo, hi), ev_m in FOLDS + [FINAL]:
        tr = (mon >= lo) & (mon <= hi)
        ev = mon == ev_m
        fit, val = inner_split_dates(dates, tr)
        Z = grp_io.prep_fold(Xraw, norm_cols, codes, fit, nA,
                             path=CACHE / "group_Xz_ref.npy")
        fi, vi, ei = (np.flatnonzero(m) for m in (fit, val, ev))
        # Ridge, all horizons at once: alpha on inner validation, then refit
        # on the whole window (fit + val sums = training-window sums)
        gf, gv = gram(Z, onehot, codes, fi, Y), gram(Z, onehot, codes, vi, Y)
        gt = tuple(a + b for a, b in zip(gf, gv))
        errs = {}
        for a in ALPHAS:
            W, c = ridge_solve(gf, a)
            pv = ridge_predict(Z, onehot, codes, vi, W, c)
            errs[a] = ((Y[vi] - pv) ** 2).mean(0)
        W, c = None, None
        for k, H in enumerate(HORIZONS):
            ba = min(ALPHAS, key=lambda a: errs[a][k])
            W, c = ridge_solve(gt, ba)
            out = {"ridge": ridge_predict(Z, onehot, codes, ei, W, c)[:, k]}
            # XGBoost: early stopping on inner validation
            d, w = xp[str(H)]
            y = Y[:, k]
            dfit = xgb.QuantileDMatrix(Blocks(Z, onehot, codes, fi, y))
            dval = xgb.QuantileDMatrix(Blocks(Z, onehot, codes, vi, y), ref=dfit)
            bst = xgb.train(dict(objective="reg:squarederror", eta=0.08,
                                 max_depth=d, min_child_weight=w,
                                 subsample=0.8, colsample_bytree=0.6,
                                 tree_method="hist", nthread=8,
                                 eval_metric="rmse", seed=0),
                            dfit, num_boost_round=1500, evals=[(dval, "val")],
                            early_stopping_rounds=40, verbose_eval=False)
            del dfit, dval
            it = (0, bst.best_iteration + 1)
            out["xgb"] = np.concatenate([
                bst.inplace_predict(block(Z, onehot, codes, b),
                                    iteration_range=it)
                for b in grp_io.row_blocks(ei)])
            base = df[f"base{H}"].to_numpy(np.float64)
            rv = df[f"RV_f{H}"].to_numpy(np.float64)
            flo, fhi = forecast_range(y[tr])
            base_f = clip_forecast(base, flo, fhi)
            for name, p in out.items():
                p = clip_forecast(np.asarray(p, np.float64), flo, fhi)
                rows.append(dict(H=H, fold=fname, eval_month=ev_m, model=name,
                                 **reg_metrics(y[ei], p, base[ei], base_f[ei],
                                               rv[ei])))
                if fname == "final":
                    preds.append(pd.DataFrame(dict(
                        H=H, model=name, asset=df.asset.to_numpy()[ei],
                        ts=df.ts.to_numpy()[ei], pred=p.astype(np.float32))))
            r = [x for x in rows if x["fold"] == fname and x["H"] == H]
            print(f"{fname} H={H}: " + "  ".join(
                f"{x['model']} {x['R2_vs_base']:.3f}" for x in r)
                + f"  (alpha {ba:g}, trees {bst.best_iteration}, "
                  f"{time.time()-t0:.0f}s)", flush=True)
            del bst
        del Z
    (CACHE / "group_Xz_ref.npy").unlink(missing_ok=True)   # scratch file
    pd.DataFrame(rows).to_csv(OUT / "group_ref_metrics.csv", index=False)
    pd.concat(preds).to_parquet(OUT / "group_ref_predictions.parquet",
                                index=False)


if __name__ == "__main__":
    main()
