"""Fairness check for static pooled+id+norm: retune only max_depth and min_child_weight on its inner split (fold1, H = 15),
with the same multi-seed rule as the main study (L.tune_multiseed: mean inner-val R2 over 3 seeds, tolerance = 2 x seed sd
from 5 fits at the start, ties broken toward XGBoost's default). Other settings stay at the frozen rollz values; the learning
rate is held at 0.05. Features: her group_scale() with inner-train statistics applied to inner-validation rows."""
import os, sys, json, time, numpy as np, pandas as pd, xgboost as xgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xgb_lib as L, her_static_norm as N

OUT = f"{L.ROOT}/model_xgb"; t0 = time.time()
meta, fl, feats, Xraw, rblk, zc, Xz, zblk = L.load()
PIPES, PIPE_ROWS, off, SEASONED, assets = L.build_pipes(meta, feats, Xraw, rblk, zc, Xz, zblk)
A = meta.asset.to_numpy(); XID = PIPES["pooled+id"][0]
NORMIDX = np.where(np.isin(feats, fl.feature[fl.normalized].tolist()))[0]
START = json.load(open(f"{OUT}/tuning_stage2.json"))["final"]["pooled+id+norm"]
H, spec = 15, L.FOLDS["fold1"]

class StaticInner:
    def __init__(self):
        y, _ = L.target(meta, H, L.EPS, None)
        itr, iva, ts = L.split_rows(meta, y, spec)
        ok = N._enough_days(ts, itr, A); itr = itr[np.isin(A[itr], ok)]
        iv = L.inner_mask(ts, itr); iin = itr[~iv]; iiv = itr[iv][np.isin(A[itr[iv]], N._enough_days(ts, iin, A))]
        Xin, Xiv = N.group_scale(XID[iin], XID[iiv], A[iin], A[iiv], NORMIDX)
        self.s = dict(off=np.zeros(len(meta)), iiv=iiv)
        self.dtr = xgb.QuantileDMatrix(Xin, y[iin], max_bin=L.FIXED["max_bin"], nthread=L.NTHREAD)
        self.dva = xgb.DMatrix(Xiv, y[iiv], nthread=L.NTHREAD)
        self.ytrue = np.log(meta[f"rv_fwd_{H}"].to_numpy()[iiv] + L.EPS); self.base = np.log(meta[f"rv_{H}"].to_numpy()[iiv] + L.EPS)
        self.n_in, self.n_iv = len(iin), len(iiv)

d = StaticInner(); print(f"inner split: {d.n_in} train / {d.n_iv} val rows", flush=True)
L.ORDER = ["max_depth", "min_child_weight"]; L.LR_GRID = [START["learning_rate"]]   # only these two; learning rate held
cur, T, info = L.tune_multiseed(d, START, log=lambda m: print(m, flush=True))
T.to_csv(f"{OUT}/tuning_static_norm.csv", index=False)
res = dict(start=START, final=cur, changed={k: (START[k], cur[k]) for k in cur if cur[k] != START[k]},
           seed_sd=info["seed_sd"], tolerance=info["tol"], minutes=(time.time() - t0) / 60)
json.dump(res, open(f"{OUT}/tuning_static_norm.json", "w"), indent=1, default=float)
print("RESULT", json.dumps(res, default=float), flush=True)
