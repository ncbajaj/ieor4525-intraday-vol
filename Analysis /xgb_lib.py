"""XGBoost companion to model.ipynb (linear models).

Part A is copied verbatim from model.ipynb cell 1 / cell 4 so that the XGBoost results use exactly the same data,
target, folds, row masks, baseline and scoring. The only change is ROOT, which points at this project folder.
Part B is new: XGBoost tuning on the inner split, and the fold runner.
"""
import os, json, time, warnings
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score
warnings.filterwarnings("ignore")

# =============================================================================================================
# Part A. Copied from model.ipynb (unchanged except ROOT)
# =============================================================================================================
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EPS = 1e-4
HORIZONS = [5, 15, 30]
FOLDS = {  # name: (train_end, val_start, val_end)
    "fold1": ("2021-03-01", "2021-03-01", "2021-04-01"),
    "fold2": ("2021-04-01", "2021-04-01", "2021-05-01"),
    "fold3": ("2021-05-01", "2021-05-01", "2021-06-01"),
    "fold4": ("2021-06-01", "2021-06-01", "2021-07-01"),
}
FINAL = ("2021-07-01", "2021-07-01", "2021-08-01")
RUN_TEST = False
MIN_TRAIN = 3000
INNER_FRAC = 0.2
TOD_SEGS = [("09:30-10:00", 0, 30), ("10:00-11:30", 30, 120), ("11:30-14:00", 120, 270), ("14:00-15:00", 270, 330), ("15:00-16:00", 330, 400)]
REGIMES = ["low vol", "mid vol", "high vol"]
CLS_Q = 0.90
WARMUP_DAYS = 22

_FEATS = set()
def base_name(c):
    """name of the underlying feature: strips the _z of a standardised column (raw names that end in _z are left alone)"""
    return c[:-2] if c.endswith("_z") and c[:-2] in _FEATS else c

def load():
    fl = pd.read_csv(f"{ROOT}/features_ffill/feature_list.csv")
    raw = pd.read_parquet(f"{ROOT}/features_ffill/features.parquet")
    feats = fl.feature.tolist(); _FEATS.update(feats)
    meta = raw[["asset", "timestamp"] + [f"rv_fwd_{h}" for h in HORIZONS] + [f"rv_{h}" for h in HORIZONS] + [f"fwd_filled_{h}" for h in HORIZONS]].copy()
    Xraw = raw[feats].to_numpy(np.float32); del raw
    nz = pd.read_parquet(f"{ROOT}/features_ffill/features_norm.parquet")
    assert len(nz) == len(meta) and (nz.asset.to_numpy() == meta.asset.to_numpy()).all() and (nz.timestamp.to_numpy() == meta.timestamp.to_numpy()).all()
    zc = [c for c in nz.columns if c not in ("asset", "timestamp")]
    Xz = nz[zc].to_numpy(np.float32); del nz
    assets = sorted(meta.asset.unique())
    D = (meta.asset.to_numpy()[:, None] == np.array(assets[1:])[None, :]).astype(np.float32)
    rawkeep = [f for f in feats if f + "_z" not in set(zc)]
    Xz = np.hstack([Xz, Xraw[:, [feats.index(f) for f in rawkeep]], D]); zc = zc + rawkeep + [f"id_{a}" for a in assets[1:]]
    blk = dict(zip(fl.feature, fl.block))
    zblk = [blk.get(base_name(c), "asset_id") for c in zc]
    return meta, fl, feats, Xraw, [blk[f] for f in feats], zc, Xz, zblk

def split_rows(meta, y, spec, rows=None, va_rows=None):
    tr_end, va0, va1 = spec
    ts = meta.timestamp.to_numpy(); ok = np.isfinite(y)
    mtr = ok & (ts < np.datetime64(tr_end)); mva = ok & (ts >= np.datetime64(va0)) & (ts < np.datetime64(va1))
    if rows is not None: mtr = mtr & rows
    if va_rows is not None: mva = mva & va_rows
    elif rows is not None: mva = mva & rows
    return np.where(mtr)[0], np.where(mva)[0], ts

def inner_mask(ts, itr):
    """True for the last INNER_FRAC of the trading days among the training rows (whole days, so the gap is one night)"""
    day = ts[itr].astype("datetime64[D]"); days = np.unique(day)
    if len(days) < 5: return None
    return day >= days[int(len(days) * (1 - INNER_FRAC))]

def target(meta, H, eps=EPS, offset=None):
    y = np.log(meta[f"rv_fwd_{H}"].to_numpy() + eps)
    off = np.zeros(len(y)) if offset is None else offset
    return y - off, off

def level_offset(meta, Xraw, feats):
    """log of the asset's own trailing daily RV (22d -> 5d -> 1d fallback); known before the open of the current day"""
    lv = np.full(len(meta), np.nan)
    for f in ["prev_22d_rv", "prev_5d_rv", "prev_day_rv"]:
        v = Xraw[:, feats.index(f)].astype(np.float64); lv = np.where(np.isfinite(lv), lv, np.where(v > 0, np.log(v), np.nan))
    return lv

def metrics(y, p, base, asset=None):
    e = y - p; eb = y - base
    r = np.exp(2 * (y - p))
    out = dict(n=len(y), rmse=np.sqrt(np.mean(e**2)), mae=np.mean(np.abs(e)),
               r2_vs_base=1 - np.sum(e**2) / np.sum(eb**2), r2=1 - np.sum(e**2) / np.sum((y - y.mean())**2),
               qlike=np.mean(r - np.log(r) - 1), spearman=spearmanr(y, p)[0])
    if asset is not None:
        g = pd.DataFrame(dict(a=asset, y=y, p=p, b=base)).groupby("a")
        out["r2_vs_base_asset_mean"] = g.apply(lambda d: 1 - ((d.y - d.p)**2).sum() / ((d.y - d.b)**2).sum()).mean()
        out["spearman_asset_mean"] = g.apply(lambda d: spearmanr(d.y, d.p)[0]).mean()
    return out

MAIN = ["lasso", "lasso_sparse", "ols_all", "ols_pool", "ridge_all", "ridge_pool"]

def score(meta, H, preds, models=MAIN, eps=EPS):
    y = np.log(meta[f"rv_fwd_{H}"].to_numpy() + eps); base = np.log(meta[f"rv_{H}"].to_numpy() + eps)
    A = meta.asset.to_numpy(); rows = []
    for k, p in preds.items():
        i = p["idx"]
        rows.append(dict(fold=k, model="baseline", **metrics(y[i], base[i], base[i], A[i])))
        for m in models:
            if m in p: rows.append(dict(fold=k, model=m, **metrics(y[i], p[m], base[i], A[i])))
    return pd.DataFrame(rows)

def tod_segment(meta):
    mso = ((meta.timestamp.dt.hour * 60 + meta.timestamp.dt.minute) - 570).to_numpy()
    out = np.empty(len(meta), dtype=object)
    for name, a, b in TOD_SEGS: out[(mso >= a) & (mso < b)] = name
    return out

def regime_labels(meta, folds=FOLDS):
    m = meta.groupby("timestamp").rv_15.transform("median").to_numpy(); ts = meta.timestamp.to_numpy(); out, cuts = {}, {}
    for k, (tr_end, _, _) in folds.items():
        c = np.nanquantile(m[ts < np.datetime64(tr_end)], [1 / 3, 2 / 3]); cuts[k] = c
        out[k] = np.array(REGIMES, dtype=object)[np.searchsorted(c, m)]
    return out, cuts

def group_metrics(meta, H, pv, key, models, eps=EPS):
    y = np.log(meta[f"rv_fwd_{H}"].to_numpy() + eps); base = np.log(meta[f"rv_{H}"].to_numpy() + eps)
    i = pv.idx.to_numpy(); g = key[i] if not isinstance(key, dict) else np.concatenate([key[f][d.idx.to_numpy()] for f, d in pv.groupby("fold", sort=False)])
    if isinstance(key, dict): i = np.concatenate([d.idx.to_numpy() for _, d in pv.groupby("fold", sort=False)]); pv = pd.concat([d for _, d in pv.groupby("fold", sort=False)])
    rows = []
    for grp in pd.unique(g):
        k = g == grp
        rows.append(dict(group=grp, model="baseline", **metrics(y[i][k], base[i][k], base[i][k])))
        for m in models: rows.append(dict(group=grp, model=m, **metrics(y[i][k], pv[m].to_numpy()[k], base[i][k])))
    return pd.DataFrame(rows)

def cls_metrics(lab, score, prob=None, top=0.10, bins=10):
    n = len(lab); k = max(int(round(top * n)), 1); flag = np.argsort(-score, kind="stable")[:k]
    out = dict(n=n, pos_rate=lab.mean(), pr_auc=average_precision_score(lab, score), recall_top10=lab[flag].sum() / max(lab.sum(), 1), precision_top10=lab[flag].mean())
    if prob is not None:
        b = np.minimum((prob * bins).astype(int), bins - 1); cnt = np.bincount(b, minlength=bins)
        mp = np.bincount(b, prob, bins) / np.maximum(cnt, 1); fr = np.bincount(b, lab, bins) / np.maximum(cnt, 1)
        out.update(brier=np.mean((prob - lab)**2), brier_ref=np.mean((lab.mean() - lab)**2), ece=np.sum(cnt / n * np.abs(mp - fr)))
    return out

def reliability(lab, prob, bins=10):
    b = np.minimum((prob * bins).astype(int), bins - 1); cnt = np.bincount(b, minlength=bins)
    return pd.DataFrame(dict(bin=np.arange(bins), n=cnt, mean_prob=np.bincount(b, prob, bins) / np.maximum(cnt, 1), frac_pos=np.bincount(b, lab, bins) / np.maximum(cnt, 1)))

def by_asset(meta, H, preds, model):
    y = np.log(meta[f"rv_fwd_{H}"].to_numpy() + EPS); b = np.log(meta[f"rv_{H}"].to_numpy() + EPS); A = meta.asset.to_numpy()
    i = np.concatenate([p["idx"] for p in preds.values()]); p = np.concatenate([p[model] for p in preds.values()])
    d = pd.DataFrame(dict(a=A[i], e=(y[i] - p)**2, eb=(y[i] - b[i])**2)).groupby("a").sum()
    return 1 - d.e / d.eb

def build_pipes(meta, feats, Xraw, rblk, zc, Xz, zblk):
    """model.ipynb cell 4: PIPES and PIPE_ROWS (COIN warm-up mask), built exactly as there"""
    A = meta.asset.to_numpy(); assets = sorted(set(A))
    off = level_offset(meta, Xraw, feats); NID = len(assets) - 1; ids = Xz[:, -NID:]; idn = zc[-NID:]
    PIPES = {
        "per_asset":      (Xraw, feats, rblk, None, True),
        "pooled":         (Xraw, feats, rblk, None, False),
        "pooled+id":      (np.hstack([Xraw, ids]), feats + idn, rblk + ["asset_id"] * NID, None, False),
        "pooled+id+norm": (Xz, zc, zblk, off, False),
    }
    _day = meta.timestamp.dt.normalize(); DAYNO = _day.groupby(meta.asset).transform(lambda s: pd.factorize(s)[0]).to_numpy()
    _first = _day.groupby(meta.asset).transform("min").to_numpy()
    LATE = _first >= np.datetime64(FOLDS["fold1"][1]); SEASONED = ~LATE | (DAYNO >= WARMUP_DAYS)
    PIPE_ROWS = {"pooled+id+norm": SEASONED}
    return PIPES, PIPE_ROWS, off, SEASONED, assets

# =============================================================================================================
# Part B. XGBoost
# =============================================================================================================
import xgboost as xgb

NTHREAD = os.cpu_count()
FIXED = dict(objective="reg:squarederror", tree_method="hist", eval_metric="rmse", max_bin=256, seed=0, nthread=NTHREAD, verbosity=0)
MAX_ROUNDS = 5000
ES_ROUNDS = 100
TOL_REL = 0.001        # a new value must cut inner-validation MSE by more than 0.1% to replace the current one
BASE = dict(max_depth=6, learning_rate=0.05, min_child_weight=1, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.0, reg_lambda=1.0)
GRID = {
    "max_depth":        [3, 4, 6, 8, 10],
    "min_child_weight": [1, 10, 100, 500, 2000],
    "subsample":        [0.5, 0.7, 0.8, 1.0],
    "colsample_bytree": [0.3, 0.5, 0.8, 1.0],
    "reg_alpha":        [0.0, 0.1, 1.0, 10.0],
    "reg_lambda":       [0.0, 1.0, 10.0, 100.0],
}
LR_GRID = [0.01, 0.02, 0.05, 0.1, 0.2]
ORDER = list(GRID)     # coordinate order; learning rate is swept last

def inner_split(meta, X, H, spec, rows=None, offset=None, va_rows=None):
    """Rows and targets of a fold's inner split, built exactly like fold_data() in model.ipynb (no preprocessing: XGBoost
    takes the raw float32 features with NaN left in)."""
    y, off = target(meta, H, EPS, offset)
    itr, iva, ts = split_rows(meta, y, spec, rows, va_rows)
    if len(itr) < MIN_TRAIN or len(iva) == 0: return None
    iv = inner_mask(ts, itr)
    if iv is None or iv.sum() < 200: return None
    return dict(y=y, off=off, itr=itr, iva=iva, iin=itr[~iv], iiv=itr[iv])

class InnerData:
    """DMatrices of one inner split, built once and reused by every configuration of the sweep"""
    def __init__(self, meta, X, H, spec, rows=None, offset=None):
        s = inner_split(meta, X, H, spec, rows, offset); self.s = s
        self.dtr = xgb.QuantileDMatrix(X[s["iin"]], s["y"][s["iin"]], max_bin=FIXED["max_bin"], nthread=NTHREAD)
        self.dva = xgb.DMatrix(X[s["iiv"]], s["y"][s["iiv"]], nthread=NTHREAD)
        yt = np.log(meta[f"rv_fwd_{H}"].to_numpy() + EPS); b = np.log(meta[f"rv_{H}"].to_numpy() + EPS)
        self.ytrue, self.base = yt[s["iiv"]], b[s["iiv"]]
        self.n_in, self.n_iv = len(s["iin"]), len(s["iiv"])

def fit_es(d, params):
    """fit on inner-train, early stopping on inner-validation; returns best round count and inner-validation scores"""
    t0 = time.time(); ev = {}
    bst = xgb.train({**FIXED, **params}, d.dtr, num_boost_round=MAX_ROUNDS, evals=[(d.dva, "iv")],
                    early_stopping_rounds=ES_ROUNDS, verbose_eval=False, evals_result=ev)
    nt = bst.best_iteration + 1
    p = bst.predict(d.dva, iteration_range=(0, nt)) + d.s["off"][d.s["iiv"]]
    mse = np.mean((d.ytrue - p)**2); mse_b = np.mean((d.ytrue - d.base)**2)
    return dict(n_trees=nt, mse=mse, r2_vs_base=1 - mse / mse_b, seconds=time.time() - t0, curve=np.array(ev["iv"]["rmse"]))

def _key(p): return json.dumps({k: p[k] for k in sorted(p)})

def tune(d, log=print, max_pass=3):
    """Coordinate search: sweep one parameter at a time with the others held at their current values (learning rate fixed at
    BASE value, rounds by early stopping). A value replaces the current one only if it lowers inner-val MSE by > TOL_REL.
    Repeat passes until a pass changes nothing; that last pass is a clean one-factor-at-a-time sensitivity table around the
    chosen point. Then sweep the learning rate and keep the largest one within TOL_REL of the best (cheapest to fit)."""
    cur = dict(BASE); cache, trials = {}, []
    def run(p, pas, param):
        k = _key(p)
        if k not in cache: cache[k] = fit_es(d, p); log(f"  {param:17s} {p[param]!s:>7}  trees={cache[k]['n_trees']:5d}  R2vb={cache[k]['r2_vs_base']:.5f}  {cache[k]['seconds']:.1f}s")
        r = cache[k]; trials.append(dict(pass_=pas, param=param, value=p[param], **{kk: v for kk, v in r.items() if kk != "curve"}, **{f"cfg_{kk}": v for kk, v in p.items()}))
        return r
    for pas in range(1, max_pass + 1):
        changed = False
        for param in ORDER:
            res = {v: run({**cur, param: v}, pas, param) for v in GRID[param]}
            best_v = min(res, key=lambda v: res[v]["mse"])
            if best_v != cur[param] and res[best_v]["mse"] < res[cur[param]]["mse"] * (1 - TOL_REL):
                log(f"pass {pas}: {param} {cur[param]} -> {best_v}"); cur[param] = best_v; changed = True
        if not changed: break
    res = {v: run({**cur, "learning_rate": v}, "lr", "learning_rate") for v in LR_GRID}
    best = min(r["mse"] for r in res.values())
    cur["learning_rate"] = max(v for v, r in res.items() if r["mse"] <= best * (1 + TOL_REL))
    T = pd.DataFrame(trials).rename(columns={"pass_": "pass"})
    return cur, T, cache

def seed_noise(d, params, seeds=(1, 2, 3, 4)):
    """spread of inner-val R2 from the random row / column sampling alone, at the chosen settings"""
    out = []
    for s in seeds:
        r = fit_es(d, {**params, "seed": s}); out.append(dict(seed=s, n_trees=r["n_trees"], r2_vs_base=r["r2_vs_base"], mse=r["mse"]))
    return pd.DataFrame(out)

# -------------------------------------------------------------------------------------------------------------
# Stage 2 of the study: multi-seed re-check on the same inner split
# -------------------------------------------------------------------------------------------------------------
XGB_DEFAULT = dict(max_depth=6, learning_rate=0.3, min_child_weight=1, subsample=1.0, colsample_bytree=1.0, reg_alpha=0.0, reg_lambda=1.0)
# tie-break order: values closest to XGBoost's default first (for learning rate the default 0.3 is off-grid, so larger = closer)
PREF = {
    "max_depth":        [6, 4, 8, 3, 10],
    "min_child_weight": [1, 10, 100, 500, 2000],
    "subsample":        [1.0, 0.8, 0.7, 0.5],
    "colsample_bytree": [1.0, 0.8, 0.5, 0.3],
    "reg_alpha":        [0.0, 0.1, 1.0, 10.0],
    "reg_lambda":       [1.0, 0.0, 10.0, 100.0],
    "learning_rate":    [0.2, 0.1, 0.05, 0.02, 0.01],
}
CHECK_SEEDS = (0, 1, 2)
SD_SEEDS = (10, 11, 12, 13, 14)

def tune_multiseed(d, start, log=print, max_pass=3):
    """Coordinate search over all seven parameters (learning rate last). Each candidate = mean inner-val R2 over CHECK_SEEDS.
    Tolerance = 2 x seed sd, the sd measured from SD_SEEDS fits at the starting point. Among values whose mean R2 is within
    the tolerance of the best mean, keep the one closest to XGBoost's default (PREF order). Repeat until a pass changes nothing."""
    sd_runs = pd.DataFrame([dict(seed=s, **{k: v for k, v in fit_es(d, {**start, "seed": s}).items() if k != "curve"}) for s in SD_SEEDS])
    sd = float(sd_runs.r2_vs_base.std(ddof=1)); tol = 2 * sd
    log(f"seed sd at start = {sd:.5f}  -> tolerance {tol:.5f}")
    cur = dict(start); cache, rows = {}, []
    def ev(p, pas, param):
        out = []
        for s in CHECK_SEEDS:
            k = _key({**p, "seed": s})
            if k not in cache: cache[k] = {kk: v for kk, v in fit_es(d, {**p, "seed": s}).items() if kk != "curve"}
            out.append(cache[k])
        r2 = np.array([o["r2_vs_base"] for o in out])
        rows.append(dict(pass_=pas, param=param, value=p[param], r2_mean=r2.mean(), r2_sd=r2.std(ddof=1), trees_mean=np.mean([o["n_trees"] for o in out]),
                         seconds=sum(o["seconds"] for o in out), **{f"cfg_{kk}": v for kk, v in p.items()}))
        return r2.mean()
    params = ORDER + ["learning_rate"]
    for pas in range(1, max_pass + 1):
        changed = False
        for param in params:
            grid = GRID.get(param, LR_GRID)
            m = {v: ev({**cur, param: v}, pas, param) for v in grid}
            ok = [v for v in grid if m[v] >= max(m.values()) - tol]
            pick = min(ok, key=PREF[param].index)
            log(f"pass {pas} {param:17s} " + "  ".join(f"{v:g}:{m[v]:.4f}" for v in grid) + f"  -> {pick:g}")
            if pick != cur[param]: cur[param] = pick; changed = True
        if not changed: break
    T = pd.DataFrame(rows).rename(columns={"pass_": "pass"})
    return cur, T, dict(seed_sd=sd, tol=tol, sd_runs=sd_runs, within_sd=float(np.sqrt((T.r2_sd**2).mean())))

# -------------------------------------------------------------------------------------------------------------
# Step 2: per fold, trees by early stopping on the inner split, refit on the full training window
# -------------------------------------------------------------------------------------------------------------
def fit_unit(meta, X, H, spec, params, rows=None, offset=None, seed=0, keep_model=False, va_rows=None):
    """n_refit = round(trees_inner x n_train / n_inner_train). The validation month is not touched until predict()."""
    s = inner_split(meta, X, H, spec, rows, offset, va_rows)
    if s is None: return None
    t0 = time.time(); y, off = s["y"], s["off"]; p = {**FIXED, **params, "seed": seed}
    dtr = xgb.QuantileDMatrix(X[s["iin"]], y[s["iin"]], max_bin=FIXED["max_bin"], nthread=NTHREAD)
    dva = xgb.DMatrix(X[s["iiv"]], y[s["iiv"]], nthread=NTHREAD)
    b = xgb.train(p, dtr, MAX_ROUNDS, evals=[(dva, "iv")], early_stopping_rounds=ES_ROUNDS, verbose_eval=False)
    nt_in = b.best_iteration + 1
    yt = np.log(meta[f"rv_fwd_{H}"].to_numpy() + EPS); bl = np.log(meta[f"rv_{H}"].to_numpy() + EPS)
    piv = b.predict(dva, iteration_range=(0, nt_in)) + off[s["iiv"]]
    r2_in = 1 - np.sum((yt[s["iiv"]] - piv)**2) / np.sum((yt[s["iiv"]] - bl[s["iiv"]])**2)
    del dtr, dva, b
    n_refit = max(1, int(round(nt_in * len(s["itr"]) / len(s["iin"]))))
    dfull = xgb.QuantileDMatrix(X[s["itr"]], y[s["itr"]], max_bin=FIXED["max_bin"], nthread=NTHREAD)
    bst = xgb.train(p, dfull, n_refit); del dfull
    pred = bst.predict(xgb.DMatrix(X[s["iva"]], nthread=NTHREAD)) + off[s["iva"]]
    rec = dict(n_train=len(s["itr"]), n_inner_train=len(s["iin"]), n_inner_val=len(s["iiv"]), n_val=len(s["iva"]),
               trees_inner=nt_in, trees_refit=n_refit, inner_r2_vs_base=r2_in, seconds=time.time() - t0)
    return dict(idx=s["iva"], xgb=pred.astype(np.float64), rec=rec, model=bst if keep_model else None)

def run_pipeline(meta, PIPES, PIPE_ROWS, tag, H, params, assets, model_dir=None, log=print):
    """returns preds in the RAWP layout {fold: {"idx", "xgb"}} and one hyper-parameter record per fold (and asset)"""
    X, names, blocks, offset, per_asset = PIPES[tag]; A = meta.asset.to_numpy(); comb, hp = {}, []
    units = [(a, A == a) for a in assets] if per_asset else [("ALL", PIPE_ROWS.get(tag))]
    for f, spec in FOLDS.items():
        for u, m in units:
            r = fit_unit(meta, X, H, spec, params, rows=m, offset=offset, keep_model=model_dir is not None)
            if r is None: continue
            comb.setdefault(f, {"idx": [], "xgb": []}); comb[f]["idx"].append(r["idx"]); comb[f]["xgb"].append(r["xgb"])
            hp.append(dict(pipeline=tag, H=H, fold=f, unit=u, **r["rec"]))
            if model_dir is not None: r["model"].save_model(f"{model_dir}/{tag}_H{H}_{f}_{u}.ubj")
    preds = {f: {k: np.concatenate(v) for k, v in c.items()} for f, c in sorted(comb.items())}
    return preds, pd.DataFrame(hp)
