# Source: data/Analysis/model.ipynb, cell 1 (imports, configuration, loading and linear fit).
import numpy as np, pandas as pd, time, warnings, os
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.linear_model import lasso_path, LogisticRegression
from sklearn.metrics import average_precision_score
warnings.filterwarnings("ignore")

ROOT = os.environ.get("FEATURES_DIR", "data/features_ffill")
EPS = 1e-4                                  # 主结果用的 ε
EPS_GRID = [1e-8, 1e-6, 1e-5, 1e-4, 1e-3]   # 第 9 节 ε 敏感性
HORIZONS = [5, 15, 30]
FOLDS = {  # name: (train_end, val_start, val_end)
    "fold1": ("2021-03-01", "2021-03-01", "2021-04-01"),
    "fold2": ("2021-04-01", "2021-04-01", "2021-05-01"),
    "fold3": ("2021-05-01", "2021-05-01", "2021-06-01"),
    "fold4": ("2021-06-01", "2021-06-01", "2021-07-01"),
}
FINAL = ("2021-07-01", "2021-07-01", "2021-08-01")
N_ALPHA = 36
ALPHA_LO = -5      # Lasso 的 alpha 网格：从 alpha_max 到 alpha_max * 10^ALPHA_LO
TOL_PCT = 1.0
RUN_TEST = False   # 所有建模决定做完之前保持 False
RIDGE_GRID = np.logspace(-6, 2, 17)
MIN_TRAIN = 3000
INNER_FRAC = 0.2   # 每个 fold 训练期的最后 20% 交易日 = inner validation，只用来选超参数
TOD_SEGS = [("09:30-10:00", 0, 30), ("10:00-11:30", 30, 120), ("11:30-14:00", 120, 270), ("14:00-15:00", 270, 330), ("15:00-16:00", 330, 400)]
REGIMES = ["low vol", "mid vol", "high vol"]
CLS_Q = 0.90       # 分类任务：forward RV 超过该股票训练期 90% 分位数
CLS_C = [1e-4, 1e-2, 1.0, 100.0]
WARMUP_DAYS = 22   # 中途上市的股票，上市后前 22 个交易日不进入标准化版本
LOAO_QSTEP = 4     # leave-one-asset-out 里 winsorize 分位数用每 4 行抽 1 行估计（只为省时间）

_FEATS = set()
def base_name(c):
    """name of the underlying feature: strips the _z of a standardised column (raw names that end in _z are left alone)"""
    return c[:-2] if c.endswith("_z") and c[:-2] in _FEATS else c

def load():
    fl = pd.read_csv(f"{ROOT}/feature_list.csv")
    raw = pd.read_parquet(f"{ROOT}/features.parquet")
    feats = fl.feature.tolist(); _FEATS.update(feats)
    meta = raw[["asset", "timestamp"] + [f"rv_fwd_{h}" for h in HORIZONS] + [f"rv_{h}" for h in HORIZONS] + [f"fwd_filled_{h}" for h in HORIZONS]].copy()
    Xraw = raw[feats].to_numpy(np.float32); del raw
    nz = pd.read_parquet(f"{ROOT}/features_norm.parquet")
    assert len(nz) == len(meta) and (nz.asset.to_numpy() == meta.asset.to_numpy()).all() and (nz.timestamp.to_numpy() == meta.timestamp.to_numpy()).all(), "features.parquet 和 features_norm.parquet 的行没有对齐"
    zc = [c for c in nz.columns if c not in ("asset", "timestamp")]
    Xz = nz[zc].to_numpy(np.float32); del nz
    assets = sorted(meta.asset.unique())
    D = (meta.asset.to_numpy()[:, None] == np.array(assets[1:])[None, :]).astype(np.float32)
    # 不做标准化的 feature（日历、0/1 flag、市场整体的 mkt_*）在标准化文件里没有，这里按原值补进来，标准化版本才和其他做法用同一批信息
    rawkeep = [f for f in feats if f + "_z" not in set(zc)]
    Xz = np.hstack([Xz, Xraw[:, [feats.index(f) for f in rawkeep]], D]); zc = zc + rawkeep + [f"id_{a}" for a in assets[1:]]
    blk = dict(zip(fl.feature, fl.block))
    zblk = [blk.get(base_name(c), "asset_id") for c in zc]
    return meta, fl, feats, Xraw, [blk[f] for f in feats], zc, Xz, zblk

def prep(Xtr, Xte, qstep=1):
    """winsorize 0.1%/99.9% + standardize + mean-impute; all statistics from the training rows only"""
    lo, hi = np.nanquantile(Xtr[::qstep], [0.001, 0.999], axis=0)
    Xtr = np.clip(Xtr, lo, hi).astype(np.float64); Xte = np.clip(Xte, lo, hi).astype(np.float64)
    mu = np.nanmean(Xtr, 0); sd = np.nanstd(Xtr, 0); ok = sd > 1e-12; sd[~ok] = 1
    Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
    Xtr[~np.isfinite(Xtr)] = 0; Xte[~np.isfinite(Xte)] = 0
    Xtr[:, ~ok] = 0; Xte[:, ~ok] = 0
    return Xtr, Xte

# ---------------------------------------------------------------------------------------------------------------
# 每个 fold 的数据只保留“充分统计量”（X'X、X'y 等），分成四段：
#   in = inner-train（训练期前 80% 交易日）  iv = inner-validation（训练期后 20% 交易日）
#   tr = 整个训练期 = in + iv               va = 验证月
# 超参数（Lasso alpha、Ridge λ、保留哪些 feature）：在 in 上拟合、在 iv 上比较后选定；
# 最终模型：用选定的超参数在 tr 上重新拟合，再去预测 va。验证月不参与任何选择。
# ---------------------------------------------------------------------------------------------------------------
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

def fold_data(meta, X, y, spec, rows=None, va_rows=None, qstep=1):
    itr, iva, ts = split_rows(meta, y, spec, rows, va_rows)
    if len(itr) < MIN_TRAIN or len(iva) == 0: return None
    iv = inner_mask(ts, itr)
    if iv is None or iv.sum() < 200: return None
    Xin, Xiv = prep(X[itr[~iv]], X[itr[iv]], qstep)     # 调参用：winsorize / 标准化 / 填补的统计量只来自 inner-train
    Xtr, Xva = prep(X[itr], X[iva], qstep)              # 最终模型用：统计量来自整个训练期
    mom = lambda Z: dict(M=Z.T @ Z, s=Z.sum(0), n=len(Z))
    P = {"in": mom(Xin), "iv": mom(Xiv), "tr": mom(Xtr), "va": mom(Xva)}
    fd = dict(itr=itr, iva=iva, iv=iv, Xin=Xin, Xiv=Xiv, Xtr=Xtr, Xva64=Xva, Xva=Xva.astype(np.float32), P=P, n=len(itr), p=X.shape[1])
    return set_target(fd, y)

def _fit_stats(p):
    m = p["s"] / p["n"]; yb = p["sy"] / p["n"]
    return dict(G=p["M"] / p["n"] - np.outer(m, m), q=p["xy"] / p["n"] - m * yb, m=m, yb=yb, yy=max(p["syy"] / p["n"] - yb**2, 1e-300), n=p["n"])

def _eval_stats(p, f):
    """moments of an evaluation part, centered with the *fitting* part's means: SSE(b) = syy - 2 b'xy + b'M b"""
    m, yb, n, s = f["m"], f["yb"], p["n"], p["s"]
    return dict(M=p["M"] - np.outer(s, m) - np.outer(m, s) + n * np.outer(m, m), xy=p["xy"] - yb * s - m * p["sy"] + n * m * yb,
                syy=p["syy"] - 2 * yb * p["sy"] + n * yb**2, n=n)

def set_target(fd, y):
    """(re)compute everything that depends on the target; the Gram matrices are reused (used by the ε sensitivity)"""
    ytr, yva = y[fd["itr"]], y[fd["iva"]]; yiv = ytr[fd["iv"]]; P = fd["P"]
    for k, Xk, yk in (("in", fd["Xin"], ytr[~fd["iv"]]), ("iv", fd["Xiv"], yiv), ("tr", fd["Xtr"], ytr), ("va", fd["Xva64"], yva)):
        P[k].update(xy=Xk.T @ yk, sy=yk.sum(), syy=(yk**2).sum())
    fd["fit"] = {k: _fit_stats(P[k]) for k in ("in", "tr")}
    fd["ev"] = {"iv": _eval_stats(P["iv"], fd["fit"]["in"]), "va": _eval_stats(P["va"], fd["fit"]["tr"])}
    fd["yva"] = yva
    return fd

def release(fd):
    for k in ("Xin", "Xtr", "Xiv", "Xva64"): fd.pop(k, None)

def sse(ev, B, S):
    """sum of squared errors on an evaluation part for coefficient vector(s) B living on the feature subset S"""
    B = B.reshape(len(S), -1); M = ev["M"][np.ix_(S, S)]
    return ev["syy"] - 2 * (B.T @ ev["xy"][S]) + np.einsum("ij,ij->j", B, M @ B)

def lpath(f, S, alphas):
    """Lasso path from the centered Gram matrix. With n_samples = 1 the sklearn objective is 0.5 w'Gw - q'w + alpha |w|,
    i.e. exactly (1/2n)||y - Xw||^2 + alpha |w| of the full problem; X itself is never touched (check_input=False)."""
    if len(S) == 0: return np.zeros((0, len(alphas)))
    G = np.ascontiguousarray(f["G"][np.ix_(S, S)]); q = np.ascontiguousarray(f["q"][S])
    _, C, _ = lasso_path(np.zeros((1, len(S))), np.array([np.sqrt(f["yy"])]), alphas=np.asarray(alphas, float), precompute=G, Xy=q,
                         max_iter=3000, tol=1e-4, check_input=False)
    return C

def ridge_B(f, S, lams):
    """ridge coefficients on subset S for every lambda (one eigen-decomposition)"""
    if len(S) == 0: return np.zeros((0, len(lams)))
    d, V = np.linalg.eigh(f["G"][np.ix_(S, S)]); z = V.T @ f["q"][S]
    return V @ (z[:, None] / (np.maximum(d, 0)[:, None] + np.asarray(lams)[None, :]))

def ols_B(f, S):
    """OLS on subset S without any penalty (minimum-norm solution: directions with zero variance are dropped)"""
    d, V = np.linalg.eigh(f["G"][np.ix_(S, S)]); k = d > 1e-10 * d.max()
    return V[:, k] @ ((V[:, k].T @ f["q"][S]) / d[k])

def full_beta(p, S, b):
    out = np.zeros(p); out[S] = b; return out

def pred(fd, b):
    f = fd["fit"]["tr"]; return fd["Xva"] @ b.astype(np.float32) + (f["yb"] - f["m"] @ b)

def metrics(y, p, base, asset=None):
    e = y - p; eb = y - base
    r = np.exp(2 * (y - p))                       # sigma^2 / h, both sides carry the same eps
    out = dict(n=len(y), rmse=np.sqrt(np.mean(e**2)), mae=np.mean(np.abs(e)),
               r2_vs_base=1 - np.sum(e**2) / np.sum(eb**2), r2=1 - np.sum(e**2) / np.sum((y - y.mean())**2),
               qlike=np.mean(r - np.log(r) - 1), spearman=spearmanr(y, p)[0])
    if asset is not None:
        g = pd.DataFrame(dict(a=asset, y=y, p=p, b=base)).groupby("a")
        out["r2_vs_base_asset_mean"] = g.apply(lambda d: 1 - ((d.y - d.p)**2).sum() / ((d.y - d.b)**2).sum()).mean()
        out["spearman_asset_mean"] = g.apply(lambda d: spearmanr(d.y, d.p)[0]).mean()
    return out

MAIN = ["lasso", "lasso_sparse", "ols_all", "ols_pool", "ridge_all", "ridge_pool"]

def fit_fold(fd, tol_pct):
    """All choices from the inner split of the training window; final coefficients from the full training window."""
    fi, ft, p = fd["fit"]["in"], fd["fit"]["tr"], fd["p"]; allS = np.arange(p)
    alphas = np.abs(fi["q"]).max() * np.logspace(0, ALPHA_LO, N_ALPHA)   # 网格只由这个 fold 的 inner-train 决定
    Cin = lpath(fi, allS, alphas); mse_iv = sse(fd["ev"]["iv"], Cin, allS) / fd["ev"]["iv"]["n"]
    ia_min = int(np.argmin(mse_iv)); ia = int(np.where(mse_iv <= mse_iv.min() * (1 + tol_pct / 100))[0][0])   # sparsest alpha within tol_pct%
    Ctr = lpath(ft, allS, alphas)
    pool_in = np.where(Cin[:, ia] != 0)[0]; pool = np.where(Ctr[:, ia] != 0)[0]
    def tune(S):                                   # ridge lambda: fit on inner-train, compare on inner-validation
        return int(np.argmin(sse(fd["ev"]["iv"], ridge_B(fi, S, RIDGE_GRID), S))) if len(S) else 0
    jl_pool, jl_all = tune(pool_in), tune(allS)
    B = dict(lasso=Ctr[:, ia_min], lasso_sparse=Ctr[:, ia],
             ols_all=ols_B(ft, allS),
             ols_pool=full_beta(p, pool, ridge_B(ft, pool, [1e-10])[:, 0]),
             ridge_pool=full_beta(p, pool, ridge_B(ft, pool, [RIDGE_GRID[jl_pool]])[:, 0]),
             ridge_all=ridge_B(ft, allS, [RIDGE_GRID[jl_all]])[:, 0])
    return dict(B=B, pool=pool, pool_in=pool_in, alphas=alphas, ia_min=ia_min, ia=ia, lam_pool=RIDGE_GRID[jl_pool], lam_all=RIDGE_GRID[jl_all],
                nsel=(Ctr != 0).sum(0), mse_va_path=sse(fd["ev"]["va"], Ctr, allS) / fd["ev"]["va"]["n"], mse_iv_path=mse_iv,
                lasso_at_edge=ia_min == len(alphas) - 1, ridge_pool_at_edge=jl_pool in (0, len(RIDGE_GRID) - 1), ridge_all_at_edge=jl_all in (0, len(RIDGE_GRID) - 1))

def build_folds(meta, X, y, folds=FOLDS, rows=None, va_rows=None, qstep=1, keep=False):
    fds = {}
    for k, s in folds.items():
        fd = fold_data(meta, X, y, s, rows, va_rows, qstep)
        if fd is None: continue
        if not keep: release(fd)                  # the Gram matrices are enough for everything except re-targeting
        fds[k] = fd
    return fds

def target(meta, H, eps=EPS, offset=None):
    y = np.log(meta[f"rv_fwd_{H}"].to_numpy() + eps)
    off = np.zeros(len(y)) if offset is None else offset
    return y - off, off                           # model the target relative to a known-at-t level; added back in preds

def run_linear(meta, X, names, H, folds=FOLDS, rows=None, va_rows=None, offset=None, tol_pct=TOL_PCT, eps=EPS, fds=None, qstep=1, keep=False):
    """Per fold: Lasso path + Ridge, hyper-parameters chosen on the inner split, refit on the whole training window.
    Pass `fds` to reuse the Gram matrices of an earlier call with a different target (ε sensitivity)."""
    y, off = target(meta, H, eps, offset)
    if fds is None: fds = build_folds(meta, X, y, folds, rows, va_rows, qstep, keep)
    else:
        for fd in fds.values(): set_target(fd, y)
    if not fds: return None
    fits = {k: fit_fold(fd, tol_pct) for k, fd in fds.items()}; alphas = {k: f["alphas"] for k, f in fits.items()}
    preds = {k: dict(idx=fd["iva"], **{m: pred(fd, b) + off[fd["iva"]] for m, b in fits[k]["B"].items()}) for k, fd in fds.items()}
    sel = np.stack([np.isin(np.arange(X.shape[1]), fits[k]["pool"]) for k in fds])            # fold x feature
    freq = sel.mean(0); stable = np.where(freq >= 0.75)[0] if len(fds) > 1 else np.where(freq > 0)[0]
    hp = pd.DataFrame([dict(fold=k, n_train=fd["n"], n_inner_val=fd["P"]["iv"]["n"], n_val=len(fd["iva"]), lasso_alpha=f["alphas"][f["ia_min"]],
                            lasso_alpha_sparse=f["alphas"][f["ia"]], n_feat_best=f["nsel"][f["ia_min"]], n_feat_sparse=f["nsel"][f["ia"]],
                            ridge_lam_pool=f["lam_pool"], ridge_lam_all=f["lam_all"], lasso_at_edge=f["lasso_at_edge"],
                            ridge_pool_at_edge=f["ridge_pool_at_edge"], ridge_all_at_edge=f["ridge_all_at_edge"]) for (k, fd), f in zip(fds.items(), fits.values())])
    return dict(fds=fds, fits=fits, y=y, off=off, alphas=alphas, hp=hp, preds=preds, freq=freq, pool=stable, pool_names=[names[i] for i in stable],
                sel={k: fits[k]["pool"] for k in fds}, sel_in={k: fits[k]["pool_in"] for k in fds}, coef_last=fits[list(fds)[-1]]["B"]["lasso_sparse"],
                val_mse=pd.DataFrame({k: f["mse_va_path"] for k, f in fits.items()}, index=range(N_ALPHA)),   # 只用于画稀疏度曲线，不参与选择
                nsel=np.stack([f["nsel"] for f in fits.values()], 1))

# Source: data/Analysis/model.ipynb, cell 1 (offset, time of day and volatility regimes).
def level_offset(meta, Xraw, feats):
    """log of the asset's own trailing daily RV (22d -> 5d -> 1d fallback); known before the open of the current day"""
    lv = np.full(len(meta), np.nan)
    for f in ["prev_22d_rv", "prev_5d_rv", "prev_day_rv"]:
        v = Xraw[:, feats.index(f)].astype(np.float64); lv = np.where(np.isfinite(lv), lv, np.where(v > 0, np.log(v), np.nan))
    return lv                                       # 没有任何历史 RV 的行（每只股票的第一个交易日）保持 NaN，标准化版本不使用这些行

# ----------------------------------------------- 分解：时段 / 波动率状态 / 股票 -----------------------------------------------
def tod_segment(meta):
    mso = ((meta.timestamp.dt.hour * 60 + meta.timestamp.dt.minute) - 570).to_numpy()
    out = np.empty(len(meta), dtype=object)
    for name, a, b in TOD_SEGS: out[(mso >= a) & (mso < b)] = name
    return out

def regime_labels(meta, folds=FOLDS):
    """Market-wide volatility state at minute t = cross-sectional median of the trailing 15-minute RV over all assets (known at t).
    The tercile cut-offs come from each fold's training window, then are applied unchanged to that fold's validation month."""
    m = meta.groupby("timestamp").rv_15.transform("median").to_numpy(); ts = meta.timestamp.to_numpy(); out, cuts = {}, {}
    for k, (tr_end, _, _) in folds.items():
        c = np.nanquantile(m[ts < np.datetime64(tr_end)], [1 / 3, 2 / 3]); cuts[k] = c
        out[k] = np.array(REGIMES, dtype=object)[np.searchsorted(c, m)]
    return out, cuts


def build_pipes(meta, feats, Xraw, rblk, zc, Xz, zblk):
    # Source: data/Analysis/model.ipynb, cell 4 (PIPES and PIPE_ROWS).
    A = meta.asset.to_numpy(); assets = sorted(set(A))
    off = level_offset(meta, Xraw, feats); NID = len(assets) - 1; ids = Xz[:, -NID:]; idn = zc[-NID:]
    PIPES = {  # name: (X, feature names, blocks, target offset, per-asset?)
        "per_asset":      (Xraw, feats, rblk, None, True),
        "pooled":         (Xraw, feats, rblk, None, False),
        "pooled+id":      (np.hstack([Xraw, ids]), feats + idn, rblk + ["asset_id"] * NID, None, False),
        "pooled+id+norm": (Xz, zc, zblk, off, False),
    }
    # 新上市股票的“预热期”：样本期中途才上市的股票（第一根 bar 晚于第一个验证月开始，这里只有 COIN），上市后的前 WARMUP_DAYS 个交易日
    # 不进入标准化版本（pooled+id+norm、LOAO norm）的训练和评估：这段时间滚动标准化和 22 日 RV 基准都还没有足够的历史。
    _day = meta.timestamp.dt.normalize(); DAYNO = _day.groupby(meta.asset).transform(lambda s: pd.factorize(s)[0]).to_numpy()
    _first = _day.groupby(meta.asset).transform("min").to_numpy()
    LATE = _first >= np.datetime64(FOLDS["fold1"][1]); SEASONED = ~LATE | (DAYNO >= WARMUP_DAYS)
    PIPE_ROWS = {"pooled+id+norm": SEASONED}
    return PIPES, PIPE_ROWS
