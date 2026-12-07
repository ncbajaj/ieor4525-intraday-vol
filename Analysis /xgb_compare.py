"""Step 3: XGBoost vs the linear models, head to head on the rows both predict.

Input from the linear side: one parquet with columns idx, fold, pipeline, H, model, y_pred
  idx    = row position in meta (same row order as features.parquet, as in her RAWP[(pipeline, H)][fold]["idx"])
  y_pred = prediction of log(rv_fwd_H + EPS), offset already added back (as in her RAWP)
XGBoost side: model_xgb/val_predictions.parquet (pipeline, H, fold, idx, xgb).

Diebold-Mariano, day level:
  row loss differential  d = L(linear) - L(xgb)          (positive = XGBoost better)
  asset-day mean of d, then the equal-weight average across the assets present that day -> one number per trading day
  DM = mean(daily d) / sqrt(HAC long-run variance / T), Bartlett kernel with fixed-b bandwidth M = round(0.2 T) and
  p-value from the fixed-b null (see dm_test). Newey-West p-value kept as a reference. Validation days of the 4 folds are pooled.
Losses: squared error on the log target (the loss behind r2_vs_base) and QLIKE as in metrics().
"""
import numpy as np, pandas as pd
import xgb_lib as L

REQ = {"idx": "integer", "fold": "object", "pipeline": "object", "H": "integer", "model": "object", "y_pred": "float"}

def load_linear(path, n_rows):
    lp = pd.read_parquet(path)
    miss = [c for c in REQ if c not in lp.columns]
    if miss: raise ValueError(f"linear file is missing columns {miss}; expected {list(REQ)}")
    lp = lp[list(REQ)].copy(); lp["H"] = lp.H.astype(int); lp["idx"] = lp.idx.astype(np.int64); lp["y_pred"] = lp.y_pred.astype(np.float64)
    bad = []
    if lp.duplicated(["pipeline", "H", "model", "fold", "idx"]).any(): bad.append("duplicate (pipeline, H, model, fold, idx) rows")
    if (lp.idx < 0).any() or (lp.idx >= n_rows).any(): bad.append("idx outside meta")
    if not np.isfinite(lp.y_pred).all(): bad.append(f"{int((~np.isfinite(lp.y_pred)).sum())} non-finite y_pred")
    if not set(lp.fold) <= set(L.FOLDS): bad.append(f"unknown folds {set(lp.fold) - set(L.FOLDS)}")
    if bad: raise ValueError("linear file failed checks: " + "; ".join(bad))
    return lp

def load_xgb(path):
    return pd.read_parquet(path).rename(columns={"xgb": "y_xgb"})

def check_fold_dates(meta, lp):
    """every idx must fall inside its fold's validation month (catches a wrong row order or a fold mix-up)"""
    ts = meta.timestamp.to_numpy(); out = []
    for f, (_, v0, v1) in L.FOLDS.items():
        i = lp.idx.to_numpy()[lp.fold.to_numpy() == f]
        out.append(dict(fold=f, rows=len(i), outside_month=int(((ts[i] < np.datetime64(v0)) | (ts[i] >= np.datetime64(v1))).sum())))
    return pd.DataFrame(out)

def nw_lag(T): return int(np.floor(4 * (T / 100) ** (2 / 9)))
FIXB_B = 0.2          # fixed-b bandwidth share: Bartlett kernel with M = round(0.2 T) lags
_NULL = {}

def _lrv(u, M):
    """Bartlett long-run variance with M - 1 lags (weights 1 - k/M), u already demeaned"""
    T = len(u); g = [np.dot(u[k:], u[:T - k]) / T for k in range(M)]
    return g[0] + 2 * sum((1 - k / M) * g[k] for k in range(1, M))

def _fixb_null(T, M, n=20000, seed=12345):
    """finite-T null distribution of |DM| for fixed-b inference (iid normal draws, same T and M); cached"""
    if (T, M) not in _NULL:
        rng = np.random.default_rng(seed); Z = rng.standard_normal((n, T)); U = Z - Z.mean(1, keepdims=True)
        g = np.stack([(U[:, k:] * U[:, :T - k]).sum(1) / T for k in range(M)], 1)
        lrv = g[:, 0] + 2 * (g[:, 1:] * (1 - np.arange(1, M) / M)).sum(1)
        _NULL[(T, M)] = np.sort(np.abs(Z.mean(1) / np.sqrt(lrv / T)))
    return _NULL[(T, M)]

def dm_test(d, b=FIXB_B):
    """DM test on a 1-d series of daily loss differentials.
    Primary: fixed-b (Kiefer-Vogelsang) inference, Bartlett kernel, M = round(b T); p-value from the simulated finite-T null.
    In simulations with T = 82 and AR(1) daily differentials this keeps the 5% test at 5.0-6.9% for rho <= 0.5, where the
    usual Newey-West lag rule rejects 8-11% of the time. Reference: Newey-West with lag floor(4 (T/100)^(2/9)), HLN correction, t(T-1)."""
    from scipy.stats import t as tdist
    d = np.asarray(d, float); T = len(d); u = d - d.mean(); M = max(2, int(round(b * T)))
    rho = float(np.dot(u[1:], u[:-1]) / np.dot(u, u)) if np.dot(u, u) > 0 else np.nan
    out = dict(T=T, mean_d=d.mean(), rho1=rho, M=M)
    lv = _lrv(u, M); lag = nw_lag(T); lnw = _lrv(u, lag + 1)
    if lv <= 0 or lnw <= 0: return {**out, "dm": np.nan, "p": np.nan, "p_nw": np.nan}
    dm = d.mean() / np.sqrt(lv / T); null = _fixb_null(T, M)
    out.update(dm=dm, p=(np.sum(null >= abs(dm)) + 1) / (len(null) + 1))
    hln = d.mean() / np.sqrt(lnw / T) * np.sqrt((T - 1) / T)
    out.update(dm_nw=hln, p_nw=2 * tdist.sf(abs(hln), T - 1))
    return out

def losses(y, p):
    r = np.exp(2 * (y - p))
    return {"mse": (y - p) ** 2, "qlike": r - np.log(r) - 1}

def daily_diff(day, asset, d):
    """asset-day mean, then equal-weight mean over the assets present that day"""
    x = pd.DataFrame(dict(day=day, a=asset, d=d)).groupby(["day", "a"]).d.mean().groupby("day").mean()
    return x

def best_linear(meta, lp):
    """linear model with the highest 4-fold mean r2_vs_base, per pipeline x H, on its own rows (her definition, her score())"""
    rows = []
    for (tag, H, m), g in lp.groupby(["pipeline", "H", "model"], sort=False):
        preds = {f: {"idx": d.idx.to_numpy(), m: d.y_pred.to_numpy()} for f, d in g.groupby("fold")}
        s = L.score(meta, H, preds, models=[m]); rows.append(dict(pipeline=tag, H=H, model=m, r2_vs_base=s[s.model == m].r2_vs_base.mean()))
    t = pd.DataFrame(rows)
    return t.loc[t.groupby(["pipeline", "H"]).r2_vs_base.idxmax()].set_index(["pipeline", "H"]).model.to_dict(), t

def compare(meta, lp, xp, which="best", exclude=("baseline",), bw=FIXB_B):
    """which = "best" (best linear per pipeline x H), "all" (every linear model in the file), or a list of model names.
    Returns (summary table, per-fold side-by-side table, daily differential series)."""
    lp = lp[~lp.model.isin(exclude)]
    day = meta.timestamp.dt.normalize().to_numpy(); A = meta.asset.to_numpy()
    best, _ = best_linear(meta, lp)
    summ, byfold, daily = [], [], []
    for (tag, H), g in lp.groupby(["pipeline", "H"], sort=False):
        x = xp[(xp.pipeline == tag) & (xp.H == H)]
        if x.empty: continue
        models = [best[(tag, H)]] if which == "best" else sorted(g.model.unique()) if which == "all" else [m for m in which if m in set(g.model)]
        y = np.log(meta[f"rv_fwd_{H}"].to_numpy() + L.EPS); b = np.log(meta[f"rv_{H}"].to_numpy() + L.EPS)
        for m in models:
            j = g[g.model == m].merge(x[["fold", "idx", "y_xgb"]], on=["fold", "idx"], how="inner")
            n_lin, n_x = int((g.model == m).sum()), len(x)
            i = j.idx.to_numpy(); pl, px = j.y_pred.to_numpy(), j.y_xgb.to_numpy()
            preds = {f: {"idx": d.idx.to_numpy(), "linear": d.y_pred.to_numpy(), "xgb": d.y_xgb.to_numpy()} for f, d in j.groupby("fold")}
            s = L.score(meta, H, preds, models=["linear", "xgb"]); s = s.assign(pipeline=tag, H=H, linear_model=m)
            byfold.append(s)
            fm = s.groupby("model")[["r2_vs_base", "rmse", "qlike", "spearman"]].mean()
            row = dict(pipeline=tag, H=H, linear_model=m, is_best_linear=m == best[(tag, H)], n_common=len(j), n_linear=n_lin, n_xgb=n_x,
                       r2_linear=fm.loc["linear", "r2_vs_base"], r2_xgb=fm.loc["xgb", "r2_vs_base"],
                       qlike_linear=fm.loc["linear", "qlike"], qlike_xgb=fm.loc["xgb", "qlike"])
            row["r2_gain_xgb"] = row["r2_xgb"] - row["r2_linear"]
            ll, lx = losses(y[i], pl), losses(y[i], px)
            for loss in ("mse", "qlike"):
                dd = daily_diff(day[i], A[i], ll[loss] - lx[loss]); r = dm_test(dd.to_numpy(), bw)
                row.update({f"{loss}_{k}": v for k, v in r.items()})
                row[f"{loss}_days_xgb_better"] = float((dd > 0).mean())
                daily.append(pd.DataFrame(dict(pipeline=tag, H=H, linear_model=m, loss=loss, day=dd.index, d=dd.to_numpy())))
            summ.append(row)
    S = pd.DataFrame(summ)
    for loss in ("mse", "qlike"):
        S[f"verdict_{loss}"] = np.select([S[f"{loss}_p"].isna(), S[f"{loss}_p"] >= 0.05, S[f"{loss}_mean_d"] > 0],
                                         ["not testable (no loss difference)", "no significant difference", "xgb better (5%)"], "linear better (5%)")
    return S, pd.concat(byfold, ignore_index=True), pd.concat(daily, ignore_index=True)

def make_dummy(meta, xp, path, seed=0):
    """Fake linear file with the agreed layout. 'dummy_noisy' = xgb + noise (xgb must win), 'dummy_same' = xgb (no difference),
    'ridge_pool' = xgb + larger noise (xgb and avg must both beat it; exercises the primary comparison),
    'dummy_base' = trailing-RV baseline (xgb must win clearly). ~3% of rows dropped to exercise the common-row logic."""
    rng = np.random.default_rng(seed); out = []
    for (tag, H), x in xp.groupby(["pipeline", "H"], sort=False):
        b = np.log(meta[f"rv_{H}"].to_numpy() + L.EPS)
        for m in ("dummy_noisy", "dummy_same", "dummy_base", "ridge_pool"):
            k = rng.random(len(x)) > 0.03; z = x[k]
            sd = {"dummy_noisy": 0.15, "ridge_pool": 0.30, "dummy_same": 0.0}.get(m, 0.0)
            yp = z.y_xgb.to_numpy() + rng.normal(0, sd, len(z)) * (sd > 0) if m != "dummy_base" else b[z.idx.to_numpy()]
            out.append(pd.DataFrame(dict(idx=z.idx.to_numpy(), fold=z.fold.to_numpy(), pipeline=tag, H=H, model=m, y_pred=yp)))
    d = pd.concat(out, ignore_index=True); d.to_parquet(path, index=False); return d

# -------------------------------------------------------------------------------------------------------------
# Primary comparison: pooled ridge_pool is the reference; "avg" = 0.5 xgb + 0.5 ridge_pool. Confidence intervals.
# -------------------------------------------------------------------------------------------------------------
PRIMARY_LINEAR = ("pooled", "ridge_pool")

def fixb_quantile(T, bw=FIXB_B, q=0.95):
    M = max(2, int(round(bw * T))); null = _fixb_null(T, M); return float(np.quantile(null, q))

def dm_pair(meta, H, j, ref="ref", alt="alt", bw=FIXB_B):
    """j: DataFrame with idx, fold, ref, alt (predictions of the log target) on common rows.
    d = loss(ref) - loss(alt): positive = alt better. Returns point estimates, DM test and 95% fixed-b CIs.
    The CI is for the mean daily loss difference; it is also given in R2-vs-baseline units by dividing by the mean daily
    baseline loss built the same way (asset-day mean, then mean over assets), i.e. a day-weighted R2 gain."""
    y = np.log(meta[f"rv_fwd_{H}"].to_numpy() + L.EPS); b = np.log(meta[f"rv_{H}"].to_numpy() + L.EPS)
    day = meta.timestamp.dt.normalize().to_numpy(); A = meta.asset.to_numpy(); i = j.idx.to_numpy()
    preds = {f: {"idx": d.idx.to_numpy(), ref: d[ref].to_numpy(), alt: d[alt].to_numpy()} for f, d in j.groupby("fold")}
    s = L.score(meta, H, preds, models=[ref, alt]); fm = s.groupby("model")[["r2_vs_base", "qlike"]].mean()
    out = dict(H=H, ref=ref, alt=alt, n_common=len(j), r2_ref=fm.loc[ref, "r2_vs_base"], r2_alt=fm.loc[alt, "r2_vs_base"],
               qlike_ref=fm.loc[ref, "qlike"], qlike_alt=fm.loc[alt, "qlike"])
    out["r2_gain"] = out["r2_alt"] - out["r2_ref"]
    lr, la = losses(y[i], j[ref].to_numpy()), losses(y[i], j[alt].to_numpy()); lb = losses(y[i], b[i])
    daily = []
    for loss in ("mse", "qlike"):
        dd = daily_diff(day[i], A[i], lr[loss] - la[loss]); r = dm_test(dd.to_numpy(), bw); T = r["T"]
        se = np.sqrt(_lrv(dd.to_numpy() - dd.mean(), r["M"]) / T); q = fixb_quantile(T, bw)
        out.update({f"{loss}_{k}": v for k, v in r.items()})
        out[f"{loss}_ci_lo"], out[f"{loss}_ci_hi"] = r["mean_d"] - q * se, r["mean_d"] + q * se
        out[f"{loss}_days_alt_better"] = float((dd > 0).mean())
        if loss == "mse":
            base = daily_diff(day[i], A[i], lb["mse"]).mean()
            out.update(r2gain_daily=r["mean_d"] / base, r2gain_ci_lo=out["mse_ci_lo"] / base, r2gain_ci_hi=out["mse_ci_hi"] / base)
        daily.append(pd.DataFrame(dict(H=H, ref=ref, alt=alt, loss=loss, day=dd.index, d=dd.to_numpy())))
    out["verdict_mse"] = ("not testable" if not np.isfinite(out["mse_p"]) else "no significant difference" if out["mse_p"] >= 0.05
                          else f"{alt} better (5%)" if out["mse_mean_d"] > 0 else f"{ref} better (5%)")
    return out, pd.concat(daily, ignore_index=True)

def primary_frame(lp, xp, H, xgb_pipeline="pooled", lin=PRIMARY_LINEAR):
    """common rows of xgb (given pipeline) and the reference linear model; adds avg = 0.5 xgb + 0.5 linear"""
    l = lp[(lp.pipeline == lin[0]) & (lp.H == H) & (lp.model == lin[1])][["fold", "idx", "y_pred"]].rename(columns={"y_pred": "ridge_pool"})
    x = xp[(xp.pipeline == xgb_pipeline) & (xp.H == H)][["fold", "idx", "y_xgb"]].rename(columns={"y_xgb": "xgb"})
    j = l.merge(x, on=["fold", "idx"], how="inner"); j["avg"] = 0.5 * j.xgb + 0.5 * j.ridge_pool
    return j

def compare_primary(meta, lp, xp, horizons=L.HORIZONS, xgb_pipelines=("pooled", "pooled+id", "pooled+id+norm", "per_asset")):
    """Primary: pooled xgb vs pooled ridge_pool, and avg vs pooled ridge_pool. Secondary rows: the other xgb pipelines
    vs pooled ridge_pool. Returns (table, daily series)."""
    rows, daily = [], []
    for H in horizons:
        for xpipe in xgb_pipelines:
            j = primary_frame(lp, xp, H, xpipe)
            if j.empty: continue
            pairs = [("ridge_pool", "xgb"), ("ridge_pool", "avg")] if xpipe == "pooled" else [("ridge_pool", "xgb")]
            for ref, alt in pairs:
                r, d = dm_pair(meta, H, j, ref, alt)
                rows.append(dict(xgb_pipeline=xpipe, primary=xpipe == "pooled", **r)); daily.append(d.assign(xgb_pipeline=xpipe))
    return pd.DataFrame(rows), pd.concat(daily, ignore_index=True)
