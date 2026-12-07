"""Step 4: plug XGBoost into the later sections of model.ipynb (breakdowns, per-asset R2, feature importance,
top-decile classification, leave-one-asset-out). Same helpers, same rows, same thresholds as model.ipynb."""
import time, numpy as np, pandas as pd, xgboost as xgb
import xgb_lib as L
from xgb_lib import EPS, FOLDS, HORIZONS, CLS_Q, FIXED, NTHREAD, MAX_ROUNDS, ES_ROUNDS

# ------------------------------------------------------------------------------------------------ prediction frames
def pred_frame(RAWPX, tag, H, lp=None):
    """idx, fold, xgb; when the linear file is there also ridge_pool (same pipeline) and avg = 0.5 xgb + 0.5 ridge_pool,
    on the rows both predict"""
    pv = pd.concat([pd.DataFrame(dict(idx=p["idx"], fold=f, xgb=p["xgb"])) for f, p in RAWPX[(tag, H)].items()], ignore_index=True)
    if lp is None: return pv
    l = lp[(lp.pipeline == tag) & (lp.H == H) & (lp.model == "ridge_pool")][["fold", "idx", "y_pred"]].rename(columns={"y_pred": "ridge_pool"})
    pv = pv.merge(l, on=["fold", "idx"], how="inner"); pv["avg"] = 0.5 * pv.xgb + 0.5 * pv.ridge_pool
    return pv

def breakdowns(meta, RAWPX, keys, lp=None, pipes=None):
    """keys: name -> key array over meta rows, {fold: array}, or callable(H) -> array. Returns {name: long table}"""
    out = {k: [] for k in keys}
    for (tag, H) in RAWPX:
        if pipes is not None and tag not in pipes: continue
        pv = pred_frame(RAWPX, tag, H, lp); models = [m for m in ("xgb", "ridge_pool", "avg") if m in pv]
        for name, key in keys.items():
            k = key(H) if callable(key) else key
            out[name].append(L.group_metrics(meta, H, pv, k, models).assign(pipeline=tag, H=H))
    return {k: pd.concat(v, ignore_index=True) for k, v in out.items()}

def filled_key(meta, H):
    ff = meta[f"fwd_filled_{H}"].to_numpy()
    return np.where(ff == 0, "no filled minute", np.where(ff >= H, "all filled", "some filled")).astype(object)

# ------------------------------------------------------------------------------------------------ feature importance
def model_path(model_dir, tag, H, fold, unit="ALL"): return f"{model_dir}/{tag}_H{H}_{fold}_{unit}.ubj"

def gain_importance(model_dir, tag, H, names, blocks, units=("ALL",)):
    """total gain per feature, as a share of the model's total gain; mean over folds (and units)"""
    rows = []
    for f in FOLDS:
        for u in units:
            b = xgb.Booster();
            try: b.load_model(model_path(model_dir, tag, H, f, u))
            except Exception: continue
            g = b.get_score(importance_type="total_gain"); v = np.array([g.get(f"f{i}", 0.0) for i in range(len(names))])
            rows.append(v / max(v.sum(), 1e-300))
    s = np.mean(rows, 0)
    return pd.DataFrame(dict(pipeline=tag, H=H, feature=names, block=blocks, gain_share=s, n_models=len(rows)))

def permutation_importance(meta, PIPES, PIPE_ROWS, RAWPX, model_dir, tag, H, seed=0, single=True):
    """Drop in validation R2 vs baseline when one feature (or one whole block) is shuffled across the validation month's rows.
    Diagnostic only: nothing is chosen with it. Mean and sd over the 4 folds."""
    X, names, blocks, offset, _ = PIPES[tag]; off = np.zeros(len(meta)) if offset is None else offset
    y = np.log(meta[f"rv_fwd_{H}"].to_numpy() + EPS); base = np.log(meta[f"rv_{H}"].to_numpy() + EPS)
    B = np.array(blocks); groups = {f"block:{b}": np.where(B == b)[0] for b in pd.unique(B)}
    if single: groups.update({n: np.array([i]) for i, n in enumerate(names)})
    rows = []
    for f, p in RAWPX[(tag, H)].items():
        bst = xgb.Booster(); bst.load_model(model_path(model_dir, tag, H, f)); bst.set_param({"nthread": NTHREAD})
        i = p["idx"]; Xv = np.ascontiguousarray(X[i]); yt, bl, o = y[i], base[i], off[i]
        mse_b = np.mean((yt - bl)**2); p0 = bst.inplace_predict(Xv) + o; mse0 = np.mean((yt - p0)**2)
        assert np.allclose(p0, p["xgb"], atol=1e-4), "saved model does not reproduce the stored predictions"
        rng = np.random.default_rng(seed); perm = rng.permutation(len(i))
        for g, cols in groups.items():
            saved = Xv[:, cols].copy(); Xv[:, cols] = saved[perm]
            mse = np.mean((yt - (bst.inplace_predict(Xv) + o))**2); Xv[:, cols] = saved
            rows.append(dict(fold=f, group=g, r2_drop=(mse - mse0) / mse_b))
    d = pd.DataFrame(rows).groupby("group").r2_drop.agg(["mean", "std"]).reset_index().rename(columns={"mean": "perm_r2_drop", "std": "perm_r2_drop_sd_folds"})
    return d.assign(pipeline=tag, H=H)

# ------------------------------------------------------------------------------------------------ classification
CLS_MCW = [1, 10, 100, 500]          # analogue of her CLS_C grid: the one knob chosen on the inner split, by log-loss

def _q90(rv, A, idx):
    """her threshold: each asset's 90th percentile of forward RV over the given rows; none if fewer than 500 rows"""
    return pd.Series(rv[idx]).groupby(A[idx]).agg(lambda s: s.quantile(CLS_Q) if len(s) >= 500 else np.nan)

def _labels(rv, A, idx, thr):
    t = thr.reindex(A[idx]).to_numpy(); k = np.isfinite(t)
    return idx[k], t[k], (rv[idx[k]] > t[k]).astype(int)

def run_classification_xgb(meta, X, H, params, reg_preds, folds=FOLDS, extra_preds=None, log=print):
    """Top-decile classifier, mirroring run_classification() in model.ipynb.
    Labels: rv_fwd_H above the asset's training-window 90th percentile (inner-train thresholds while tuning, full-training-window
    thresholds for the final model). XGBoost binary:logistic on all raw features (NaN left in) with the frozen regression settings;
    min_child_weight (hessian units differ from regression) chosen from CLS_MCW on the inner split by log-loss, trees by early
    stopping there, refit on the full window with trees x n_train / n_inner_train.
    Scores: p_xgb (probability), s_xgbreg = XGBoost regression forecast - log(threshold), s_base = trailing RV - log(threshold);
    extra_preds {name: RAWP-like {fold: {"idx", name}}} adds s_<name> the same way (ridge_pool, avg)."""
    rv = meta[f"rv_fwd_{H}"].to_numpy(); A = meta.asset.to_numpy(); lb = np.log(meta[f"rv_{H}"].to_numpy() + EPS); out = {}
    for k, spec in folds.items():
        t0 = time.time(); itr, iva, ts = L.split_rows(meta, rv, spec); iv = L.inner_mask(ts, itr)
        iin, tin, yin = _labels(rv, A, itr[~iv], _q90(rv, A, itr[~iv])); iiv, tiv, yiv = _labels(rv, A, itr[iv], _q90(rv, A, itr[~iv]))
        dtr = xgb.QuantileDMatrix(X[iin], yin, max_bin=FIXED["max_bin"], nthread=NTHREAD); dva = xgb.DMatrix(X[iiv], yiv, nthread=NTHREAD)
        best = None
        for mcw in CLS_MCW:
            p = {**FIXED, **params, "min_child_weight": mcw, "objective": "binary:logistic", "eval_metric": "logloss"}
            b = xgb.train(p, dtr, MAX_ROUNDS, evals=[(dva, "iv")], early_stopping_rounds=ES_ROUNDS, verbose_eval=False)
            if best is None or b.best_score < best[0]: best = (b.best_score, mcw, b.best_iteration + 1)
        del dtr, dva
        ll, mcw, nt = best
        jtr, ttr, ytr = _labels(rv, A, itr, _q90(rv, A, itr)); jva, tva, yva = _labels(rv, A, iva, _q90(rv, A, itr))
        n_refit = max(1, int(round(nt * len(jtr) / len(iin))))
        p = {**FIXED, **params, "min_child_weight": mcw, "objective": "binary:logistic", "eval_metric": "logloss"}
        bst = xgb.train(p, xgb.QuantileDMatrix(X[jtr], ytr, max_bin=FIXED["max_bin"], nthread=NTHREAD), n_refit)
        prob = bst.inplace_predict(X[jva])
        rp = pd.Series(reg_preds[k]["xgb"], index=reg_preds[k]["idx"]).reindex(jva).to_numpy()
        df = pd.DataFrame(dict(idx=jva, label=yva, p_xgb=prob, s_xgbreg=rp - np.log(tva + EPS), s_base=lb[jva] - np.log(tva + EPS),
                               mcw=mcw, trees_inner=nt, trees_refit=n_refit, inner_logloss=ll))
        for name, pr in (extra_preds or {}).items():
            if k in pr: df[f"s_{name}"] = pd.Series(pr[k][name], index=pr[k]["idx"]).reindex(jva).to_numpy() - np.log(tva + EPS)
        out[k] = df
        log(f"  H={H} {k}: min_child_weight={mcw} trees {nt}->{n_refit}  inner logloss {ll:.4f}  {time.time()-t0:.0f}s")
    return out

# ------------------------------------------------------------------------------------------------ leave one asset out
def loao_one(meta, X, H, params, a, offset=None, keep=None, log=None):
    """train on the other assets (inner split, early stopping, refit with scaled trees), predict asset a's validation months"""
    A = meta.asset.to_numpy(); keep = np.ones(len(A), bool) if keep is None else keep; parts = []
    for f, spec in FOLDS.items():
        r = L.fit_unit(meta, X, H, spec, params, rows=(A != a) & keep, va_rows=(A == a) & keep, offset=offset)
        if r is None or len(r["idx"]) == 0: continue
        parts.append(pd.DataFrame(dict(idx=r["idx"], fold=f, xgb=r["xgb"], trees_refit=r["rec"]["trees_refit"])))
    return pd.concat(parts, ignore_index=True) if parts else None
