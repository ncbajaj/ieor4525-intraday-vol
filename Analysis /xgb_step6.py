"""Step 6: follow-up experiments (H = 15 unless stated; pooled pipeline unless stated).

A. Day-level moving-block bootstrap of the PR-AUC difference: XGBoost regression ranking vs ridge_pool ranking (H = 5/15/30).
B. Block-ablation retrain of XGBoost with day-level DM against the full model, Holm-corrected across blocks.
C. SHAP by block: TreeSHAP for XGBoost, linear SHAP for ridge_pool (pooled and pooled+id+norm).
D. SHAP interaction values for XGBoost (2,000 validation rows per fold): top pairs, block x block, asset-ID collapsed.
E. Port the top-k pairs (chosen on each fold's inner split only) into ridge_pool as product terms, refit, DM.

Rules as before: every choice uses the inner split only; the validation months are only scored; the test month is never read.
ridge_pool is refit with her own code (linear_repro.py, verbatim copy) where an experiment needs its coefficients or a refit.
Its predictions reproduce her published val_metrics_by_fold.csv to 1e-8; they are provisional until her own export arrives."""
import time, numpy as np, pandas as pd, xgboost as xgb
import xgb_lib as L, xgb_step4 as S4, xgb_compare as C, linear_repro as R
from xgb_lib import EPS, FOLDS, NTHREAD, FIXED, MAX_ROUNDS, ES_ROUNDS

BLOCK_ORDER = ["price", "daily", "calendar", "activity", "liquidity", "cross", "quote", "orderflow"]

def holm(p):
    """Holm step-down adjusted p-values"""
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj

# ----------------------------------------------------------------------------------------------------- ridge_pool refit
def ridge_repro(meta, PIPES, PIPE_ROWS, tag, H, keep_fit=False):
    """her run_linear() on her pipeline; returns {fold: {"idx", "ridge_pool"}} and, if asked, coefficients and the
    preprocessed validation matrices (training-window winsorize / standardize / impute, as in her prep())"""
    X, names, blocks, offset, _ = PIPES[tag]
    r = R.run_linear(meta, X, names, H, rows=PIPE_ROWS.get(tag), offset=offset)
    out = dict(preds={k: {"idx": p["idx"], "ridge_pool": p["ridge_pool"]} for k, p in r["preds"].items()})
    if keep_fit:
        out.update(coef={k: r["fits"][k]["B"]["ridge_pool"] for k in r["fds"]}, Xva={k: r["fds"][k]["Xva"] for k in r["fds"]},
                   pool={k: r["fits"][k]["pool"] for k in r["fds"]}, lam={k: r["fits"][k]["lam_pool"] for k in r["fds"]})
    return out

def repro_check(meta, H, preds, tag, her_csv):
    s = L.score(meta, H, preds, models=["ridge_pool"]); s = s[s.model == "ridge_pool"][["fold", "r2_vs_base", "rmse"]]
    h = her_csv[(her_csv.pipeline == tag) & (her_csv.H == H) & (her_csv.model == "ridge_pool")][["fold", "r2_vs_base", "rmse"]]
    m = s.merge(h, on="fold", suffixes=("_refit", "_hers")); m.insert(0, "H", H); m.insert(0, "pipeline", tag)
    m["abs_diff"] = (m.r2_vs_base_refit - m.r2_vs_base_hers).abs()
    return m

def preds_long(preds, tag, H, model="ridge_pool"):
    return pd.concat([pd.DataFrame(dict(idx=p["idx"], fold=f, pipeline=tag, H=H, model=model, y_pred=p[model])) for f, p in preds.items()],
                     ignore_index=True)

def xgb_preds(xp, tag, H):
    """{fold: DataFrame(idx, xgb)} from val_predictions.parquet"""
    d = xp[(xp.pipeline == tag) & (xp.H == H)]
    return {f: g[["idx", "xgb"]].reset_index(drop=True) for f, g in d.groupby("fold")}

# ----------------------------------------------------------------------------------------------------- A. PR-AUC bootstrap
def _ap_prep(score, label):
    o = np.argsort(-score, kind="mergesort"); s = score[o]
    return o, label[o].astype(float), np.r_[s[1:] != s[:-1], True]

def _ap_w(y, last, w):
    """weighted average precision, identical to sklearn's average_precision_score at w = 1 (ties grouped by threshold)"""
    tp = np.cumsum(w * y)[last]; fp = np.cumsum(w * (1 - y))[last]
    if tp[-1] <= 0: return np.nan
    prec = tp / np.maximum(tp + fp, 1e-300); rec = tp / tp[-1]
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))

def ap_plain(score, label):
    o, y, last = _ap_prep(score, label); return _ap_w(y, last, np.ones(len(o)))

def cls_frame(meta, H, scores, folds=FOLDS):
    """labels exactly as in her run_classification (training-window q90 per asset, >= 500 rows) and ranking scores
    s = forecast - log(threshold), her s_reg. scores: name -> {fold: DataFrame(idx, <name>)}"""
    rv = meta[f"rv_fwd_{H}"].to_numpy(); A = meta.asset.to_numpy(); out = {}
    for k, spec in folds.items():
        itr, iva, ts = L.split_rows(meta, rv, spec)
        j, t, y = S4._labels(rv, A, iva, S4._q90(rv, A, itr))
        d = pd.DataFrame(dict(idx=j, label=y, thr=t))
        for name, sc in scores.items():
            v = sc[k].set_index("idx")[name].reindex(j).to_numpy(); d[name] = v - np.log(t + EPS)
        out[k] = d.dropna().reset_index(drop=True)
    return out

def pr_auc_bootstrap(meta, H, frames, a="xgb", b="ridge_pool", n_rep=2000, block=5, seed=0):
    """moving-block bootstrap over trading days (blocks of `block` days), done inside each validation month; the statistic
    is the 4-fold mean of AP(a) - AP(b), as in the report's 4-fold means. Percentile 95% CI."""
    day_all = meta.timestamp.dt.normalize().to_numpy(); rng = np.random.default_rng(seed); prep = {}
    for k, d in frames.items():
        dd = day_all[d.idx.to_numpy()]; u, di = np.unique(dd, return_inverse=True)
        lab = d.label.to_numpy()
        prep[k] = dict(T=len(u), di=di, A=_ap_prep(d[a].to_numpy(), lab), B=_ap_prep(d[b].to_numpy(), lab))
    def stat(wfun):
        ra, rb = [], []
        for k, p in prep.items():
            w = wfun(k, p)
            for key, acc in (("A", ra), ("B", rb)):
                o, y, last = p[key]; acc.append(_ap_w(y, last, w[o]))
        return np.mean(ra), np.mean(rb)
    ap_a, ap_b = stat(lambda k, p: np.ones(len(p["di"])))
    reps = np.empty((n_rep, 2))
    for r in range(n_rep):
        def wfun(k, p):
            T = p["T"]; nb = int(np.ceil(T / block)); st = rng.integers(0, T - block + 1, nb)
            days = (st[:, None] + np.arange(block)[None, :]).ravel()[:T]
            return np.bincount(days, minlength=T).astype(float)[p["di"]]
        reps[r] = stat(wfun)
    dif = reps[:, 0] - reps[:, 1]
    return dict(H=H, ap_xgb_reg=ap_a, ap_ridge_pool=ap_b, diff=ap_a - ap_b, ci_lo=float(np.quantile(dif, 0.025)),
                ci_hi=float(np.quantile(dif, 0.975)), boot_sd=float(dif.std(ddof=1)),
                p_boot=float(min(1.0, 2 * min((dif <= 0).mean(), (dif >= 0).mean()))), n_rep=n_rep, block_days=block,
                days=int(sum(p["T"] for p in prep.values())), rows=int(sum(len(p["di"]) for p in prep.values()))), reps

# ----------------------------------------------------------------------------------------------------- B. block ablation
def ablation(meta, PIPES, H, params, xfull, blocks=BLOCK_ORDER, tag="pooled", her_ab=None, log=print):
    """retrain XGBoost (same frozen settings, inner-split early stopping, scaled refit) without one block at a time;
    day-level DM vs the full model on the same rows; Holm across blocks (MSE and QLIKE separately)"""
    X, names, bl, offset, _ = PIPES[tag]; B = np.array(bl); rows, daily, preds = [], [], []
    full = pd.concat([d.assign(fold=f) for f, d in xfull.items()], ignore_index=True).rename(columns={"xgb": "full"})
    for b in blocks:
        t0 = time.time(); keep = np.where(B != b)[0]; Xs = np.ascontiguousarray(X[:, keep]); parts = []
        for f, spec in FOLDS.items():
            r = L.fit_unit(meta, Xs, H, spec, params, offset=offset)
            parts.append(pd.DataFrame(dict(idx=r["idx"], fold=f, abl=r["xgb"], trees_refit=r["rec"]["trees_refit"])))
        del Xs
        a = pd.concat(parts, ignore_index=True); j = full.merge(a[["idx", "fold", "abl"]], on=["fold", "idx"], how="inner")
        assert len(j) == len(full) == len(a), "ablation rows differ from the full model's rows"
        o, dd = C.dm_pair(meta, H, j, ref="full", alt="abl")
        rows.append(dict(block=b, n_feat=len(keep), trees_refit_mean=a.groupby("fold").trees_refit.first().mean(), **o,
                         seconds=time.time() - t0))
        daily.append(dd.assign(block=b)); preds.append(a.assign(block=b))
        log(f"  - {b}: R2 {o['r2_ref']:.4f} -> {o['r2_alt']:.4f}  p_mse {o['mse_p']:.4f}  {time.time()-t0:.0f}s")
    T = pd.DataFrame(rows)
    T["r2_loss"] = T.r2_ref - T.r2_alt
    T["mse_p_holm"] = holm(T.mse_p); T["qlike_p_holm"] = holm(T.qlike_p)
    if her_ab is not None:
        h = her_ab[(her_ab.pipeline == tag) & (her_ab.H == H) & (her_ab.model == "ridge")].set_index("set").r2_vs_base
        T["ridge_all_r2_loss_her_ablation"] = [h["all"] - h.get(f"- {b}", np.nan) for b in T.block]
    return T, pd.concat(daily, ignore_index=True), pd.concat(preds, ignore_index=True)

# ----------------------------------------------------------------------------------------------------- C. SHAP by block
def _onehot(groups):
    u = list(pd.unique(np.asarray(groups))); G = np.zeros((len(groups), len(u)))
    G[np.arange(len(groups)), [u.index(g) for g in groups]] = 1
    return u, G

def shap_groups(names, blocks):
    """blocks, with the cross block split into market-wide mkt_* features and the rest"""
    return [("cross: mkt_*" if b == "cross" and n.startswith("mkt_") else "cross: other" if b == "cross" else b) for n, b in zip(names, blocks)]

def tree_shap_blocks(meta, PIPES, tag, H, model_dir, xpf, chunk=40000):
    """TreeSHAP (xgboost pred_contribs, path-dependent) on every validation row; mean |sum of SHAP within group| and mean |SHAP|
    per feature. Checks that contributions add up to the stored prediction."""
    X, names, blocks, offset, _ = PIPES[tag]; g = shap_groups(names, blocks); u, G = _onehot(g)
    off = np.zeros(len(meta)) if offset is None else offset; accg = np.zeros(len(u)); accf = np.zeros(len(names)); n = 0
    for f, d in xpf.items():
        bst = xgb.Booster(); bst.load_model(S4.model_path(model_dir, tag, H, f)); bst.set_param({"nthread": NTHREAD})
        idx = d.idx.to_numpy(); pr = d.xgb.to_numpy()
        for s in range(0, len(idx), chunk):
            i = idx[s:s + chunk]; c = bst.predict(xgb.DMatrix(X[i], nthread=NTHREAD), pred_contribs=True)
            assert np.allclose(c.sum(1) + off[i], pr[s:s + chunk], atol=2e-3), "SHAP values do not add up to the prediction"
            c = c[:, :-1].astype(np.float64); accg += np.abs(c @ G).sum(0); accf += np.abs(c).sum(0); n += len(i)
    return u, accg / n, accf / n

def linear_shap_blocks(names, blocks, coef, Xva):
    """linear SHAP with the training-window mean as background: phi_j = beta_j (x_j - mean_train x_j); her prep() centres every
    column on the training mean, so phi_j = beta_j * x_j on the preprocessed validation rows"""
    g = shap_groups(names, blocks); u, G = _onehot(g); accg = np.zeros(len(u)); accf = np.zeros(len(names)); n = 0
    for k in coef:
        b = coef[k]; Z = Xva[k]
        for s in range(0, len(Z), 40000):
            phi = Z[s:s + 40000].astype(np.float64) * b[None, :]; accg += np.abs(phi @ G).sum(0); accf += np.abs(phi).sum(0); n += len(phi)
    return u, accg / n, accf / n

def shap_compare(names, blocks, tree, lin, tag, H):
    (ut, gt, ft), (ul, gl, fl) = tree, lin
    t = pd.DataFrame(dict(group=ut, xgb=gt)).merge(pd.DataFrame(dict(group=ul, ridge_pool=gl)), on="group", how="outer").fillna(0)
    t["xgb_share"] = t.xgb / t.xgb.sum(); t["ridge_pool_share"] = t.ridge_pool / t.ridge_pool.sum()
    t.insert(0, "H", H); t.insert(0, "pipeline", tag)
    fe = pd.DataFrame(dict(pipeline=tag, H=H, feature=names, block=blocks, group=shap_groups(names, blocks), xgb=ft, ridge_pool=fl))
    return t.sort_values("xgb", ascending=False), fe

# ----------------------------------------------------------------------------------------------------- D. interactions
def interaction_stats(bst, Xs, names, blocks, chunk=250, iteration_range=(0, 0)):
    """mean |phi_ij| over rows (feature level), plus block x block (groups as shap_groups) and an asset-ID-collapsed view
    (all id_* columns summed into one 'asset_id' input before taking absolute values)"""
    M = len(names); g = shap_groups(names, blocks); u, G = _onehot(g)
    ids = np.array([b == "asset_id" for b in blocks]); keep = np.where(~ids)[0]
    F = np.zeros((M, M)); Bk = np.zeros((len(u), len(u))); Aid = np.zeros(len(keep) + 1) if ids.any() else None; n = 0
    for s in range(0, len(Xs), chunk):
        I = bst.predict(xgb.DMatrix(Xs[s:s + chunk], nthread=NTHREAD), pred_interactions=True, iteration_range=iteration_range)[:, :M, :M].astype(np.float64)
        F += np.abs(I).sum(0)
        T = I @ G; Bk += np.abs(np.einsum("ia,rib->rab", G, T)).sum(0)
        if Aid is not None:
            r = I[:, ids, :].sum(1)                               # rows x M: asset_id (collapsed) with each input
            Aid[:-1] += np.abs(r[:, keep]).sum(0); Aid[-1] += np.abs(r[:, ids].sum(1)).sum(0)
        n += len(I)
    return dict(F=F / n, B=Bk / n, groups=u, aid=None if Aid is None else Aid / n, keep=keep)

def top_pairs(F, names, blocks, k=20):
    """pair strength = mean|phi_ij| + mean|phi_ji| (the pair's total interaction effect); upper triangle only"""
    iu = np.triu_indices(len(names), 1); v = (F + F.T)[iu]; o = np.argsort(-v)
    tot = v.sum(); rows = []
    for r, q in enumerate(o[:k] if k else o):
        i, j = iu[0][q], iu[1][q]
        rows.append(dict(rank=r + 1, f1=names[i], f2=names[j], block1=blocks[i], block2=blocks[j], i=i, j=j, strength=v[q], share=v[q] / tot))
    return pd.DataFrame(rows)

def collapsed_id_ranking(st, names, blocks):
    """ranking where the 16 asset dummies count as one input 'asset_id': feature-feature pairs among non-id inputs plus
    asset_id x feature pairs (strength = 2 mean|sum_id phi_id,j|)"""
    keep = st["keep"]; F = st["F"][np.ix_(keep, keep)]; nm = [names[i] for i in keep]; bl = [blocks[i] for i in keep]
    t = top_pairs(F, nm, bl, k=0)[["f1", "f2", "block1", "block2", "strength"]]
    a = pd.DataFrame(dict(f1="asset_id", f2=nm, block1="asset_id", block2=bl, strength=2 * st["aid"][:-1]))
    t = pd.concat([t, a], ignore_index=True).sort_values("strength", ascending=False).reset_index(drop=True)
    t.insert(0, "rank", np.arange(1, len(t) + 1)); t["share"] = t.strength / t.strength.sum()
    return t

def interactions(meta, PIPES, tag, H, model_dir, xpf, n_rows=2000, seed=0, log=print):
    X, names, blocks, offset, _ = PIPES[tag]; acc = None; rng = np.random.default_rng(seed)
    for f, d in xpf.items():
        t0 = time.time(); bst = xgb.Booster(); bst.load_model(S4.model_path(model_dir, tag, H, f)); bst.set_param({"nthread": NTHREAD})
        i = np.sort(rng.choice(d.idx.to_numpy(), n_rows, replace=False))
        st = interaction_stats(bst, X[i], names, blocks)
        if acc is None: acc = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in st.items()}
        else:
            for k in ("F", "B", "aid"):
                if st[k] is not None: acc[k] += st[k]
        log(f"  {tag} {f}: {time.time()-t0:.0f}s")
    for k in ("F", "B", "aid"):
        if acc[k] is not None: acc[k] = acc[k] / len(xpf)
    return acc

# ----------------------------------------------------------------------------------------------------- E. port pairs
def fit_aug(fd, nbase, k):
    """her fit_fold() for ridge_pool, with k product columns appended after the nbase original columns: the Lasso pool is chosen
    on the original columns only (identical to hers), the products are always added, and lambda is re-chosen on the inner split.
    Also returns her plain ridge_pool from the same fold data, as a check."""
    fi, ft, p = fd["fit"]["in"], fd["fit"]["tr"], fd["p"]; base = np.arange(nbase); P = np.arange(nbase, nbase + k)
    alphas = np.abs(fi["q"][base]).max() * np.logspace(0, R.ALPHA_LO, R.N_ALPHA)
    Cin = R.lpath(fi, base, alphas); mse_iv = R.sse(fd["ev"]["iv"], Cin, base) / fd["ev"]["iv"]["n"]
    ia = int(np.where(mse_iv <= mse_iv.min() * (1 + R.TOL_PCT / 100))[0][0]); Ctr = R.lpath(ft, base, alphas)
    pool_in = np.where(Cin[:, ia] != 0)[0]; pool = np.where(Ctr[:, ia] != 0)[0]
    tune = lambda S: int(np.argmin(R.sse(fd["ev"]["iv"], R.ridge_B(fi, S, R.RIDGE_GRID), S))) if len(S) else 0
    j0 = tune(pool_in); Sin = np.r_[pool_in, P]; S = np.r_[pool, P]; j1 = tune(Sin)
    return dict(B_base=R.full_beta(p, pool, R.ridge_B(ft, pool, [R.RIDGE_GRID[j0]])[:, 0]),
                B_aug=R.full_beta(p, S, R.ridge_B(ft, S, [R.RIDGE_GRID[j1]])[:, 0]),
                lam_base=R.RIDGE_GRID[j0], lam_aug=R.RIDGE_GRID[j1], n_pool=len(pool))

def port_pairs(meta, PIPES, PIPE_ROWS, tag, H, params, k=20, n_rows=2000, seed=0, log=print):
    """per fold: XGBoost fit on inner-train with early stopping on inner-validation; SHAP interactions on n_rows inner-validation
    rows; top-k pairs; products x_i * x_j of the raw pipeline columns appended; ridge_pool refit (her code). The validation
    month is not used for anything but scoring."""
    X, names, blocks, offset, _ = PIPES[tag]; rows = PIPE_ROWS.get(tag); y, off = R.target(meta, H, EPS, offset)
    preds, pairs, recs = {}, [], []
    for f, spec in FOLDS.items():
        t0 = time.time(); s = L.inner_split(meta, X, H, spec, rows, offset)
        dtr = xgb.QuantileDMatrix(X[s["iin"]], y[s["iin"]], max_bin=FIXED["max_bin"], nthread=NTHREAD)
        dva = xgb.DMatrix(X[s["iiv"]], y[s["iiv"]], nthread=NTHREAD)
        b = xgb.train({**FIXED, **params}, dtr, MAX_ROUNDS, evals=[(dva, "iv")], early_stopping_rounds=ES_ROUNDS, verbose_eval=False)
        nt = b.best_iteration + 1; del dtr, dva
        sub = np.sort(np.random.default_rng(seed).choice(s["iiv"], n_rows, replace=False))
        st = interaction_stats(b, X[sub], names, blocks, iteration_range=(0, nt))
        tp = top_pairs(st["F"], names, blocks, k).assign(fold=f); pairs.append(tp)
        Pm = np.column_stack([X[:, i] * X[:, j] for i, j in zip(tp.i, tp.j)]).astype(np.float32)
        Xa = np.hstack([X, Pm]); del Pm
        fd = R.build_folds(meta, Xa, y, folds={f: spec}, rows=rows)[f]; del Xa
        fa = fit_aug(fd, X.shape[1], len(tp)); iva = fd["iva"]
        preds[f] = dict(idx=iva, ridge_pool=R.pred(fd, fa["B_base"]) + off[iva], ridge_pairs=R.pred(fd, fa["B_aug"]) + off[iva])
        recs.append(dict(pipeline=tag, H=H, fold=f, trees_inner=nt, n_pool=fa["n_pool"], lam_base=fa["lam_base"], lam_aug=fa["lam_aug"],
                         seconds=time.time() - t0))
        log(f"  {tag} {f}: trees {nt}, pool {fa['n_pool']}, lambda {fa['lam_base']:.2g} -> {fa['lam_aug']:.2g}, {time.time()-t0:.0f}s")
        del fd
    return preds, pd.concat(pairs, ignore_index=True), pd.DataFrame(recs)

def port_eval(meta, H, preds, xpf, tag):
    """R2, DM and CIs: ridge_pool vs ridge_pairs, ridge_pool vs xgb, ridge_pairs vs xgb; gap closed; same on the open and in
    high vol; top-decile AP"""
    j = pd.concat([pd.DataFrame(dict(idx=p["idx"], fold=f, ridge_pool=p["ridge_pool"], ridge_pairs=p["ridge_pairs"])) for f, p in preds.items()])
    x = pd.concat([d.assign(fold=f) for f, d in xpf.items()]); j = j.merge(x, on=["fold", "idx"], how="inner")
    dm = []
    for ref, alt in (("ridge_pool", "ridge_pairs"), ("ridge_pool", "xgb"), ("ridge_pairs", "xgb")):
        o, _ = C.dm_pair(meta, H, j[["idx", "fold", ref, alt]], ref=ref, alt=alt); dm.append(dict(pipeline=tag, **o))
    dm = pd.DataFrame(dm)
    r2 = dm.set_index(["ref", "alt"]); g0 = r2.loc[("ridge_pool", "xgb"), "r2_gain"]; g1 = r2.loc[("ridge_pool", "ridge_pairs"), "r2_gain"]
    seg = L.tod_segment(meta); reg, _ = L.regime_labels(meta)
    models = ["ridge_pool", "ridge_pairs", "xgb"]
    parts = [L.group_metrics(meta, H, j, seg, models).assign(split="time of day"),
             L.group_metrics(meta, H, j.sort_values("fold"), reg, models).assign(split="regime")]
    gm = pd.concat(parts).query("model != 'baseline'").pivot_table(index=["split", "group"], columns="model", values="r2_vs_base")
    gm["gap_xgb_minus_ridge"] = gm.xgb - gm.ridge_pool; gm["gain_pairs"] = gm.ridge_pairs - gm.ridge_pool
    gm["share_closed"] = gm.gain_pairs / gm.gap_xgb_minus_ridge
    fr = cls_frame(meta, H, {m: {f: d[["idx", m]] for f, d in j.groupby("fold")} for m in models})
    ap = {m: np.mean([ap_plain(d[m].to_numpy(), d.label.to_numpy()) for d in fr.values()]) for m in models}
    summ = dict(pipeline=tag, H=H, r2_ridge_pool=r2.loc[("ridge_pool", "xgb"), "r2_ref"], r2_ridge_pairs=r2.loc[("ridge_pool", "ridge_pairs"), "r2_alt"],
                r2_xgb=r2.loc[("ridge_pool", "xgb"), "r2_alt"], gap_xgb_minus_ridge=g0, gain_pairs=g1, share_closed=g1 / g0 if g0 != 0 else np.nan,
                **{f"ap_{m}": v for m, v in ap.items()})
    return pd.DataFrame([summ]), dm, gm.reset_index().assign(pipeline=tag, H=H), j
