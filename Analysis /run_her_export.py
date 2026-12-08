"""Section 10 grid on her per-row export (model_linear/val_predictions_linear.parquet, commit 9eef8d2).

Part A. XGBoost on her new static pooled+id+norm: raw features + asset dummies; her group_scale() (verbatim) per asset on
         the NORMIDX columns, statistics from inner-train rows (tuning) or the fold's training window (final fit); assets with
         fewer than MIN_STAT_DAYS training days dropped exactly as in her fold_data(). Frozen pooled+id+norm settings from
         tuning_stage2.json (tuned on the rolling version), seed 0, same early stopping and refit rule. No global winsorize or
         imputation: XGBoost takes NaN as it does in every other set-up.
Part B. For 5 set-ups x 3 H: XGBoost vs her ridge_pool and avg (= 0.5 xgb + 0.5 ridge_pool) vs her ridge_pool, day-level DM
         (squared error and QLIKE, fixed-b), Holm within each H and loss over 10 tests. Our old "pooled+id+norm" XGBoost run is
         her "pooled+id+rollz"."""
import os, sys, json, time, argparse, numpy as np, pandas as pd, xgboost as xgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xgb_lib as L, xgb_compare as C, xgb_step6 as S6, her_static_norm as N

ap = argparse.ArgumentParser(); ap.add_argument("--skip-a", action="store_true")
ap.add_argument("--static-params", default=None, help="json file with a \"final\" dict: settings for static pooled+id+norm (default: frozen rollz settings)")
args = ap.parse_args()
OUT = f"{L.ROOT}/model_xgb"; t0 = time.time()
meta, fl, feats, Xraw, rblk, zc, Xz, zblk = L.load()
PIPES, PIPE_ROWS, off, SEASONED, assets = L.build_pipes(meta, feats, Xraw, rblk, zc, Xz, zblk)
A = meta.asset.to_numpy()
XID = PIPES["pooled+id"][0]
NORMIDX = np.where(np.isin(feats, fl.feature[fl.normalized].tolist()))[0]
PARAMS = json.load(open(f"{OUT}/tuning_stage2.json"))["final"]["pooled+id+norm"] if args.static_params is None else json.load(open(args.static_params))["final"]
print("static norm columns:", len(NORMIDX), "| params:", PARAMS, flush=True)

# ---------------------------------------------------------------- Part A
def fit_static(H, spec, seed=0):
    y, _ = L.target(meta, H, L.EPS, None)
    itr, iva, ts = L.split_rows(meta, y, spec)
    ok = N._enough_days(ts, itr, A); itr = itr[np.isin(A[itr], ok)]; iva = iva[np.isin(A[iva], ok)]
    if len(itr) < L.MIN_TRAIN or len(iva) == 0: return None
    iv = L.inner_mask(ts, itr)
    if iv is None or iv.sum() < 200: return None
    iin = itr[~iv]; iiv = itr[iv][np.isin(A[itr[iv]], N._enough_days(ts, iin, A))]
    p = {**L.FIXED, **PARAMS, "seed": seed}; tt = time.time()
    Xin, Xiv = N.group_scale(XID[iin], XID[iiv], A[iin], A[iiv], NORMIDX)
    dtr = xgb.QuantileDMatrix(Xin, y[iin], max_bin=L.FIXED["max_bin"], nthread=L.NTHREAD); dva = xgb.DMatrix(Xiv, y[iiv], nthread=L.NTHREAD)
    del Xin
    b = xgb.train(p, dtr, L.MAX_ROUNDS, evals=[(dva, "iv")], early_stopping_rounds=L.ES_ROUNDS, verbose_eval=False)
    nt_in = b.best_iteration + 1
    yt = np.log(meta[f"rv_fwd_{H}"].to_numpy() + L.EPS); bl = np.log(meta[f"rv_{H}"].to_numpy() + L.EPS)
    piv = b.predict(dva, iteration_range=(0, nt_in))
    r2_in = 1 - np.sum((yt[iiv] - piv)**2) / np.sum((yt[iiv] - bl[iiv])**2)
    del dtr, dva, b, Xiv
    n_refit = max(1, int(round(nt_in * len(itr) / len(iin))))
    Xtr, Xva = N.group_scale(XID[itr], XID[iva], A[itr], A[iva], NORMIDX)
    dfull = xgb.QuantileDMatrix(Xtr, y[itr], max_bin=L.FIXED["max_bin"], nthread=L.NTHREAD); del Xtr
    bst = xgb.train(p, dfull, n_refit); del dfull
    pred = bst.predict(xgb.DMatrix(Xva, nthread=L.NTHREAD))
    rec = dict(pipeline="pooled+id+norm (static)", H=H, n_train=len(itr), n_inner_train=len(iin), n_inner_val=len(iiv), n_val=len(iva),
               trees_inner=nt_in, trees_refit=n_refit, inner_r2_vs_base=r2_in, seconds=time.time() - tt)
    return iva, pred.astype(np.float64), rec

SP = f"{OUT}/val_predictions_static_norm.parquet"
if not args.skip_a:
    parts, recs = [], []
    for H in L.HORIZONS:
        for f, spec in L.FOLDS.items():
            r = fit_static(H, spec)
            if r is None: continue
            idx, pr, rec = r; rec["fold"] = f; recs.append(rec)
            parts.append(pd.DataFrame(dict(idx=idx, fold=f, pipeline="pooled+id+norm", H=H, xgb=pr)))
            print(f"A  H={H} {f}: trees {rec['trees_inner']}->{rec['trees_refit']}  inner R2 {rec['inner_r2_vs_base']:.4f}  {rec['seconds']:.0f}s", flush=True)
    pd.concat(parts).to_parquet(SP, index=False)
    pd.DataFrame(recs).to_csv(f"{OUT}/hyperparams_static_norm.csv", index=False)
    print(f"Part A done {(time.time()-t0)/60:.1f} min", flush=True)
XS = pd.read_parquet(SP)

# ---------------------------------------------------------------- Part B
HER = pd.read_parquet(f"{L.ROOT}/model_linear/val_predictions_linear.parquet", filters=[("model", "==", "ridge_pool")])
HER = HER.rename(columns={"y_pred": "ridge_pool"}).drop(columns="model")
XP = pd.read_parquet(f"{OUT}/val_predictions.parquet")
# our pipeline name for XGBoost -> her pipeline name for ridge_pool
MAP = {"per_asset": ("per_asset", XP), "pooled": ("pooled", XP), "pooled+id": ("pooled+id", XP),
       "pooled+id+rollz": ("pooled+id+norm", XP), "pooled+id+norm": ("pooled+id+norm", XS)}
HERFOLD = pd.read_csv(f"{L.ROOT}/model_linear/val_metrics_by_fold.csv")
REFIT = pd.read_parquet(f"{OUT}/ridge_pool_refit_predictions_PROVISIONAL.parquet").rename(columns={"y_pred": "ridge_pool"})
RR = pd.read_csv(f"{OUT}/val_metrics_by_fold_with_avg_PROVISIONAL.csv")

rows, daily, r2, chk = [], [], [], []
for H in L.HORIZONS:
    for tag, (xtag, src) in MAP.items():
        lin = HER[(HER.pipeline == tag) & (HER.H == H)][["idx", "fold", "ridge_pool"]]
        x = src[(src.pipeline == xtag) & (src.H == H)][["idx", "fold", "xgb"]]
        j = lin.merge(x, on=["fold", "idx"], how="inner"); j["avg"] = 0.5 * j.xgb + 0.5 * j.ridge_pool
        same = len(j) == len(lin) == len(x)
        for ref, alt in (("ridge_pool", "xgb"), ("ridge_pool", "avg")):
            o, dd = C.dm_pair(meta, H, j, ref=ref, alt=alt)
            rows.append(dict(pipeline=tag, xgb_run=xtag, n_ridge_rows=len(lin), n_xgb_rows=len(x), same_rows=same, **o)); daily.append(dd.assign(pipeline=tag))
        preds = {f: {"idx": d.idx.to_numpy(), **{m: d[m].to_numpy() for m in ("ridge_pool", "xgb", "avg")}} for f, d in j.groupby("fold")}
        s = L.score(meta, H, preds, models=["ridge_pool", "xgb", "avg"]); s.insert(0, "H", H); s.insert(0, "pipeline", tag); r2.append(s)
        # checks: her export reproduces her own fold scores; per-row gap to our provisional refit
        hs = HERFOLD[(HERFOLD.pipeline == tag) & (HERFOLD.H == H) & (HERFOLD.model == "ridge_pool")].set_index("fold").r2_vs_base
        mine = s[s.model == "ridge_pool"].set_index("fold").r2_vs_base
        rf_tag = {"pooled+id+rollz": "pooled+id+norm"}.get(tag, tag) if tag != "pooled+id+norm" else None
        for f in mine.index:
            c = dict(pipeline=tag, H=H, fold=f, r2_export=mine[f], r2_her_table=hs.get(f, np.nan))
            if rf_tag is not None:
                rf = REFIT[(REFIT.pipeline == rf_tag) & (REFIT.H == H) & (REFIT.fold == f)][["idx", "ridge_pool"]].rename(columns={"ridge_pool": "refit"})
                m2 = lin[lin.fold == f].merge(rf, on="idx")
                c.update(n_matched=len(m2), max_abs_pred_diff=float(np.abs(m2.ridge_pool - m2.refit).max()))
                ss = s[s.fold == f]
                rr = RR[(RR.pipeline == rf_tag) & (RR.H == H) & (RR.fold == f) & (RR.model == "ridge_pool")].r2_vs_base
                c["r2_refit"] = float(rr.iloc[0]) if len(rr) else np.nan
            chk.append(c)
        print(f"B  H={H} {tag}: rows ridge {len(lin)} xgb {len(x)} common {len(j)} same={same}  "
              f"export vs her table |diff| {np.nanmax(np.abs(mine.values - hs.reindex(mine.index).values)):.1e}", flush=True)

T = pd.DataFrame(rows)
for loss in ("mse", "qlike"):
    T[f"{loss}_p_holm"] = T.groupby("H")[f"{loss}_p"].transform(lambda p: S6.holm(p.to_numpy()))
T.to_csv(f"{OUT}/dm_grid.csv", index=False)
pd.concat(daily).to_csv(f"{OUT}/dm_grid_daily.csv", index=False)
RF = pd.concat(r2); RF.to_csv(f"{OUT}/val_metrics_by_fold_with_avg.csv", index=False)
RF.groupby(["pipeline", "H", "model"], sort=False)[["r2_vs_base", "qlike", "rmse"]].mean().reset_index().to_csv(f"{OUT}/val_summary_with_avg.csv", index=False)
pd.DataFrame(chk).to_csv(f"{OUT}/her_export_check.csv", index=False)
print(f"done {(time.time()-t0)/60:.1f} min", flush=True)
