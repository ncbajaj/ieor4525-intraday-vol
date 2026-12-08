"""Section 10 grid, PROVISIONAL: ridge_pool is refit with her verbatim code (linear_repro.py) until her per-row export arrives.
For every pipeline x H: XGBoost vs ridge_pool and avg (= 0.5 xgb + 0.5 ridge_pool) vs ridge_pool, both from the same pipeline,
on the rows both predict. Day-level DM (squared error and QLIKE, fixed-b) with 95% CIs; Holm within each H and loss over the
8 tests (4 pipelines x 2 comparisons). Also the R2 vs baseline grid with avg added."""
import os, sys, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xgb_lib as L, xgb_compare as C, xgb_step6 as S6, linear_repro as R

OUT = f"{L.ROOT}/model_xgb"; t0 = time.time()
meta, fl, feats, Xraw, rblk, zc, Xz, zblk = L.load()
PIPES, PIPE_ROWS, off, SEASONED, assets = L.build_pipes(meta, feats, Xraw, rblk, zc, Xz, zblk)
A = meta.asset.to_numpy()
XP = pd.read_parquet(f"{OUT}/val_predictions.parquet"); HER = pd.read_csv(f"{L.ROOT}/model_linear/val_metrics_by_fold.csv")

def ridge_preds(tag, H):
    """her run_unit() loop: per_asset = one run_linear per asset, predictions concatenated per fold"""
    X, names, blocks, offset, per_asset = PIPES[tag]
    units = [A == a for a in assets] if per_asset else [PIPE_ROWS.get(tag)]
    comb = {}
    for m in units:
        r = R.run_linear(meta, X, names, H, rows=m, offset=offset)
        if r is None: continue
        for k, p in r["preds"].items():
            comb.setdefault(k, {"idx": [], "ridge_pool": []}); comb[k]["idx"].append(p["idx"]); comb[k]["ridge_pool"].append(p["ridge_pool"])
    return {k: {kk: np.concatenate(v) for kk, v in c.items()} for k, c in sorted(comb.items())}

rows, daily, r2, chk, longp = [], [], [], [], []
for H in L.HORIZONS:
    for tag in PIPES:
        t = time.time(); rp = ridge_preds(tag, H)
        chk.append(S6.repro_check(meta, H, rp, tag, HER)); longp.append(S6.preds_long(rp, tag, H))
        lin = pd.concat([pd.DataFrame(dict(idx=p["idx"], fold=f, ridge_pool=p["ridge_pool"])) for f, p in rp.items()])
        x = XP[(XP.pipeline == tag) & (XP.H == H)][["idx", "fold", "xgb"]]
        j = lin.merge(x, on=["fold", "idx"], how="inner"); j["avg"] = 0.5 * j.xgb + 0.5 * j.ridge_pool
        n_lin, n_x = len(lin), len(x)
        for ref, alt in (("ridge_pool", "xgb"), ("ridge_pool", "avg")):
            o, dd = C.dm_pair(meta, H, j, ref=ref, alt=alt)
            rows.append(dict(pipeline=tag, n_ridge_rows=n_lin, n_xgb_rows=n_x, **o)); daily.append(dd.assign(pipeline=tag))
        preds = {f: {"idx": d.idx.to_numpy(), **{m: d[m].to_numpy() for m in ("ridge_pool", "xgb", "avg")}} for f, d in j.groupby("fold")}
        s = L.score(meta, H, preds, models=["ridge_pool", "xgb", "avg"]); s.insert(0, "H", H); s.insert(0, "pipeline", tag); r2.append(s)
        print(f"H={H} {tag}: rows ridge {n_lin} xgb {n_x} common {len(j)}  refit |diff| {chk[-1].abs_diff.max():.1e}  {time.time()-t:.0f}s", flush=True)

T = pd.DataFrame(rows)
for loss in ("mse", "qlike"):
    T[f"{loss}_p_holm"] = T.groupby("H")[f"{loss}_p"].transform(lambda p: S6.holm(p.to_numpy()))
T.insert(0, "status", "PROVISIONAL: ridge_pool refit with her code, rerun on her export")
T.to_csv(f"{OUT}/dm_grid_PROVISIONAL.csv", index=False)
pd.concat(daily).to_csv(f"{OUT}/dm_grid_daily_PROVISIONAL.csv", index=False)
RF = pd.concat(r2); RF.to_csv(f"{OUT}/val_metrics_by_fold_with_avg_PROVISIONAL.csv", index=False)
RF.groupby(["pipeline", "H", "model"], sort=False)[["r2_vs_base", "qlike", "rmse"]].mean().reset_index().to_csv(f"{OUT}/val_summary_with_avg_PROVISIONAL.csv", index=False)
pd.concat(chk).to_csv(f"{OUT}/ridge_pool_refit_check.csv", index=False)
pd.concat(longp).to_parquet(f"{OUT}/ridge_pool_refit_predictions_PROVISIONAL.parquet", index=False)
print(f"done {(time.time()-t0)/60:.1f} min; max refit |diff| {pd.concat(chk).abs_diff.max():.1e}")
