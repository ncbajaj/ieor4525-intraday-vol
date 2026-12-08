"""Runs the step 6 experiments in order and writes everything to model_xgb/ (or a scratch folder with --smoke).
Each part writes model_xgb/step6_status/<part>.done ("ok" or the error) so a failed part does not stop the others.
Usage: python run_step6.py [--smoke] [--parts A,B,C,D,E] [--out DIR]"""
import os, sys, json, time, argparse, traceback, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xgb_lib as L, xgb_step6 as S6

ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--parts", default="A,B,C,D,E")
ap.add_argument("--out", default=None); a = ap.parse_args()
OUT = a.out or f"{L.ROOT}/model_xgb"; MD = f"{L.ROOT}/model_xgb/models"; ST = f"{OUT}/step6_status"; os.makedirs(ST, exist_ok=True)
SM = a.smoke; H = 15
LOG = open(f"{OUT}/step6_log.txt", "a")
def log(*x):
    s = " ".join(str(v) for v in x); print(s, flush=True); LOG.write(time.strftime("%H:%M:%S ") + s + "\n"); LOG.flush()

t0 = time.time()
meta, fl, feats, Xraw, rblk, zc, Xz, zblk = L.load()
PIPES, PIPE_ROWS, off, SEASONED, assets = L.build_pipes(meta, feats, Xraw, rblk, zc, Xz, zblk)
PAR = json.load(open(f"{L.ROOT}/xgb_params.json"))["params"]
XP = pd.read_parquet(f"{L.ROOT}/model_xgb/val_predictions.parquet")
HER = pd.read_csv(f"{L.ROOT}/model_linear/val_metrics_by_fold.csv")
HER_CLS = pd.read_csv(f"{L.ROOT}/model_linear/classification_metrics.csv"); MY_CLS = pd.read_csv(f"{L.ROOT}/model_xgb/classification_metrics.csv")
log(f"=== step 6 start (smoke={SM}) rows={len(meta)} load {time.time()-t0:.0f}s")

def part(name, fn):
    t = time.time(); log(f"--- part {name} start")
    try:
        fn(); msg = "ok"
    except Exception:
        msg = traceback.format_exc(); log(msg)
    open(f"{ST}/{name}.done", "w").write(f"{msg}\nminutes={(time.time()-t)/60:.1f}\n"); log(f"--- part {name} {msg.splitlines()[0]} {(time.time()-t)/60:.1f} min")

def mean_cls(df, scorer, Hh):
    d = df[(df.scorer == scorer) & (df.H == Hh) & df.fold.str.startswith("fold")]; return d.pr_auc.mean()

# ------------------------------------------------------------------------------------------------- A
def run_A():
    res, chk, longp = [], [], []
    for Hh in ([15] if SM else L.HORIZONS):
        rp = S6.ridge_repro(meta, PIPES, PIPE_ROWS, "pooled", Hh)["preds"]
        chk.append(S6.repro_check(meta, Hh, rp, "pooled", HER)); longp.append(S6.preds_long(rp, "pooled", Hh))
        fr = S6.cls_frame(meta, Hh, {"xgb": S6.xgb_preds(XP, "pooled", Hh),
                                     "ridge_pool": {f: pd.DataFrame(dict(idx=p["idx"], ridge_pool=p["ridge_pool"])) for f, p in rp.items()}})
        r, reps = S6.pr_auc_bootstrap(meta, Hh, fr, n_rep=50 if SM else 2000)
        r.update(check_ap_xgb_reg_step4=mean_cls(MY_CLS, "xgb regression forecast", Hh), check_ap_ridge_her_report=mean_cls(HER_CLS, "regression forecast", Hh))
        res.append(r); log(f"  H={Hh}: AP xgb {r['ap_xgb_reg']:.4f} ridge {r['ap_ridge_pool']:.4f} diff {r['diff']:+.4f} CI [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]"
                           f" | checks {r['check_ap_xgb_reg_step4']:.4f} / {r['check_ap_ridge_her_report']:.4f}")
        pd.DataFrame(reps, columns=["ap_xgb_reg", "ap_ridge_pool"]).assign(H=Hh).to_csv(f"{OUT}/pr_auc_bootstrap_reps_H{Hh}.csv", index=False)
    pd.DataFrame(res).to_csv(f"{OUT}/pr_auc_bootstrap.csv", index=False)
    c = pd.concat(chk); c.to_csv(f"{OUT}/ridge_pool_refit_check.csv", index=False); log("  refit vs her csv: max |diff| R2", c.abs_diff.max())
    pd.concat(longp).to_parquet(f"{OUT}/ridge_pool_refit_predictions_PROVISIONAL.parquet", index=False)

# ------------------------------------------------------------------------------------------------- B
def run_B():
    xf = S6.xgb_preds(XP, "pooled", H)
    blocks = ["quote", "orderflow"] if SM else S6.BLOCK_ORDER
    if SM: xf = {f: d for f, d in xf.items()}
    ab = pd.read_csv(f"{L.ROOT}/model_linear/ablation_all.csv")
    T, daily, preds = S6.ablation(meta, PIPES, H, PAR["pooled"], xf, blocks=blocks, her_ab=ab, log=log)
    T.to_csv(f"{OUT}/ablation_dm_H15.csv", index=False); daily.to_csv(f"{OUT}/ablation_dm_daily_H15.csv", index=False)
    preds.to_parquet(f"{OUT}/ablation_predictions_H15.parquet", index=False)

# ------------------------------------------------------------------------------------------------- C
def run_C():
    tabs, feats_t = [], []
    for tag in ["pooled", "pooled+id+norm"]:
        X, names, blocks, offset, _ = PIPES[tag]; xf = S6.xgb_preds(XP, tag, H)
        if SM: xf = {"fold1": xf["fold1"].iloc[:5000]}
        tree = S6.tree_shap_blocks(meta, PIPES, tag, H, MD, xf)
        rr = S6.ridge_repro(meta, PIPES, PIPE_ROWS, tag, H, keep_fit=True)
        log("  ridge refit check", tag, S6.repro_check(meta, H, rr["preds"], tag, HER).abs_diff.max())
        lin = S6.linear_shap_blocks(names, blocks, rr["coef"], rr["Xva"]); del rr
        t, fe = S6.shap_compare(names, blocks, tree, lin, tag, H); tabs.append(t); feats_t.append(fe)
        log(t.round(4).to_string(index=False))
    pd.concat(tabs).to_csv(f"{OUT}/shap_block_comparison_H15.csv", index=False)
    pd.concat(feats_t).to_csv(f"{OUT}/shap_feature_comparison_H15.csv", index=False)

# ------------------------------------------------------------------------------------------------- D
def run_D():
    pairs, blk, coll = [], [], []
    for tag in ["pooled", "pooled+id+norm"]:
        X, names, blocks, offset, _ = PIPES[tag]; xf = S6.xgb_preds(XP, tag, H)
        if SM: xf = {"fold1": xf["fold1"]}
        st = S6.interactions(meta, PIPES, tag, H, MD, xf, n_rows=100 if SM else 2000, log=log)
        tp = S6.top_pairs(st["F"], names, blocks, k=0); tp.insert(0, "pipeline", tag); pairs.append(tp)
        b = pd.DataFrame(st["B"], index=st["groups"], columns=st["groups"]).stack().rename("strength").reset_index()
        b.columns = ["group1", "group2", "strength"]; blk.append(b.assign(pipeline=tag))
        log(tp.head(20)[["rank", "f1", "f2", "strength", "share"]].round(5).to_string(index=False))
        if st["aid"] is not None:
            c = S6.collapsed_id_ranking(st, names, blocks); c.insert(0, "pipeline", tag); coll.append(c)
            log(c.head(20)[["rank", "f1", "f2", "strength", "share"]].round(5).to_string(index=False))
    pd.concat(pairs).to_csv(f"{OUT}/shap_interaction_pairs_H15.csv", index=False)
    pd.concat(blk).to_csv(f"{OUT}/shap_interaction_blocks_H15.csv", index=False)
    if coll: pd.concat(coll).to_csv(f"{OUT}/shap_interaction_assetid_collapsed_H15.csv", index=False)

# ------------------------------------------------------------------------------------------------- E
def run_E():
    S, D, G, P, Rc = [], [], [], [], []
    for tag in ["pooled", "pooled+id+norm"]:
        k = 3 if SM else 20
        preds, pairs, recs = S6.port_pairs(meta, PIPES, PIPE_ROWS, tag, H, PAR[tag], k=k, n_rows=100 if SM else 2000, log=log)
        chk = S6.repro_check(meta, H, {f: {"idx": p["idx"], "ridge_pool": p["ridge_pool"]} for f, p in preds.items()}, tag, HER)
        log("  plain ridge_pool from the augmented fit vs her csv: max |diff|", chk.abs_diff.max())
        s, dm, gm, j = S6.port_eval(meta, H, preds, S6.xgb_preds(XP, tag, H), tag)
        S.append(s); D.append(dm); G.append(gm); P.append(pairs.assign(pipeline=tag)); Rc.append(recs)
        j.assign(pipeline=tag).to_parquet(f"{OUT}/interaction_port_predictions_{tag}_H15.parquet", index=False)
        log(s.round(4).to_string(index=False)); log(dm[["ref", "alt", "r2_gain", "r2gain_ci_lo", "r2gain_ci_hi", "mse_p", "qlike_p"]].round(4).to_string(index=False))
    pd.concat(S).to_csv(f"{OUT}/interaction_port_summary_H15.csv", index=False); pd.concat(D).to_csv(f"{OUT}/interaction_port_dm_H15.csv", index=False)
    pd.concat(G).to_csv(f"{OUT}/interaction_port_segments_H15.csv", index=False); pd.concat(P).to_csv(f"{OUT}/interaction_port_pairs_H15.csv", index=False)
    pd.concat(Rc).to_csv(f"{OUT}/interaction_port_fits_H15.csv", index=False)

for p in a.parts.split(","):
    part(p, {"A": run_A, "B": run_B, "C": run_C, "D": run_D, "E": run_E}[p])
log(f"=== step 6 done {(time.time()-t0)/60:.1f} min")
