"""Our day-level fixed-b DM on the ridge_pool pipeline pairs her significance_tests.py tests (sig_pipeline_tests.csv), using her
per-row export and her row set (rows that all five pipelines predict, per fold). Compares p-values and CIs with hers.
Reads her files only."""
import os, sys, numpy as np, pandas as pd
from functools import reduce
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xgb_lib as L, xgb_compare as C

OUT = f"{L.ROOT}/model_xgb"
meta = L.load()[0]
HER = pd.read_parquet(f"{L.ROOT}/model_linear/val_predictions_linear.parquet", filters=[("model", "==", "ridge_pool")])
SIG = pd.read_csv(f"{L.ROOT}/model_linear/sig_pipeline_tests.csv"); SIG = SIG[SIG.model == "ridge_pool"]
PIPES = ["per_asset", "pooled", "pooled+id", "pooled+id+norm", "pooled+id+rollz"]
rows = []
for H in L.HORIZONS:
    h = HER[HER.H == H]
    common = {f: reduce(np.intersect1d, [h[(h.pipeline == p) & (h.fold == f)].idx.to_numpy() for p in PIPES]) for f in sorted(h.fold.unique())}
    def get(p):
        d = h[h.pipeline == p]
        return pd.concat([d[(d.fold == f) & d.idx.isin(c)] for f, c in common.items()])[["idx", "fold", "y_pred"]].rename(columns={"y_pred": p})
    for _, s in SIG[(SIG.H == H) & (SIG.reference != "baseline")].iterrows():
        a, b = s.reference, s.candidate
        j = get(a).merge(get(b), on=["idx", "fold"])
        o, _ = C.dm_pair(meta, H, j, ref=a, alt=b)
        rows.append(dict(H=H, test=s.test, n_rows=len(j), her_dR2=s.dR2, her_ci_lo=s.ci_lo, her_ci_hi=s.ci_hi, her_p=s.p_dm_2s,
                         our_dR2=o["r2_gain"], our_ci_lo=o["r2gain_ci_lo"], our_ci_hi=o["r2gain_ci_hi"], our_p=o["mse_p"],
                         our_p_nw=o["mse_p_nw"], rho1=o["mse_rho1"]))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(f"{OUT}/method_check_her_pairs.csv", index=False)
