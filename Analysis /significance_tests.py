"""Clark-West / Diebold-Mariano tests for the linear models (block ablation, quote increment, windows, pipelines).
Reuses the functions of model.ipynb (cells 1 and 4). Loss differentials are summed per trading day before the
t-test (Newey-West HAC), because overlapping forward windows make minute-level errors strongly autocorrelated."""
import json, sys, time
from functools import reduce
from scipy.stats import norm
NB = "/Users/janet_czj/Desktop/ML Intraday Trading/Intraday Trading/Analysis /model.ipynb"
_nb = json.load(open(NB))
exec("".join(_nb["cells"][1]["source"]))
exec("".join(_nb["cells"][4]["source"]).replace("print(", "(lambda *a, **k: None)("))
OUT = f"{ROOT}/model_linear"
DAY = meta.timestamp.dt.normalize().to_numpy()
famof = fl.set_index("feature").family.to_dict()
QD_DAILY = {"prev_day_spread", "pm_quote_minutes", "pm_quote_ticks", "pm_spread_median", "pm_mid_ret", "pm_mid_range", "prev_ah_quote_ticks", "prev_ah_mid_ret"}
def quote_derived(name, block):
    b = base_name(name); fam = famof.get(b, b)
    if block == "quote": return True
    if block == "orderflow": return fam not in ("bvc_imb", "vpin")        # BVC / VPIN use trade prices only; tfi / ofi / queue use quotes
    if block == "daily": return b in QD_DAILY
    if block == "cross": return b == "mkt_log_spread"
    return False

def nw_t(x, lag=None):
    """mean / Newey-West s.e. of a daily series"""
    x = np.asarray(x, float); T = len(x); lag = int(4 * (T / 100) ** (2 / 9)) if lag is None else lag
    u = x - x.mean(); s = u @ u / T
    for l in range(1, lag + 1): s += 2 * (1 - l / (lag + 1)) * (u[l:] @ u[:-l]) / T
    return x.mean() / np.sqrt(s / T), lag

def compare(y, base, ps, pb, idx, fold, nested, nboot=2000, seed=0):
    """ps = smaller / reference model, pb = bigger / candidate model. Positive = pb better."""
    es, eb, e0 = (y - ps)**2, (y - pb)**2, (y - base)**2
    d = es - eb; f = es - (eb - (ps - pb)**2)
    df = pd.DataFrame(dict(day=DAY[idx], fold=fold, asset=A[idx], d=d, f=f, e0=e0))
    g = df.groupby("day"); dd, ff, d0 = g.d.sum().to_numpy(), g.f.sum().to_numpy(), g.e0.sum().to_numpy()
    fo = df.groupby("fold")[["d", "e0"]].sum(); dr2 = (fo.d / fo.e0).mean()      # same aggregation as the main table
    t_dm, lag = nw_t(dd); t_cw, _ = nw_t(ff)
    rng = np.random.default_rng(seed); B = rng.integers(0, len(dd), (nboot, len(dd)))
    boot = dd[B].sum(1) / d0[B].sum(1)
    pa = df.groupby("asset").d.sum()
    out = dict(dR2=dr2, ci_lo=np.quantile(boot, 0.025), ci_hi=np.quantile(boot, 0.975), n_days=len(dd), nw_lag=lag,
               t_dm=t_dm, p_dm_2s=2 * norm.sf(abs(t_dm)), folds_pos=int((fo.d > 0).sum()), n_folds=len(fo),
               assets_pos=int((pa > 0).sum()), n_assets=len(pa))
    if nested: out.update(t_cw=t_cw, p_cw_1s=norm.sf(t_cw))
    return out

def fit_subset(fd, alphas, S):
    fi, ft, eiv = fd["fit"]["in"], fd["fit"]["tr"], fd["ev"]["iv"]; al = alphas[5::2]
    j = int(np.argmin(sse(eiv, lpath(fi, S, al), S))); bl = lpath(ft, S, al[:j + 1])[:, -1]
    j = int(np.argmin(sse(eiv, ridge_B(fi, S, RIDGE_GRID), S))); br = ridge_B(ft, S, [RIDGE_GRID[j]])[:, 0]
    return {"lasso": bl, "ridge": br}

def ablation_unit(tag, H):
    X, names, blocks, offset, _ = PIPES[tag]
    r = run_linear(meta, X, names, H, rows=PIPE_ROWS.get(tag), offset=offset)
    bs, ws = make_sets(names, blocks, fl, wr, H, list(FOLDS)); B = np.array(blocks)
    qd = np.array([quote_derived(n, b) for n, b in zip(names, blocks)])
    sets = {"all": bs["all"], **{f"- {b}": bs[f"- {b}"] for b in BLOCK_ORDER}, "- all quote-derived": np.where(~qd)[0],
            "5+30+120": ws["5+30+120"], "HAR (logrv 5+30+120)": bs["HAR (logrv 5+30+120)"]}
    P = {}
    for k, fd in r["fds"].items():
        P[k] = {"idx": fd["iva"]}
        for s, S in sets.items():
            for m, b in fit_subset(fd, r["alphas"][k], np.asarray(S)).items():
                P[k][(s, m)] = pred(fd, full_beta(fd["p"], np.asarray(S), b)) + r["off"][fd["iva"]]
    y = np.log(meta[f"rv_fwd_{H}"].to_numpy() + EPS); base = np.log(meta[f"rv_{H}"].to_numpy() + EPS)
    idx = np.concatenate([P[k]["idx"] for k in P]); fold = np.concatenate([[k] * len(P[k]["idx"]) for k in P])
    cat = lambda key: np.concatenate([P[k][key] for k in P])
    rows = []
    for m in ("ridge", "lasso"):
        big = cat(("all", m))
        for s in sets:
            if s == "all": continue
            rows.append(dict(pipeline=tag, H=H, model=m, test=f"all vs {s}", small=s, big="all", n_feat_small=len(sets[s]), n_feat_big=len(sets["all"]),
                             **compare(y[idx], base[idx], cat((s, m)), big, idx, fold, nested=True)))
        r2 = {s: np.mean([1 - np.sum((y[P[k]["idx"]] - P[k][(s, m)])**2) / np.sum((y[P[k]["idx"]] - base[P[k]["idx"]])**2) for k in P]) for s in sets}
        for row in rows:
            if row["model"] == m and row["H"] == H: row.update(r2_small=r2[row["small"]], r2_big=r2["all"])
    return rows, {k: {kk: v for kk, v in p.items() if kk == "idx" or kk[0] == "all"} for k, p in P.items()}, r["preds"]

def per_asset_preds(H):
    res = Parallel(n_jobs=6, prefer="threads")(delayed(run_linear)(meta, Xraw, feats, H, rows=A == a) for a in assets)
    comb = {}
    for r in res:
        if r is None: continue
        for k, p in r["preds"].items():
            for kk, v in p.items(): comb.setdefault(k, {}).setdefault(kk, []).append(v)
    return {k: {kk: np.concatenate(v) for kk, v in c.items()} for k, c in sorted(comb.items())}

if __name__ == "__main__":
    t0 = time.time(); AB, PR = [], {}
    for H in HORIZONS:
        out = Parallel(n_jobs=3, prefer="threads")(delayed(ablation_unit)(tag, H) for tag in ["pooled", "pooled+id", "pooled+id+norm"])
        for tag, (rows, _, preds) in zip(["pooled", "pooled+id", "pooled+id+norm"], out): AB += rows; PR[(tag, H)] = preds
        PR[("per_asset", H)] = per_asset_preds(H)
        print(f"H={H} done {time.time()-t0:.0f}s", flush=True)
        pd.DataFrame(AB).to_csv(f"{OUT}/sig_ablation_tests.csv", index=False)
    # ---- pipelines (and model vs baseline) on the rows all four pipelines predict ----
    rows = []
    PAIRS = [("pooled", "pooled+id", True), ("per_asset", "pooled", False), ("per_asset", "pooled+id", False), ("pooled", "pooled+id+norm", False), ("pooled+id", "pooled+id+norm", False)]
    for H in HORIZONS:
        y = np.log(meta[f"rv_fwd_{H}"].to_numpy() + EPS); base = np.log(meta[f"rv_{H}"].to_numpy() + EPS)
        common = {f: reduce(np.intersect1d, [PR[(t, H)][f]["idx"] for t in PIPES]) for f in FOLDS}
        def get(tag, m):
            ps, ii, ff = [], [], []
            for f in FOLDS:
                p = PR[(tag, H)][f]; k = np.isin(p["idx"], common[f]); o = np.argsort(p["idx"][k])
                ps.append(p[m][k][o]); ii.append(p["idx"][k][o]); ff.append(np.array([f] * k.sum()))
            return np.concatenate(ps), np.concatenate(ii), np.concatenate(ff)
        for m in ("ridge_all", "lasso", "ridge_pool"):
            for a, b, nested in PAIRS:
                pa, idx, fold = get(a, m); pb, idx2, _ = get(b, m); assert (idx == idx2).all()
                rows.append(dict(H=H, model=m, test=f"{b} vs {a}", reference=a, candidate=b, nested=nested, **compare(y[idx], base[idx], pa, pb, idx, fold, nested)))
            for t in PIPES:
                pt, idx, fold = get(t, m)
                rows.append(dict(H=H, model=m, test=f"{t} vs baseline", reference="baseline", candidate=t, nested=False, **compare(y[idx], base[idx], base[idx], pt, idx, fold, False)))
    pd.DataFrame(rows).to_csv(f"{OUT}/sig_pipeline_tests.csv", index=False)
    print(f"all done {time.time()-t0:.0f}s", flush=True)
