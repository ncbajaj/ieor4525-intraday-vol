"""
Stage 14 -- Rebuild the group's 285-feature set (group_features/feature_list.csv)
from the raw CSVs, following each feature's written definition.

Construction
------------
* Per asset, a full regular-session minute grid (09:30-16:00) is built for
  every day the asset trades.  Minutes with no trade print keep the previous
  close (trade_filled = 1, zero volume); quotes are forward-filled the same
  way (quote_filled = 1).  Crossed quotes are dropped and refilled
  (quote_repaired = 1).
* One-minute returns never include the overnight gap.  Rolling windows run on
  the per-asset minute series and may span days ("可跨天，不含隔夜"); *_sess_*
  features restart every session.
* Time-of-day profiles (absret_tod, *_tod_z, tod_rvfwd_H) use previous trading
  days only.  Daily features use previous days, today's pre-market quotes
  (04:00-09:29) or the previous day's after-hours quotes (16:01-20:00).
* Cross-asset features average the other assets at the same minute.

Only information available at the end of minute t enters row t.  The output
keeps the rows (asset, minute) and targets of stage 02 so every model stays
comparable.
"""
from __future__ import annotations
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s01_parse import BLOCKS, DATA, parse_block
from common import CACHE, ROOT

EPS = 1e-8
W = (5, 15, 30, 60, 120)
GF = ROOT / "group_features"


def roll(s, w, how, mp=1):
    r = s.rolling(w, min_periods=mp)
    return getattr(r, how)()


def tod_prev_days(x: pd.Series, mod: pd.Series, sq=False):
    """Mean (and std) of x at the same minute-of-day over PREVIOUS days."""
    g = x.groupby(mod.values)
    n = g.cumcount()                      # earlier days at this minute
    s1 = g.cumsum() - x.fillna(0)
    xx = x.fillna(0)
    cnt = x.notna().astype(float).groupby(mod.values).cumsum() - x.notna()
    cnt = cnt.where(cnt >= 5)            # at least 5 earlier days (spec NaN rates)
    mean = (x.fillna(0).groupby(mod.values).cumsum() - xx) / cnt
    if not sq:
        return mean
    s2 = (xx ** 2).groupby(mod.values).cumsum() - xx ** 2
    var = s2 / cnt - mean ** 2
    return mean, np.sqrt(var.clip(lower=0))


def build_asset(path: Path) -> pd.DataFrame:
    asset = path.stem
    raw = pd.read_csv(path, skiprows=3, encoding="utf-8-sig", low_memory=False)
    blk = {}
    for name, off in BLOCKS.items():
        b = parse_block(raw, off).drop_duplicates(subset=["ts"])
        blk[name] = b.set_index("ts").add_prefix(f"{name}_")
    tr, bid, ask = blk["trade"], blk["bid"], blk["ask"]

    # ---------------- extended-hours quote aggregates per day ------------
    q = bid[["bid_Close", "bid_Ticks"]].join(ask[["ask_Close", "ask_Ticks"]],
                                             how="outer")
    q["date"] = q.index.normalize()
    t = q.index.time
    q["mid"] = (q.bid_Close + q.ask_Close) / 2
    q["rs"] = (q.ask_Close - q.bid_Close) / q.mid
    q["tk"] = q.bid_Ticks.fillna(0) + q.ask_Ticks.fillna(0)
    pm = q[(t >= pd.Timestamp("04:00").time()) & (t < pd.Timestamp("09:30").time())]
    ah = q[(t > pd.Timestamp("16:00").time()) & (t <= pd.Timestamp("20:00").time())]
    pmd = pm.groupby("date").agg(
        pm_quote_minutes=("tk", lambda s: float((s > 0).sum())),
        pm_quote_ticks=("tk", lambda s: np.log1p(s.sum())),
        pm_spread_median=("rs", "median"),
        pm_last_mid=("mid", lambda s: s.dropna().iloc[-1] if s.notna().any() else np.nan),
        pm_mid_hi=("mid", "max"), pm_mid_lo=("mid", "min"))
    ahd = ah.groupby("date").agg(
        ah_quote_ticks=("tk", lambda s: np.log1p(s.sum())),
        ah_last_mid=("mid", lambda s: s.dropna().iloc[-1] if s.notna().any() else np.nan))

    # ---------------- regular-session grid --------------------------------
    rth_tr = tr[(tr.index.time >= pd.Timestamp("09:30").time())
                & (tr.index.time <= pd.Timestamp("16:00").time())]
    days = np.unique(rth_tr.index.normalize())
    grid = pd.DatetimeIndex(np.concatenate(
        [pd.date_range(d + pd.Timedelta("9h30min"), d + pd.Timedelta("16h"),
                       freq="1min") for d in days]))
    df = pd.DataFrame(index=grid)
    df = df.join(rth_tr).join(bid).join(ask)
    df.index.name = "ts"
    df["date"] = df.index.normalize()
    df["mod"] = ((df.index - df.index.normalize()).total_seconds() / 60 - 570).astype(int)
    first_bar = df["mod"].eq(0)

    # trade fill
    df["trade_filled"] = df.trade_Close.isna().astype(float)
    C = df.trade_Close.ffill()
    O = df.trade_Open.fillna(C)
    Hh = df.trade_High.fillna(C)
    Ll = df.trade_Low.fillna(C)
    V = df.trade_Volume.fillna(0)
    VAL = df.trade_Value.fillna(0)
    TK = df.trade_Ticks.fillna(0)

    # quote fill + crossed repair
    crossed = (df.bid_Close > df.ask_Close)
    df["quote_repaired"] = crossed.astype(float)
    bc = df.bid_Close.mask(crossed)
    ac = df.ask_Close.mask(crossed)
    df["quote_filled"] = (bc.isna() | ac.isna()).astype(float)
    bc, ac = bc.ffill(), ac.ffill()
    bv, av = df.bid_Volume.fillna(0), df.ask_Volume.fillna(0)
    bt, at = df.bid_Ticks.fillna(0), df.ask_Ticks.fillna(0)
    mid = (bc + ac) / 2

    out = pd.DataFrame(index=df.index)
    f = out  # alias

    # ---------------- price block ----------------------------------------
    r = np.log(C / C.shift(1))
    r[first_bar] = np.log(C / O)[first_bar]           # no overnight jump
    r = r.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    r2, ar = r ** 2, r.abs()
    neg2, pos2 = r2.where(r < 0, 0.0), r2.where(r > 0, 0.0)
    bip = ar * ar.shift(1).fillna(0)
    hl = np.log(Hh / Ll).fillna(0)
    gk_bar = 0.5 * hl ** 2 - (2 * np.log(2) - 1) * np.log(C / O).fillna(0) ** 2
    f["ret_1"] = r
    for w in W:
        f[f"ret_{w}"] = roll(r, w, "sum")
        rv2 = roll(r2, w, "sum")
        f[f"rv_{w}"] = np.sqrt(rv2)
        f[f"logrv_{w}"] = np.log(f[f"rv_{w}"] + EPS)
        f[f"absret_mean_{w}"] = roll(ar, w, "mean")
    for w in (5, 15, 30, 60):
        s = r2.groupby(df["date"].values).rolling(w, min_periods=1).sum()
        f[f"rv_sess_{w}"] = np.sqrt(s.reset_index(level=0, drop=True).values)
        f[f"logrv_sess_{w}"] = np.log(f[f"rv_sess_{w}"] + EPS)
    f["hl_1"] = hl
    for w in W:
        f[f"hl_mean_{w}"] = roll(hl, w, "mean")
        f[f"parkinson_{w}"] = np.sqrt(roll(hl ** 2, w, "sum") / (4 * np.log(2)))
        hi, lo = roll(Hh, w, "max"), roll(Ll, w, "min")
        f[f"dist_high_{w}"] = np.log(C / hi)
        f[f"dist_low_{w}"] = np.log(C / lo)
        f[f"range_pos_{w}"] = (C - lo) / (hi - lo + EPS)
    for a, b in ((5, 30), (15, 60), (5, 60), (30, 120)):
        f[f"volratio_{a}_{b}"] = f[f"logrv_{a}"] - f[f"logrv_{b}"]
    for w in W:
        rv2 = roll(r2, w, "sum")
        f[f"downside_{w}"] = roll(neg2, w, "sum") / (rv2 + EPS)
    f["rv_since_open"] = np.sqrt(r2.groupby(df["date"].values).cumsum())
    day_open = O.where(df.trade_filled == 0).groupby(df["date"].values).transform("first")
    f["ret_since_open"] = np.log(C / day_open)
    f["absret_tod"] = tod_prev_days(ar, df["mod"])
    f["rv_1"] = ar
    f["logrv_1"] = np.log(ar + EPS)
    for w in W:
        rv2 = roll(r2, w, "sum")
        bv_ = (np.pi / 2) * roll(bip, w, "sum")
        f[f"jump_{w}"] = (rv2 - bv_).clip(lower=0) / (rv2 + EPS)
        sn, sp = roll(neg2, w, "sum"), roll(pos2, w, "sum")
        f[f"logrsv_neg_{w}"] = np.log(np.sqrt(sn) + EPS)
        f[f"logrsv_pos_{w}"] = np.log(np.sqrt(sp) + EPS)
        f[f"signed_jump_{w}"] = (sp - sn) / (rv2 + EPS)
        rq = (w / 3.0) * roll(r ** 4, w, "sum")
        f[f"rq_ratio_{w}"] = np.sqrt(rq) / (rv2 + EPS)
        f[f"gk_{w}"] = np.sqrt(roll(gk_bar, w, "sum").clip(lower=0))
    for w in W:
        f[f"absret_rel_tod_{w}"] = (np.log(f[f"absret_mean_{w}"] + EPS)
                                    - np.log(f["absret_tod"] + EPS))

    # ---------------- activity -------------------------------------------
    lv, lval, ltk = np.log1p(V), np.log1p(VAL), np.log1p(TK)
    f["log_volume"], f["log_value"], f["log_ticks"] = lv, lval, ltk
    for w in W:
        f[f"logvol_mean_{w}"] = roll(lv, w, "mean")
        f[f"logticks_mean_{w}"] = roll(ltk, w, "mean")
        f[f"logvalue_mean_{w}"] = roll(lval, w, "mean")
    for w in W:
        f[f"logvol_std_{w}"] = roll(lv, w, "std", 2)
        f[f"logticks_std_{w}"] = roll(ltk, w, "std", 2)
    f["vol_accel"] = f.logvol_mean_5 - f.logvol_mean_30
    f["ticks_accel"] = f.logticks_mean_5 - f.logticks_mean_30
    f["trade_size"] = np.log1p(V / TK.replace(0, np.nan)).fillna(0)
    m_, s_ = tod_prev_days(lv, df["mod"], sq=True)
    f["volume_tod_z"] = (lv - m_) / s_.replace(0, np.nan)
    m_, s_ = tod_prev_days(ltk, df["mod"], sq=True)
    f["ticks_tod_z"] = (ltk - m_) / s_.replace(0, np.nan)
    f["trade_filled"] = df["trade_filled"]
    f["fill_frac_30"] = roll(df["trade_filled"], 30, "mean")
    traded = (df.trade_filled == 0)
    last_trade = pd.Series(np.where(traded, np.arange(len(df)), np.nan),
                           index=df.index).ffill()
    f["min_since_trade"] = (np.arange(len(df)) - last_trade).clip(upper=120).fillna(120)

    # ---------------- liquidity ------------------------------------------
    am = (ar / VAL.replace(0, np.nan))
    for w in W:
        f[f"amihud_{w}"] = np.log(roll(am, w, "mean", 1) + 1e-12)
    rl = r.shift(1)
    for w in (15, 30, 60, 120):
        cov = r.rolling(w, min_periods=3).cov(rl)
        f[f"roll_{w}"] = 2 * np.sqrt((-cov).clip(lower=0))

    # ---------------- quote ----------------------------------------------
    rs = (ac - bc) / mid
    f["rel_spread"] = rs
    f["log_spread"] = np.log(rs.clip(lower=0) + EPS)
    f["spread_chg"] = rs.diff()
    for w in W:
        f[f"spread_mean_{w}"] = roll(rs, w, "mean")
    for w in W:
        f[f"spread_std_{w}"] = roll(rs, w, "std", 2)
    f["spread_rel_norm"] = rs / (f.spread_mean_30 + EPS)
    mr = np.log(mid / mid.shift(1))
    mr[first_bar] = 0.0
    mr = mr.replace([np.inf, -np.inf], np.nan).fillna(0)
    f["mid_ret_1"] = mr
    for w in W:
        f[f"mid_ret_{w}"] = roll(mr, w, "sum")
        f[f"mid_rv_{w}"] = np.sqrt(roll(mr ** 2, w, "sum"))
    si = ((bv - av) / (bv + av).replace(0, np.nan)).fillna(0)
    ti = ((bt - at) / (bt + at).replace(0, np.nan)).fillna(0)
    f["size_imb"], f["tick_imb"] = si, ti
    for w in W:
        f[f"size_imb_mean_{w}"] = roll(si, w, "mean")
        f[f"tick_imb_mean_{w}"] = roll(ti, w, "mean")
    f["log_quote_size"] = np.log1p(bv + av)
    lqt = np.log1p(bt + at)
    f["log_quote_ticks"] = lqt
    for w in W:
        f[f"quote_ticks_mean_{w}"] = roll(lqt, w, "mean")
    f["quote_ticks_accel"] = f.quote_ticks_mean_5 - f.quote_ticks_mean_30
    f["trade_quote_ratio"] = ltk - lqt
    f["spread_pos"] = ((C - mid) / ((ac - bc) / 2).replace(0, np.nan)).clip(-5, 5).fillna(0)
    f["eff_half_spread"] = (C - mid).abs() / mid
    f["quote_filled"] = df["quote_filled"]
    f["quote_fill_frac_30"] = roll(df["quote_filled"], 30, "mean")
    f["quote_locked"] = (bc == ac).astype(float)
    f["quote_repaired"] = df["quote_repaired"]

    # ---------------- order flow -----------------------------------------
    pb, pa = bc, ac
    pb1, pa1, qb1, qa1 = pb.shift(1), pa.shift(1), bv.shift(1), av.shift(1)
    e = ((pb >= pb1) * bv - (pb <= pb1) * qb1
         - (pa <= pa1) * av + (pa >= pa1) * qa1).fillna(0)
    depth = (bv + av) / 2
    f["ofi_1"] = e / (roll(depth, 30, "mean") + 1.0)
    for w in W:
        f[f"ofi_{w}"] = roll(e, w, "sum") / (roll(depth, w, "sum") + 1.0)
        f[f"ofi_abs_{w}"] = f[f"ofi_{w}"].abs()
    bsz = bv / bt.replace(0, np.nan)
    asz = av / at.replace(0, np.nan)
    f["queue_imb"] = ((bsz - asz) / (bsz + asz)).fillna(0)
    f["micro_dev"] = f.queue_imb * rs / 2
    sign = np.sign(C - mid).where(traded, 0).fillna(0)
    sv = sign * V
    sig = roll(r, 60, "std", 5).replace(0, np.nan)
    phi = pd.Series(norm.cdf((r / sig).fillna(0).values), index=df.index)
    bimb = (2 * phi - 1) * V
    for w in W:
        vol_w = roll(V, w, "sum") + 1.0
        f[f"tfi_{w}"] = roll(sv, w, "sum") / vol_w
        f[f"tfi_abs_{w}"] = f[f"tfi_{w}"].abs()
        f[f"bvc_imb_{w}"] = roll(bimb, w, "sum") / vol_w
        f[f"vpin_{w}"] = roll(bimb.abs(), w, "sum") / vol_w

    # ---------------- calendar -------------------------------------------
    mod = df["mod"].astype(float)
    f["min_since_open"] = mod
    f["min_to_close"] = 390 - mod
    f["day_of_week"] = df.index.dayofweek.astype(float)
    for k in (1, 2, 3):
        f[f"tod_sin_{k}"] = np.sin(2 * np.pi * k * mod / 390)
        f[f"tod_cos_{k}"] = np.cos(2 * np.pi * k * mod / 390)
    f["is_open_30"] = (mod < 30).astype(float)
    f["is_close_30"] = (mod >= 360).astype(float)

    # ---------------- daily ----------------------------------------------
    dd = pd.DataFrame({"date": df["date"].values, "r2": r2.values,
                       "last30": (r2 * (mod >= 361)).values,
                       "C": C.values, "O": O.where(traded).values,
                       "H": Hh.where(traded).values, "L": Ll.where(traded).values,
                       "V": V.values, "rs": rs.values,
                       "fill": df.trade_filled.values})
    day = dd.groupby("date").agg(rv=("r2", lambda s: np.sqrt(s.sum())),
                                 rv30=("last30", lambda s: np.sqrt(s.sum())),
                                 close=("C", "last"), open=("O", "first"),
                                 hi=("H", "max"), lo=("L", "min"),
                                 vol=("V", "sum"), spr=("rs", "mean"),
                                 fill=("fill", "mean"))
    day = day.join(pmd).join(ahd)
    D = pd.DataFrame(index=day.index)
    D["prev_day_rv"] = day.rv.shift(1)
    D["prev_day_rv_last30"] = day.rv30.shift(1)
    D["prev_5d_rv"] = day.rv.shift(1).rolling(5, min_periods=1).mean()
    D["prev_22d_rv"] = day.rv.shift(1).rolling(22, min_periods=5).mean()
    D["prev_day_ret"] = np.log(day.close / day.open).shift(1)
    D["prev_day_range"] = np.log(day.hi / day.lo).shift(1)
    D["prev_day_logvol"] = np.log1p(day.vol).shift(1)
    D["prev_5d_logvol"] = np.log1p(day.vol).shift(1).rolling(5, min_periods=1).mean()
    D["prev_day_spread"] = day.spr.shift(1)
    D["prev_day_fill_frac"] = day.fill.shift(1)
    D["overnight_gap"] = np.log(day.open / day.close.shift(1))
    D["pm_quote_minutes"] = day.pm_quote_minutes.fillna(0)
    D["pm_quote_ticks"] = day.pm_quote_ticks.fillna(0)
    D["pm_spread_median"] = day.pm_spread_median
    D["pm_mid_ret"] = np.log(day.pm_last_mid / day.close.shift(1))
    D["pm_mid_range"] = np.log(day.pm_mid_hi / day.pm_mid_lo)
    D["prev_ah_quote_ticks"] = day.ah_quote_ticks.shift(1).fillna(0)
    D["prev_ah_mid_ret"] = np.log(day.ah_last_mid / day.close).shift(1)
    Dm = D.reindex(df["date"].values)
    Dm.index = df.index
    seen_trade = traded.groupby(df["date"].values).cummax().astype(bool)
    Dm["overnight_gap"] = Dm["overnight_gap"].where(seen_trade, 0.0)
    Dm["abs_overnight_gap"] = Dm["overnight_gap"].abs()
    Dm["gap_over_prev_rv"] = Dm["abs_overnight_gap"] / (Dm["prev_day_rv"] + EPS)
    out = pd.concat([out, Dm], axis=1)

    # time-of-day forward-RV profile from previous days
    for H in (5, 15, 30):
        rr = r2[::-1]
        fwd = rr.groupby(df["date"].values[::-1]).rolling(H, min_periods=H).sum()
        fwd = fwd.reset_index(level=0, drop=True).reindex(df.index).shift(-1)
        fwd = fwd.where(mod + H <= 390)
        out[f"tod_rvfwd_{H}"] = np.sqrt(tod_prev_days(fwd, df["mod"]))

    out["asset"] = asset
    out = out.reset_index()
    return out


CROSS = {"mkt_ret_1": "ret_1", "mkt_absret_1": "rv_1", "mkt_ret_15": "ret_15",
         "mkt_logrv_15": "logrv_15", "mkt_log_spread": "log_spread",
         "mkt_vol_tod_z": "volume_tod_z", "mkt_logrv_5": "logrv_5",
         "mkt_ret_5": "ret_5", "mkt_logrv_30": "logrv_30", "mkt_ret_30": "ret_30",
         "mkt_logrv_60": "logrv_60", "mkt_ret_60": "ret_60",
         "mkt_logrv_120": "logrv_120", "mkt_ret_120": "ret_120"}


def main():
    t0 = time.time()
    spec = pd.read_csv(GF / "feature_list.csv", encoding="utf-8-sig")
    parts = []
    for p in sorted(DATA.glob("*.csv")):
        parts.append(build_asset(p))
        print(f"  {p.stem:5s} {len(parts[-1]):7,d} grid rows "
              f"({time.time()-t0:.0f}s)", flush=True)
    G = pd.concat(parts, ignore_index=True)

    # cross-asset: mean of the OTHER assets at the same minute
    for new, src in CROSS.items():
        x = G[src]
        s = x.groupby(G.ts).transform("sum")
        n = x.notna().groupby(G.ts).transform("sum")
        G[new] = (s - x.fillna(0)) / (n - x.notna()).replace(0, np.nan)
    G["mkt_n_assets"] = G.groupby("ts").asset.transform("size") - 1
    G["excess_ret_1"] = G.ret_1 - G.mkt_ret_1
    G["rel_logrv_15"] = G.logrv_15 - G.mkt_logrv_15

    feats = list(spec.feature)
    missing = [c for c in feats if c not in G.columns]
    assert not missing, missing
    G = G.replace([np.inf, -np.inf], np.nan)

    # keep stage-02 rows and targets
    base = pd.read_parquet(CACHE / "features.parquet", columns=["asset", "ts"])
    M = base.merge(G[["asset", "ts"] + feats], on=["asset", "ts"], how="left")
    assert len(M) == len(base)
    M[feats] = M[feats].astype(np.float32)
    M.to_parquet(CACHE / "group_features.parquet", index=False)

    # sanity: NaN rates on the grid vs the group's spec
    chk = pd.DataFrame({"feature": feats,
                        "nan_pct_spec": spec.nan_pct.values,
                        "nan_pct_grid": (G[feats].isna().mean() * 100).values,
                        "nan_pct_rows": (M[feats].isna().mean() * 100).values})
    chk.to_csv(GF / "rebuild_nan_check.csv", index=False)
    print(f"grid {len(G):,d} rows, kept {len(M):,d} rows x {len(feats)} features "
          f"({time.time()-t0:.0f}s)")
    big = chk[(chk.nan_pct_grid - chk.nan_pct_spec).abs() > 2]
    print("features whose grid NaN rate differs from spec by >2 pts:")
    print(big.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
