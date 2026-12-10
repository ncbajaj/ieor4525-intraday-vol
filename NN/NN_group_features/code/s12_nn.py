"""
Stage 12 -- Neural networks.

Two models, both forecasting all three horizons (H = 5, 15, 30) at once from
one shared network, so what is learned about short-horizon volatility can
inform the longer horizons:

  MLP      the same engineered features as the linear and XGBoost models,
           plus a learned 8-dim embedding per asset (shares patterns across
           stocks while allowing for their differences).
  SEQ-CNN  no engineered features.  Reads the raw last L observed minutes of
           returns, mid-quote returns, high-low range, volume, ticks, spread,
           quote imbalance, quote size and trade/quote activity for the asset,
           plus the time of day and the asset embedding, and learns its own
           representation with a dilated 1-D convolutional network.

Training: Adam, MSE on the three standardised targets, early stopping on an
inner validation split (the last 15% of trading dates of each training
window; the best epoch's weights are restored).  All scaling statistics come
from training rows only.  Folds, target, forecast floor and metrics are
identical to stage 03, so every number is comparable with metrics_all.csv.
July is evaluated once, with the architecture and settings fixed beforehand.
"""
from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CACHE, FINAL, FOLDS, HORIZONS, OUT, ROOT, clip_forecast,
                    forecast_range, reg_metrics)

SEQ_CH = ["ret_1", "mret_1", "hl_1", "lvol", "ltick", "log_spread",
          "q_imb_size", "lq_size", "trade_quote_ratio"]
L = 60                 # minutes of raw history (60 vs 120 tied on inner validation; 60 is half the cost)
EMB = 8
BATCH = 1024
MAX_EPOCHS = 30
PATIENCE = 4
LR = 1e-3
INNER = 0.15


# ======================================================================
# networks
# ======================================================================
class MLP(nn.Module):
    def __init__(self, n_in, n_assets, drop=0.1, in_drop=0.0):
        super().__init__()
        self.emb = nn.Embedding(n_assets, EMB)
        self.net = nn.Sequential(
            nn.Dropout(in_drop),
            nn.Linear(n_in + EMB, 256), nn.GELU(), nn.Dropout(drop),
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(drop),
            nn.Linear(128, 64), nn.GELU(),
            nn.Linear(64, len(HORIZONS)))

    def forward(self, x, a):
        return self.net(torch.cat([x, self.emb(a)], 1))


class ResBlock(nn.Module):
    def __init__(self, ch, dil):
        super().__init__()
        self.c1 = nn.Conv1d(ch, ch, 3, padding=dil, dilation=dil)
        self.c2 = nn.Conv1d(ch, ch, 3, padding=dil, dilation=dil)
        self.act = nn.GELU()
        self.norm = nn.GroupNorm(4, ch)

    def forward(self, x):
        return x + self.c2(self.act(self.norm(self.c1(x))))


class SeqCNN(nn.Module):
    def __init__(self, n_ch, n_assets, width=48, drop=0.1, use_emb=True):
        super().__init__()
        self.use_emb = use_emb
        self.inp = nn.Conv1d(n_ch, width, 1)
        self.blocks = nn.Sequential(*[ResBlock(width, d) for d in (1, 2, 4, 8)])
        self.emb = nn.Embedding(n_assets, EMB)
        self.head = nn.Sequential(
            nn.Linear(3 * width + (EMB if use_emb else 0) + 2, 128),
            nn.GELU(), nn.Dropout(drop),
            nn.Linear(128, 64), nn.GELU(), nn.Linear(64, len(HORIZONS)))

    def forward(self, x, a, tod):
        h = self.blocks(self.inp(x.transpose(1, 2)))          # (B, W, L)
        parts = [h[:, :, -1], h.mean(2), h.amax(2)]
        if self.use_emb:
            parts.append(self.emb(a))
        z = torch.cat(parts + [tod], 1)
        return self.head(z)


# ======================================================================
# helpers
# ======================================================================
def inner_split_dates(dates, tr_mask):
    d = np.sort(np.unique(dates[tr_mask]))
    cut = d[int(len(d) * (1 - INNER))]
    return tr_mask & (dates < cut), tr_mask & (dates >= cut)


def standardise(X, fit):
    med = np.nanmedian(X[fit], 0)
    X = np.where(np.isfinite(X), X, med)
    mu, sd = X[fit].mean(0), X[fit].std(0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    return np.clip((X - mu) / sd, -6, 6).astype(np.float32)


def per_asset_standardise(X, codes, fit, n_assets):
    """z-score each raw channel within each asset (training stats)."""
    out = np.empty_like(X, dtype=np.float32)
    for a in range(n_assets):
        sel = codes == a
        f = sel & fit
        src = X[f] if f.sum() > 100 else X[fit]
        med = np.nanmedian(src, 0)
        Xa = np.where(np.isfinite(X[sel]), X[sel], med)
        mu = np.nanmean(np.where(np.isfinite(src), src, med), 0)
        sd = np.nanstd(np.where(np.isfinite(src), src, med), 0)
        sd = np.where(sd < 1e-12, 1.0, sd)
        out[sel] = np.clip((Xa - mu) / sd, -8, 8)
    return out


def train(model, make_batch, fit_idx, val_idx, dev, seed, log, lr=LR, wd=1e-5):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5,
                                                       patience=1)
    best, best_state, bad, best_ep = np.inf, None, 0, 0
    for ep in range(1, MAX_EPOCHS + 1):
        t0 = time.time()
        model.train()
        perm = rng.permutation(fit_idx)
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            *inp, y = make_batch(b)
            loss = ((model(*inp) - y) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        vl = evaluate_loss(model, make_batch, val_idx)
        sched.step(vl)
        log(f"      epoch {ep:2d} val_mse {vl:.4f} ({time.time()-t0:.0f}s)")
        if vl < best - 1e-4:
            best, bad, best_ep = vl, 0, ep
            best_state = {k: v.detach().clone() for k, v in
                          model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return best_ep, best


@torch.no_grad()
def evaluate_loss(model, make_batch, idx):
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(idx), 8192):
        *inp, y = make_batch(idx[i:i + 8192])
        tot += float(((model(*inp) - y) ** 2).sum())
        n += y.numel()
    return tot / n


@torch.no_grad()
def predict(model, make_batch, idx):
    model.eval()
    out = []
    for i in range(0, len(idx), 8192):
        *inp, _ = make_batch(idx[i:i + 8192])
        out.append(model(*inp).float().cpu().numpy())
    return np.concatenate(out)


# ======================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="mlp,cnn")
    ap.add_argument("--folds", default="fold1,fold2,fold3,fold4,final")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--L", type=int, default=L)
    ap.add_argument("--cnn_lr", type=float, default=3e-4)
    ap.add_argument("--width", type=int, default=48)
    ap.add_argument("--cnn_emb", type=int, default=1)
    ap.add_argument("--seq_norm", default="global")
    ap.add_argument("--cnn_drop", type=float, default=0.1)
    ap.add_argument("--cnn_wd", type=float, default=1e-5)
    ap.add_argument("--mlp_drop", type=float, default=0.1)
    ap.add_argument("--mlp_in_drop", type=float, default=0.0)
    ap.add_argument("--mlp_wd", type=float, default=1e-5)
    ap.add_argument("--mlp_lr", type=float, default=LR)
    ap.add_argument("--featset", default="own",
                    help="own = stage-02 features; group = 285 group features")
    args = ap.parse_args()
    dev = torch.device(args.device)
    torch.set_num_threads(8)
    logf = open(OUT / f"s12{args.tag}.log", "a")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n"); logf.flush()

    feats = [l.strip() for l in open(CACHE / "feature_list.csv")]
    own = [] if args.featset == "group" else feats
    cols = list(dict.fromkeys(
        ["asset", "ts", "mod"] + own + SEQ_CH
        + [f"y{H}" for H in HORIZONS] + [f"base{H}" for H in HORIZONS]
        + [f"RV_f{H}" for H in HORIZONS]))
    df = pd.read_parquet(CACHE / "features.parquet", columns=cols)
    df = df.sort_values(["asset", "ts"]).reset_index(drop=True)
    assets = sorted(df.asset.unique())
    codes = df.asset.map({a: i for i, a in enumerate(assets)}).to_numpy(np.int64)
    nA = len(assets)
    mon = df.ts.dt.month.to_numpy()
    dates = df.ts.dt.normalize().to_numpy()
    N = len(df)
    log(f"rows {N:,d}, features {len(feats)}, raw channels {len(SEQ_CH)}+3, "
        f"window {args.L}, cnn_lr {args.cnn_lr}, width {args.width}, "
        f"emb {args.cnn_emb}, norm {args.seq_norm}, drop {args.cnn_drop}, "
        f"wd {args.cnn_wd}, device {dev}")

    Y = df[[f"y{H}" for H in HORIZONS]].to_numpy(np.float32)
    if args.featset == "group":
        import grp_io
        feats, norm_cols = grp_io.spec()
        Xf_raw = grp_io.build_aligned(df[["asset", "ts"]])   # float32 memmap
        log(f"group feature set: {len(feats)} features, "
            f"{norm_cols.sum()} normalised per asset (memmap, streamed)")
    else:
        Xf_raw = df[feats].to_numpy(np.float32)
        norm_cols = None
    S_raw = df[SEQ_CH].to_numpy(np.float64)
    # magnitude views of the raw one-minute moves (volatility is about size,
    # not sign); still raw data, no rolling windows
    S_raw = np.concatenate([S_raw, np.log(np.abs(S_raw[:, :3]) + 1e-5)], 1)
    # minutes since previous observed row of the same asset (session breaks
    # and missing minutes become visible to the sequence model)
    gap = df.groupby("asset").ts.diff().dt.total_seconds().div(60).fillna(1e3)
    gap = np.log1p(np.minimum(gap.to_numpy(), 1e3)).astype(np.float32)
    tod = np.stack([np.sin(2 * np.pi * df["mod"] / 390),
                    np.cos(2 * np.pi * df["mod"] / 390)], 1).astype(np.float32)
    # first row of each asset, for window clamping
    start = np.zeros(N, np.int64)
    first = np.r_[0, np.flatnonzero(codes[1:] != codes[:-1]) + 1]
    for k, s in enumerate(first):
        e = first[k + 1] if k + 1 < len(first) else N
        start[s:e] = s

    rows, preds, hist = [], [], []
    t_all = time.time()
    folds = {f[0]: f for f in FOLDS + [FINAL]}
    for fname in args.folds.split(","):
        _, (lo, hi), ev_m = folds[fname]
        tr = (mon >= lo) & (mon <= hi)
        ev = mon == ev_m
        fit, val = inner_split_dates(dates, tr)
        fit_idx, val_idx = np.flatnonzero(fit), np.flatnonzero(val)
        ev_idx = np.flatnonzero(ev)
        ymu, ysd = Y[fit].mean(0), Y[fit].std(0)
        Yt = torch.tensor((Y - ymu) / ysd, device=dev)
        A = torch.tensor(codes, device=dev)
        log(f"[{fname}] fit {len(fit_idx):,d}  val {len(val_idx):,d}  "
            f"eval {len(ev_idx):,d}")

        for mname in args.models.split(","):
            t0 = time.time()
            torch.manual_seed(args.seed)
            if mname == "mlp":
                if norm_cols is not None:
                    Xin = grp_io.prep_fold(Xf_raw, norm_cols, codes, fit, nA,
                                           path=CACHE / f"group_Xz{args.tag}.npy")
                    # copy to the device in row blocks: no full host copy
                    Xt = torch.empty(Xin.shape, dtype=torch.float32, device=dev)
                    for i in range(0, N, 65536):
                        Xt[i:i + 65536] = torch.from_numpy(
                            np.ascontiguousarray(Xin[i:i + 65536])).to(dev)
                    del Xin
                    (CACHE / f"group_Xz{args.tag}.npy").unlink(missing_ok=True)
                else:
                    Xt = torch.tensor(standardise(Xf_raw, fit), device=dev)
                model = MLP(Xt.shape[1], nA, drop=args.mlp_drop,
                            in_drop=args.mlp_in_drop).to(dev)

                def make_batch(b, Xt=Xt):
                    bi = torch.as_tensor(b, device=dev)
                    return Xt[bi], A[bi], Yt[bi]
            else:
                S = (per_asset_standardise(S_raw, codes, fit, nA)
                     if args.seq_norm == "asset"
                     else standardise(S_raw.astype(np.float32), fit))
                S = np.concatenate([S, gap[:, None]], 1)
                St = torch.tensor(S, device=dev)
                Tt = torch.tensor(tod, device=dev)
                st_t = torch.tensor(start, device=dev)
                offs = torch.arange(args.L - 1, -1, -1, device=dev)
                model = SeqCNN(S.shape[1] + 1, nA, width=args.width,
                               drop=args.cnn_drop,
                               use_emb=bool(args.cnn_emb)).to(dev)

                def make_batch(b, St=St, Tt=Tt, st_t=st_t, offs=offs):
                    bi = torch.as_tensor(b, device=dev)
                    idx = bi[:, None] - offs[None, :]
                    valid = idx >= st_t[bi][:, None]
                    idx = torch.maximum(idx, st_t[bi][:, None])
                    x = St[idx] * valid[..., None]
                    x = torch.cat([x, valid[..., None].float()], 2)
                    return x, A[bi], Tt[bi], Yt[bi]

            best_ep, best_val = train(model, make_batch, fit_idx, val_idx,
                                      dev, args.seed, log,
                                      lr=args.mlp_lr if mname == "mlp" else args.cnn_lr,
                                      wd=args.mlp_wd if mname == "mlp" else args.cnn_wd)
            P = predict(model, make_batch, ev_idx) * ysd + ymu
            secs = time.time() - t0
            hist.append(dict(fold=fname, model=mname, best_epoch=best_ep,
                             val_mse_std=best_val, seconds=round(secs),
                             n_params=sum(p.numel() for p in model.parameters())))
            for k, H in enumerate(HORIZONS):
                y = Y[:, k].astype(np.float64)
                base = df[f"base{H}"].to_numpy(np.float64)
                rv = df[f"RV_f{H}"].to_numpy(np.float64)
                flo, fhi = forecast_range(y[tr])
                base_f = clip_forecast(base, flo, fhi)
                p = clip_forecast(P[:, k].astype(np.float64), flo, fhi)
                m = reg_metrics(y[ev_idx], p, base[ev_idx], base_f[ev_idx],
                                rv[ev_idx])
                rows.append(dict(H=H, fold=fname, eval_month=ev_m,
                                 model=mname, **m))
                preds.append(pd.DataFrame(dict(
                    H=np.int8(H), fold=fname, model=mname,
                    asset=df.asset.to_numpy()[ev_idx],
                    ts=df.ts.to_numpy()[ev_idx],
                    mod=df["mod"].to_numpy()[ev_idx],
                    y=y[ev_idx].astype(np.float32),
                    pred=p.astype(np.float32),
                    base_f=base_f[ev_idx].astype(np.float32),
                    rv=rv[ev_idx].astype(np.float32))))
            r = [x for x in rows if x["fold"] == fname and x["model"] == mname]
            log(f"  {mname:4s} {fname}: best epoch {best_ep}, {secs:.0f}s, "
                "R2_vs_base " + " / ".join(f"{x['R2_vs_base']:.3f}" for x in r)
                + f"  (total {time.time()-t_all:.0f}s)")
            del model
            if dev.type == "mps":
                torch.mps.empty_cache()

    tag = args.tag
    pd.DataFrame(rows).to_csv(OUT / f"nn_metrics{tag}.csv", index=False)
    pd.DataFrame(hist).to_csv(OUT / f"nn_training{tag}.csv", index=False)
    pd.concat(preds).to_parquet(OUT / f"nn_predictions{tag}.parquet",
                                index=False)
    log(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
