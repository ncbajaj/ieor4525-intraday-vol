"""
Memory-safe access to the group's 285 features (stage 14 output).

The feature matrix is 732,783 x 285 float32 (~0.84 GB).  Holding it in a
pandas frame, merging it, copying it per fold and casting it to float64 (what
stages 12/15 used to do) needs 6-8 GB per process and ran the 16 GB machine
out of memory.  Here everything streams:

  build_aligned()  column batches from the parquet -> cache/group_X.npy
                   (float32 memmap, rows in the stage-02 (asset, ts) order)
  prep_fold()      per-asset z-score of the columns the group marks as
                   normalised, then global median fill / z-score / clip,
                   training statistics only, column block by column block
                   -> cache/group_Xz.npy (float32 memmap, reused per fold)
  row_blocks()     row-chunk iterator for models that cannot take a memmap

Peak extra memory is one column block (N x 16 float64, ~95 MB).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from common import CACHE, ROOT

SRC = CACHE / "group_features.parquet"
RAW = CACHE / "group_X.npy"
STD = CACHE / "group_Xz.npy"
COLS_PER_BLOCK = 16
ROWS_PER_BLOCK = 65536


def spec():
    s = pd.read_csv(ROOT / "group_features" / "feature_list.csv",
                    encoding="utf-8-sig")
    return list(s.feature), np.array(s.normalized.astype(bool))


def build_aligned(keys: pd.DataFrame) -> np.memmap:
    """keys: the stage-02 frame's [asset, ts] in the row order the models use."""
    feats, _ = spec()
    pf = pq.ParquetFile(SRC)
    gk = pf.read(columns=["asset", "ts"]).to_pandas()
    same = (len(gk) == len(keys)
            and (gk.asset.to_numpy() == keys.asset.to_numpy()).all()
            and (gk.ts.to_numpy() == keys.ts.to_numpy()).all())
    if not same:                      # row map instead of a full-frame merge
        gk["_g"] = np.arange(len(gk))
        m = keys[["asset", "ts"]].merge(gk, on=["asset", "ts"], how="left")
        gidx = m["_g"].to_numpy()
    del gk
    if RAW.exists():
        X = np.load(RAW, mmap_mode="r")
        if X.shape == (len(keys), len(feats)):
            return X
    X = np.lib.format.open_memmap(RAW, mode="w+", dtype=np.float32,
                                  shape=(len(keys), len(feats)))
    for c0 in range(0, len(feats), COLS_PER_BLOCK):
        cs = feats[c0:c0 + COLS_PER_BLOCK]
        blk = np.column_stack([pf.read(columns=[c]).column(0)
                               .to_numpy(zero_copy_only=False)
                               .astype(np.float32, copy=False) for c in cs])
        if not same:
            out = np.full((len(keys), len(cs)), np.nan, np.float32)
            ok = ~np.isnan(gidx)
            out[ok] = blk[gidx[ok].astype(np.int64)]
            blk = out
        X[:, c0:c0 + len(cs)] = blk
        del blk
    X.flush()
    del X
    return np.load(RAW, mmap_mode="r")


def _asset_z(x, codes, fit, n_assets):
    """per-asset z-score of a float64 column block, in place (stage-12 rule)."""
    for a in range(n_assets):
        sel = codes == a
        f = sel & fit
        src = x[f] if f.sum() > 100 else x[fit]
        med = np.nanmedian(src, 0)
        src = np.where(np.isfinite(src), src, med)
        mu, sd = src.mean(0), src.std(0)
        sd = np.where(sd < 1e-12, 1.0, sd)
        xa = x[sel]
        xa = np.where(np.isfinite(xa), xa, med)
        x[sel] = np.clip((xa - mu) / sd, -8, 8)
    return x


def prep_fold(Xraw, norm_cols, codes, fit, n_assets, path=STD) -> np.memmap:
    N, D = Xraw.shape
    Z = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                  shape=(N, D))
    for c0 in range(0, D, COLS_PER_BLOCK):
        c1 = min(D, c0 + COLS_PER_BLOCK)
        x = np.asarray(Xraw[:, c0:c1], dtype=np.float64)
        nc = norm_cols[c0:c1]
        if nc.any():
            x[:, nc] = _asset_z(x[:, nc], codes, fit, n_assets)
        x = x.astype(np.float32)          # stage-12 did the global step in f32
        med = np.nanmedian(x[fit], 0)
        bad = ~np.isfinite(x)
        if bad.any():
            x[bad] = np.broadcast_to(med, x.shape)[bad]
        mu, sd = x[fit].mean(0), x[fit].std(0)
        sd = np.where(sd < 1e-9, 1.0, sd)
        Z[:, c0:c1] = np.clip((x - mu) / sd, -6, 6)
        del x, bad
    Z.flush()
    del Z
    return np.load(path, mmap_mode="r")


def row_blocks(idx, size=ROWS_PER_BLOCK):
    for i in range(0, len(idx), size):
        yield idx[i:i + size]
