"""Verbatim copy of the static per-asset normalization in her updated model.ipynb (commit 9eef8d2, cell 1):
MIN_STAT_DAYS, _enough_days() and group_scale(). Nothing changed. Used to give XGBoost her new pooled+id+norm features."""
import numpy as np, pandas as pd
MIN_STAT_DAYS = 10

def group_scale(Xtr, Xte, gtr, gte, cols, qstep=1):
    """static per-asset winsorize (0.1%/99.9%) + standardize of the columns `cols`; the statistics of every asset come from
    that asset's own training rows and are applied unchanged to its evaluation rows (assets without training rows -> NaN -> imputed)"""
    Xtr = Xtr.copy(); Xte = Xte.copy(); cols = np.asarray(cols)
    for g in np.unique(gtr):
        a = np.where(gtr == g)[0]; b = np.where(gte == g)[0]; Z = Xtr[np.ix_(a, cols)]
        lo, hi = np.nanquantile(Z[::qstep], [0.001, 0.999], axis=0)
        Z = np.clip(Z, lo, hi); mu = np.nanmean(Z, 0); sd = np.nanstd(Z, 0); bad = ~(sd > 1e-12); sd[bad] = 1
        Z = (Z - mu) / sd; Z[:, bad] = 0; Xtr[np.ix_(a, cols)] = Z
        if len(b):
            W = (np.clip(Xte[np.ix_(b, cols)], lo, hi) - mu) / sd; W[:, bad] = 0; Xte[np.ix_(b, cols)] = W
    miss = np.where(~np.isin(gte, np.unique(gtr)))[0]
    if len(miss): Xte[np.ix_(miss, cols)] = np.nan
    return Xtr, Xte

def _enough_days(ts, idx, grp):
    """assets with at least MIN_STAT_DAYS trading days among the rows idx"""
    nd = pd.Series(ts[idx].astype("datetime64[D]")).groupby(grp[idx]).nunique()
    return nd[nd >= MIN_STAT_DAYS].index.to_numpy()
