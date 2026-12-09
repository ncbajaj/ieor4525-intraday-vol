"""Validation-month scoring and row-weighted breakdowns."""

import numpy as np
import pandas as pd

from . import framework as fw
from .config import ALPHA, is_primary
from .data import before_july
from .metrics import pinball

KEYS = ["pipeline", "H", "model"]
BAND_STATS = ["coverage_raw", "coverage_cqr", "width_raw", "width_cqr"]
BREAKDOWNS = {
    "metrics_by_asset.csv": "asset",
    "breakdown_time_of_day.csv": "tod",
    "breakdown_vol_regime.csv": "regime",
    "breakdown_illiquid.csv": "liquidity",
}


def _add_band_stats(frame):
    for suffix, low, high in (("raw", frame.q10, frame.q90),
                              ("cqr", frame.q10_cqr, frame.q90_cqr)):
        frame[f"coverage_{suffix}"] = frame.y.between(low, high)
        frame[f"width_{suffix}"] = np.maximum(high - low, 0)


def _finite_cqr_mean(values, n_inf):
    return values[np.isfinite(values)].mean() if n_inf < len(values) else np.inf


def _score_variant(frame):
    y = frame.y.to_numpy()
    n_inf = int(np.isposinf(frame.width_cqr).sum())
    result = {}
    for suffix, columns in (
        ("raw", ["q10", "q50", "q90"]),
        ("cqr", ["q10_cqr", "q50", "q90_cqr"]),
    ):
        quantiles = frame[columns].to_numpy()
        low, _, high = quantiles.T
        below = np.maximum(low - y, 0)
        above = np.maximum(y - high, 0)
        width = frame[f"width_{suffix}"].to_numpy()
        winkler = width + (2 / ALPHA) * (below + above)
        result[f"winkler_{suffix}"] = _finite_cqr_mean(winkler, n_inf) if suffix == "cqr" else winkler.mean()
        hits = (y[:, None] <= quantiles).mean(axis=0)
        losses = pinball(y[:, None], quantiles)
        for tau, hit, loss in zip((10, 50, 90), hits, losses.T, strict=True):
            result[f"hit_q{tau}_{suffix}"] = hit
            result[f"pinball_q{tau}_{suffix}"] = (
                _finite_cqr_mean(loss, n_inf) if suffix == "cqr" and tau != 50 else loss.mean()
            )
    median = fw.metrics(y, frame.q50.to_numpy(), frame.baseline.to_numpy())
    band_stats = frame[BAND_STATS[:-1]].mean().to_dict()
    band_stats["width_cqr"] = _finite_cqr_mean(frame.width_cqr.to_numpy(), n_inf)
    return dict(n=len(frame), n_inf=n_inf, q50_mae=median["mae"], q50_r2_vs_base=median["r2_vs_base"],
                empty_cqr_rate=(frame.q10_cqr > frame.q90_cqr).mean(), **result,
                **band_stats)


def _group_sums(frame, group_col):
    unbounded = np.isposinf(frame.width_cqr)
    frame = frame.assign(n_inf=unbounded, width_cqr=frame.width_cqr.mask(unbounded, 0))
    grouped = frame.groupby([*KEYS, group_col], dropna=False, sort=False, observed=True)
    totals = grouped[[*BAND_STATS, "n_inf"]].sum()
    totals["n"] = grouped.size()
    return totals.reset_index().rename(columns={group_col: "group"})


def _pool_groups(blocks):
    totals = pd.concat(blocks, ignore_index=True)
    totals = totals.groupby([*KEYS, "group"], as_index=False, dropna=False).sum()
    totals[BAND_STATS[:-1]] = totals[BAND_STATS[:-1]].div(totals.n, axis=0)
    n_finite = totals.n - totals.n_inf
    totals["width_cqr"] = (totals.width_cqr / n_finite).where(n_finite > 0, np.inf)
    return totals


class Evaluation:
    def __init__(self, meta, folds, plot_scope, width_edges):
        self.meta = meta
        self.tod = fw.tod_segment(meta)
        self.regimes, _ = fw.regime_labels(meta, folds={k: fw.FOLDS[k] for k in folds})
        self.plot_scope = plot_scope
        self.width_edges = width_edges
        self.fold_rows = []
        self.breakdown_blocks = {name: [] for name in BREAKDOWNS}
        self.width_blocks = []

    def add_part(self, part, pipeline, H, fold):
        rows = self.meta.index.get_indexer(part.idx)
        if (rows < 0).any():
            raise ValueError("Part contains missing or July row positions")
        observed = self.meta.iloc[rows]
        ts = observed.timestamp.to_numpy()
        before_july(ts)
        _, v0, v1 = fw.FOLDS[fold]
        assert ((ts >= np.datetime64(v0)) & (ts < np.datetime64(v1))).all()
        frame = part.copy()
        observed_rv = observed[f"rv_{H}"].to_numpy()
        frame["y"], _ = fw.target(observed, H)
        frame["baseline"] = np.log(observed_rv + fw.EPS)
        check_cols = ["y", "baseline", "q10", "q50", "q90"]
        finite_cqr = np.isfinite(frame.q10_cqr) & np.isfinite(frame.q90_cqr)
        unbounded = np.isneginf(frame.q10_cqr) & np.isposinf(frame.q90_cqr)
        if not np.isfinite(frame[check_cols].to_numpy()).all() or not (finite_cqr | unbounded).all():
            raise ValueError(f"{pipeline}/{H}/{fold} has non-finite predictions or scoring inputs")

        _add_band_stats(frame)
        for model, group in frame.groupby("model", sort=False):
            self.fold_rows.append(dict(pipeline=pipeline, H=H, fold=fold, model=model,
                                       **_score_variant(group)))

        frame["asset"] = observed.asset.to_numpy()
        frame["tod"] = self.tod[rows]
        frame["regime"] = self.regimes[fold][rows]
        frame["liquidity"] = np.where(frame.asset.isin(["TGP", "USX"]), "illiquid", "rest")
        for filename, group_col in BREAKDOWNS.items():
            self.breakdown_blocks[filename].append(_group_sums(frame, group_col))

        if (pipeline, H) == self.plot_scope:
            finite = np.isfinite(observed_rv)
            binned = frame.loc[finite].assign(
                rv_bin=np.searchsorted(self.width_edges, observed_rv[finite], side="right"),
            )
            self.width_blocks.append(_group_sums(binned[binned.model.map(is_primary)], "rv_bin"))

    def results(self):
        by_fold = pd.DataFrame(self.fold_rows).sort_values(["pipeline", "H", "fold", "model"])
        groups = by_fold.groupby(KEYS)
        finite_means = ["width_cqr", "winkler_cqr", "pinball_q10_cqr", "pinball_q90_cqr"]
        summary = by_fold.replace({metric: {np.inf: np.nan} for metric in finite_means})
        summary = summary.groupby(KEYS).mean(numeric_only=True).drop(columns=["n", "n_inf"])
        for metric in finite_means:
            summary[metric] = summary[metric].fillna(np.inf)
        summary.insert(0, "n_inf", groups.n_inf.sum())
        summary.insert(0, "n", groups.n.sum())
        summary.insert(0, "n_folds", groups.size())
        breakdowns = {name: _pool_groups(blocks) for name, blocks in self.breakdown_blocks.items()}
        width = _pool_groups(self.width_blocks)
        return summary.reset_index(), by_fold, breakdowns, width
