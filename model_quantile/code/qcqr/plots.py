"""Three validation figures for the primary split variants."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import ALPHA, TAUS, is_primary
from .framework import REGIMES, TOD_SEGS

MODEL_LABELS = {"bench": "Benchmark", "lqr": "Linear QR", "xgb": "XGBoost QR"}
COLORS = {"bench": "#555B65", "lqr": "#156B8A", "xgb": "#A54829"}
STYLES = {"raw": ("--", "o", "Raw"), "cqr": ("-", "s", "CQR")}
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "figure.titlesize": 14,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#E2E7EC",
    "legend.frameon": False,
    "figure.facecolor": "white",
    "savefig.dpi": 160,
}


def _scope(frame, pipeline, H):
    return frame[(frame.pipeline == pipeline) & (frame.H == H) & frame.model.map(is_primary)]


def _coverage_limits(values):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if not finite.size:
        return 0.70, 0.90
    return (max(0.0, min(0.70, finite.min() - 0.02)),
            min(1.0, max(0.90, finite.max() + 0.02)))


def _band_lines(ax, frame, metric, groups):
    for model, data in frame.groupby("model", sort=False):
        data = data.set_index("group").reindex(groups)
        for suffix, (line, marker, name) in STYLES.items():
            ax.plot(range(len(groups)), data[f"{metric}_{suffix}"], linestyle=line, marker=marker,
                    color=COLORS[model], markersize=4, label=f"{MODEL_LABELS[model]} · {name}")
    ax.set_xticks(range(len(groups)), groups)


def _figure_legend(figure, *axes):
    entries = {}
    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()
        entries.update(zip(labels, handles))
    columns = max(1, (len(entries) + 1) // 2)
    figure.legend(entries.values(), entries.keys(), loc="outside lower center", ncols=columns)


def save_figures(output, summary, breakdowns, width, scope):
    """Save validation plots; width bins are available during prediction assembly."""
    pipeline, H = scope
    subtitle = f"{pipeline} · {H}-minute horizon · primary split"
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True, layout="constrained")
        displayed_coverage = []
        for ax, filename, title, categories in (
            (axes[0], "breakdown_time_of_day.csv", "Time of day (ET)", [s[0] for s in TOD_SEGS]),
            (axes[1], "breakdown_vol_regime.csv", "Trailing market volatility regime", REGIMES),
        ):
            frame = _scope(breakdowns[filename], *scope)
            frame = frame[frame.group.isin(categories)]
            displayed_coverage.extend(frame[["coverage_raw", "coverage_cqr"]].to_numpy().ravel())
            _band_lines(ax, frame, "coverage", categories)
            ax.axhline(1 - ALPHA, color="#828A94", linewidth=1, linestyle=":",
                       label=f"Nominal {1 - ALPHA:.2f}", zorder=1)
            ax.set_title(title)
        axes[0].set_ylim(_coverage_limits(displayed_coverage))
        axes[0].set_ylabel("Empirical coverage")
        _figure_legend(figure, *axes)
        figure.suptitle(f"Prediction band coverage\n{subtitle}")
        figure.savefig(output / "fig_coverage_tod_regime.png")
        plt.close(figure)

        figure, ax = plt.subplots(figsize=(7.2, 4.6), layout="constrained")
        for row in _scope(summary, *scope).itertuples():
            for suffix, (line, marker, name) in STYLES.items():
                hits = [getattr(row, f"hit_q{int(100 * tau)}_{suffix}") for tau in TAUS]
                ax.plot(TAUS, hits, linestyle=line, marker=marker, color=COLORS[row.model],
                        markersize=5, label=f"{MODEL_LABELS[row.model]} · {name}")
        ax.plot([0, 1], [0, 1], color="#828A94", linestyle=":", label="Ideal", zorder=1)
        ax.set(xlabel="Nominal quantile", ylabel="Empirical hit rate", xlim=(0, 1), ylim=(0, 1),
               xticks=TAUS)
        _figure_legend(figure, ax)
        figure.suptitle(f"Quantile reliability\n{subtitle}")
        figure.savefig(output / "fig_reliability.png")
        plt.close(figure)

        if width is None:
            return

        figure, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
        groups = sorted(width.group.unique())
        _band_lines(ax, width, "width", groups)
        ax.set_xticks(range(len(groups)), [f"{group + 1}" for group in groups])
        ax.set(xlabel=f"Trailing {H}-minute realized volatility bin (low to high)",
               ylabel="Mean width (log units)")
        _figure_legend(figure, ax)
        figure.suptitle(f"Band width by realized volatility\n{subtitle}")
        figure.savefig(output / "fig_width_vs_rv.png")
        plt.close(figure)
