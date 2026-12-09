"""Write the quantile report and redraw coverage and reliability from validation CSVs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from qcqr.config import ALPHA, MODEL_NAMES, TAUS, is_primary

VARIANTS = {"": "split", "refit": "refit", "mondrian": "Mondrian"}
TARGET = 1 - ALPHA
BREAKDOWNS = {
    "metrics_by_asset.csv": "Asset",
    "breakdown_time_of_day.csv": "Time of day",
    "breakdown_vol_regime.csv": "Volatility regime",
    "breakdown_illiquid.csv": "Liquidity group",
}


def _table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    return "\n".join([*lines, *("| " + " | ".join(map(str, row)) + " |" for row in rows)])


def _comparison(a, b, smaller, larger, equal):
    if np.isclose(a, b, rtol=0, atol=1e-12):
        return equal
    return smaller if a < b else larger


def _band_comment(frame, label, *, largest_change=False):
    primary = frame[frame.model.map(is_primary)]
    if primary.empty:
        return ""
    if largest_change:
        gap_raw = (primary.coverage_raw - TARGET).abs()
        gap_cqr = (primary.coverage_cqr - TARGET).abs()
        primary = primary.loc[[(gap_raw - gap_cqr).abs().idxmax()]]

    comments = []
    for row in primary.itertuples():
        raw, cqr = f"{row.coverage_raw:.3f}", f"{row.coverage_cqr:.3f}"
        if raw == cqr:
            coverage = f"was unchanged at {cqr}"
        else:
            direction = _comparison(abs(float(cqr) - TARGET), abs(float(raw) - TARGET),
                                    "moved closer to", "moved further from", "stayed equally close to")
            coverage = f"{direction} the {TARGET:.2f} target ({raw} → {cqr})"
        comments.append(f"For {label(row)}, CQR coverage {coverage}, with mean width "
                        f"{row.width_raw:.3f} → {row.width_cqr:.3f} log units.")
    return "\n\n".join(comments)


def _recommendation(by_fold):
    base, _, suffix = by_fold.model.str.partition("_").to_numpy().T
    paired = by_fold.assign(base=base, variant=[VARIANTS[value] for value in suffix])
    paired = paired[paired.base.isin(("lqr", "xgb"))]
    keys = ["pipeline", "H", "base", "variant"]
    cells = paired.assign(finite_width=paired.width_cqr.replace(np.inf, np.nan)).groupby(keys).agg(
        coverage_cqr=("coverage_cqr", "mean"), width_cqr=("finite_width", "mean"),
        n_inf=("n_inf", "sum"),
    )
    cells["gap"] = (cells.coverage_cqr - TARGET).abs()
    ranked = cells.groupby("variant").agg(gap=("gap", "mean"), width_cqr=("width_cqr", "mean"),
                                         n_inf=("n_inf", "sum"))
    ranked["width_cqr"] = ranked.width_cqr.fillna(np.inf)
    return ranked.sort_values(["gap", "n_inf", "width_cqr"])


def _main_table(frame):
    table = _table(
        ("Pipeline", "Model", "Folds", "Raw coverage", "CQR coverage", "Raw width",
         "CQR width", "Unbounded", "Empty CQR rate", "CQR Winkler", "Median MAE", "Median R² vs naive"),
        [(r.pipeline, r.model, r.n_folds, f"{r.coverage_raw:.3f}", f"{r.coverage_cqr:.3f}",
          f"{r.width_raw:.3f}", f"{r.width_cqr:.3f}", r.n_inf, f"{r.empty_cqr_rate:.3f}",
          f"{r.winkler_cqr:.3f}", f"{r.q50_mae:.3f}", f"{r.q50_r2_vs_base:.3f}")
         for r in frame.itertuples()],
    )
    return table + "\n\n" + _band_comment(frame, lambda r: f"{r.model} ({r.pipeline}, averaged over folds)")


def _matched_width(model, bench):
    """Interpolate between scored bands at common coverage nearest to the nominal target."""
    def points(row):
        bands = [(row.coverage_raw, row.width_raw)]
        if row.n_inf == 0:
            bands.append((row.coverage_cqr, row.width_cqr))
        points = {}
        for coverage, width in bands:
            points[coverage] = min(points.get(coverage, np.inf), width)
        return np.array(sorted(points.items())).T

    mc, mw = points(model)
    bc, bw = points(bench)
    low, high = max(mc[0], bc[0]), min(mc[-1], bc[-1])
    if low > high:
        return np.nan, np.nan
    match = np.clip(TARGET, low, high)
    bench_width = np.interp(match, bc, bw)
    if bench_width <= 0:
        return match, np.nan
    return match, np.interp(match, mc, mw) / bench_width


def _benchmark_table(by_fold):
    results = []
    for pipeline, data in by_fold.groupby("pipeline"):
        bench = data[data.model.eq("bench")].set_index("fold")
        for model, rows in data[~data.model.eq("bench")].groupby("model"):
            rows = rows.set_index("fold")
            common = bench.index.intersection(rows.index)
            if common.empty:
                continue
            numeric = ["coverage_raw", "coverage_cqr", "width_raw", "width_cqr", "n_inf"]
            m = rows.loc[common, numeric].mean()
            b = bench.loc[common, numeric].mean()
            match, ratio = _matched_width(m, b)
            results.append(dict(pipeline=pipeline, model=model, n_folds=len(common),
                                coverage_gap=m.coverage_cqr - b.coverage_cqr,
                                matched_coverage=match, width_ratio=ratio))
    if not results:
        return "This horizon has no learned model and benchmark on the same validation folds."
    fmt = lambda value: f"{value:.3f}" if np.isfinite(value) else "NA"
    table = _table(
        ("Pipeline", "Model", "Paired folds", "CQR coverage gap vs benchmark",
         "Matched coverage", "Model / benchmark width"),
        [(r["pipeline"], r["model"], r["n_folds"], f'{r["coverage_gap"]:+.3f}',
          fmt(r["matched_coverage"]), fmt(r["width_ratio"])) for r in results],
    )
    row = min(results, key=lambda r: r["width_ratio"] if np.isfinite(r["width_ratio"]) else np.inf)
    name = f'{row["model"]} ({row["pipeline"]})'
    if np.isfinite(row["width_ratio"]):
        outcome = _comparison(row["width_ratio"], 1, "better than", "worse than", "tied with")
        comment = (f'{name} was {outcome} the benchmark on width at '
                   f'{row["matched_coverage"]:.3f} coverage (ratio {row["width_ratio"]:.3f}).')
    else:
        comment = "The scored bands did not yield a defined width ratio at common coverage."
    return f'{table}\n\n{comment} The CQR coverage gap for {name} was {row["coverage_gap"]:+.3f}.'


def _hit_table(primary):
    rows = []
    deviations = []
    for r in primary.itertuples():
        for band in ("raw", "cqr"):
            values = []
            for tau in TAUS:
                q = int(tau * 100)
                hit = getattr(r, f"hit_q{q}_{band}")
                loss = getattr(r, f"pinball_q{q}_{band}")
                values.extend([f"{hit:.3f}", f"{loss:.3f}"])
                deviations.append((abs(hit - tau), r.pipeline, r.model, band, tau, hit))
            rows.append((r.pipeline, r.model, band.upper(), *values))
    headers = [label for tau in TAUS for label in (f"Hit {tau:.1f}", f"Pinball {tau:.1f}")]
    table = _table(("Pipeline", "Model", "Band", *headers), rows)
    nearest, furthest = min(deviations), max(deviations)
    _, pipe, model, band, tau, hit = furthest
    return (f"{table}\n\nThe closest hit rate to its nominal quantile was {nearest[-1]:.3f} "
            f"at τ={nearest[-2]:.1f}. The largest gap was {model} ({pipe}, {band.upper()}) "
            f"at τ={tau:.1f}, with a hit rate of {hit:.3f}.")


def _breakdown_table(frame, group_name, all_h=False):
    if frame.empty:
        return "This run has no results for this breakdown."
    index_cols = ["H", "group"] if all_h else ["group"]
    models = [m for m in MODEL_NAMES if m in set(frame.model)]
    rows = []
    for key, group in frame.groupby(index_cols if all_h else "group", sort=False, dropna=False):
        by_model = group.set_index("model")
        cells = []
        for model in models:
            if model not in by_model.index:
                cells.extend(("NA", "NA"))
                continue
            r = by_model.loc[model]
            count = f", {r.n_inf} unbounded" if r.n_inf else ""
            cells.extend((f"{r.coverage_raw:.3f} → {r.coverage_cqr:.3f} (n={r.n}{count})",
                          f"{r.width_raw:.3f} → {r.width_cqr:.3f}"))
        rows.append((*key, *cells) if all_h else (key, *cells))
    headers = [label for model in models for label in (f"{model} coverage", f"{model} width")]
    table = _table(("H (min)", group_name, *headers) if all_h else (group_name, *headers), rows)
    return table + "\n\n" + _band_comment(frame, lambda r: f"{r.model} in {r.group} at H={r.H}",
                                          largest_change=True)


def _deviations(config):
    solver = config["lqr_solver"]
    fit_limit, tune_limit = config["lqr_n_fit"], config["lqr_n_tune"]
    fit_rows = "all eligible rows" if fit_limit is None else f"up to {fit_limit:,} rows"
    tune_rows = "all eligible rows" if tune_limit is None else f"up to {tune_limit:,} rows"
    below_start = " Both caps are below the specification's 150k starting point." if (
        fit_limit is not None and tune_limit is not None and max(fit_limit, tune_limit) < 150_000
    ) else ""
    xgb_limit = config["xgb_n_tune"]
    xgb_rows = "all eligible inner-train rows" if xgb_limit is None else f"at most {xgb_limit:,} inner-train rows"
    fit_comparison = "Both use all eligible rows for split fits and refits."
    if fit_limit is not None:
        fit_comparison = (f"XGBoost uses all eligible inner-train and train rows for its split fit and refit. "
                          f"LQR uses up to {fit_limit:,} sampled rows for each, including the full-window refit. "
                          "Keep the different fitting sample sizes in mind when comparing the models.")

    solver_note = "The run uses that setting."
    if solver != "highs":
        method = {"highs-ipm": "interior-point", "highs-ds": "dual simplex"}[solver]
        reason = "The timings above motivated this choice. " if solver == "highs-ipm" else ""
        solver_note = (f'We chose `solver="{solver}"`, the {method} method in the same HiGHS library. {reason}'
                       'Both settings solve the same linear program. The specification does not explicitly allow '
                       'changing the solver string, so this choice is a deviation.')

    return f'''> Use sklearn.linear_model.QuantileRegressor(solver="highs") ... Fit on a random subsample of training rows (start at 150k) if the full set is too slow.

- **Subsampling.** The specification allows random subsampling when full fits are too slow. Its 150k starting point sets no lower bound. We use {fit_rows} for each fit and refit and {tune_rows} for alpha tuning. On the real pooled fold1/H=15 data with 86 selected features, one `highs` solve took 11 s at 10k rows and 61 s at 25k. Roughly quadratic scaling gives about 25 to 30 min per fit at 133k rows, with 18 fits per unit on the default alpha grid. One `highs-ipm` solve took 17 s at 25k rows and 37 s at 50k. We chose these row settings.{below_start} The specification does not endorse these exact settings.
- **Solver.** The specification calls for `solver="highs"`. {solver_note}
- **XGBoost.** The default run leaves `xgb_params.json` unused and tunes a small grid over `max_depth`, `learning_rate` and `min_child_weight` with early stopping. XGBoost parameters were tuned independently within each fold's training window, not reused from Neil's settings. Grid tuning uses {xgb_rows}. The optional `XGB_PARAMS_PATH` hook supplies a single candidate. Parameters outside the grid and the explicit quantile, evaluation, tree method, tree budget, seed and threading settings use XGBoost library defaults. {fit_comparison}
- **Lasso-selected features.** Split variants use the inner-train selection (`sel_in`). Refit variants use the full-train selection (`sel`). This is stricter than the specification, which only mentions `sel`.
- **Benchmark endpoints.** The residual quantile offsets are clamped with `min(low, 0)` and `max(high, 0)` to keep the naive forecast inside the raw band.
- **Mondrian fallback.** Assets with `n < {config["mondrian_min_n"]}` calibration rows use the pooled correction.'''


def _recommendation_text(by_fold):
    variants = _recommendation(by_fold)
    if variants.empty:
        return "This run has no LQR or XGBoost forecasts for ranking CQR variants."

    table = _table(
        ("CQR variant", "Mean absolute coverage gap", "Mean width (log units)", "Unbounded"),
        [(name, f"{row.gap:.4f}", f"{row.width_cqr:.4f}", int(row.n_inf)) for name, row in variants.iterrows()],
    )
    winner = variants.iloc[0]
    tied = variants[variants.gap - winner.gap < 0.001]
    if len(tied) > 1:
        names = ", ".join(tied.index[:-1]) + f" and {tied.index[-1]}"
        conclusion = (f"The three CQR variants ({names}) are effectively tied on coverage. "
                      if len(tied) == 3 else f"{names} are effectively tied on coverage. ")
        conclusion += "The difference in mean coverage gaps is negligible (less than 0.001)."
    else:
        conclusion = f"The rule recommends {winner.name}, with a mean coverage gap of {winner.gap:.4f}."
        if winner.name != "split" and "split" in variants.index:
            conclusion += (f" Its coverage was closer to {TARGET:.2f} relative to the primary split result "
                           f"(gap {variants.loc['split', 'gap']:.4f}).")
    return (f"Rank LQR and XGBoost variants by their mean absolute gap from {TARGET:.2f} within each pipeline, "
            "horizon and model. Use fewer unbounded intervals and then smaller mean width to break exact ties "
            "in the ranking. This comparison is descriptive and uses the validation months.\n\n"
            f"{table}\n\n{conclusion}")


def write_section(output):
    config = json.loads((output / "run_config.json").read_text(encoding="utf-8"))
    summary = pd.read_csv(output / "val_quantile_metrics.csv")
    by_fold = pd.read_csv(output / "val_quantile_metrics_by_fold.csv")
    primary = summary[summary.model.map(is_primary)]
    primary_folds = by_fold[by_fold.model.map(is_primary)]
    tuning_note = ""
    if not primary.model.eq("xgb").any():
        tuning_note = "\n\nThis run contains only linear QR and/or benchmark forecasts. The XGBoost paragraph describes the project protocol."
    elif (output / "xgb_tuning.csv").exists():
        tuning = pd.read_csv(output / "xgb_tuning.csv")
        if tuning.loc[tuning.chosen, "params_source"].eq("json").any():
            tuning_note = "\n\nSome fits used explicit JSON settings. The XGBoost paragraph describes the default grid-search protocol."

    sections = [f"""# Quantile forecasts and conformal calibration

## Methods

Linear quantile regression fits Lasso-selected features with an L1 penalty. XGBoost fits boosted trees for nonlinear quantiles. Both are machine learning models trained with the pinball loss at quantiles {', '.join(f'{tau:.1f}' for tau in TAUS)}. The benchmark centers its band on log trailing realized volatility. Its endpoints use training-window residuals.

Conformalized quantile regression (CQR) is a model-agnostic calibration layer. Split adjusts the band from the inner-trained model. Refit applies the same adjustment after training on the full window. Mondrian estimates a correction by asset and uses the pooled correction when an asset has too few calibration rows. When the conformal rank exceeds the calibration sample size, the band is unbounded.

Conformal guarantees assume exchangeable observations. Intraday volatility is serially dependent and its distribution can shift across sessions or months. Inner-validation days are used for tuning and early stopping as well as CQR calibration. The specification allows this reuse, which can make coverage estimates slightly optimistic.

### Deviations from the specification

{_deviations(config)}{tuning_note}

## Validation results

Each row weights the available monthly folds equally. Coverage includes unbounded intervals. Mean CQR width and Winkler use finite intervals and show infinity when all intervals in the group are unbounded. Widths are in log units. Empty intervals contribute zero width and retain their miss penalties."""]

    benchmark_intro = """## Benchmark at matched coverage

Compare raw and CQR bands on shared folds. Interpolate widths at the common coverage closest to the nominal target within the observed ranges. NA marks an unavailable match or ratio. The coverage gap is model minus benchmark for the CQR bands. This diagnostic leaves the forecasts and calibration unchanged."""

    for h, frame in summary.groupby("H"):
        sections.append(f"### H={h} minutes\n\n{_main_table(frame)}")
    sections.append(benchmark_intro)
    for h, frame in primary_folds.groupby("H"):
        sections.append(f"### H={h} minutes\n\n{_benchmark_table(frame)}")

    sections.append("## Quantile hits and pinball loss\n\nHits and median pinball loss use all rows. CQR tail pinball loss uses finite intervals.")
    for h, frame in primary.groupby("H"):
        sections.append(f"### H={h} minutes\n\n{_hit_table(frame)}")

    sections.append("## Primary split breakdowns for pooled H=15\n\nEach cell reads from raw to CQR. Breakdowns weight observations equally.")
    for filename, label in BREAKDOWNS.items():
        frame = pd.read_csv(output / filename)
        frame = frame[frame.pipeline.eq("pooled") & frame.model.map(is_primary)]
        sections.append(f"### {label}\n\n{_breakdown_table(frame[frame.H.eq(15)], label)}")
        if label == "Liquidity group" and frame.H.nunique() > 1:
            sections.append(f"### Liquidity across horizons\n\n{_breakdown_table(frame, label, all_h=True)}")

    sections.append(f"## CQR recommendation\n\n{_recommendation_text(by_fold)}")
    sections.append("""## Scope

HAR and EWMA are covered in the linear report §7.1. The July test was not run (RUN_TEST=False).""")

    destination = output / "QUANTILE_SECTION.md"
    destination.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    return destination


if __name__ == "__main__":
    from qcqr.plots import save_figures

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent.parent / "results")
    output = parser.parse_args().output_dir
    print(write_section(output))

    summary = pd.read_csv(output / "val_quantile_metrics.csv")
    breakdowns = {name: pd.read_csv(output / name) for name in (
        "breakdown_time_of_day.csv", "breakdown_vol_regime.csv",
    )}
    scopes = set(zip(summary.pipeline, summary.H))
    scope = min(scopes, key=lambda key: (key[0] != "pooled", key[1] != 15, key))
    save_figures(output, summary, breakdowns, width=None, scope=scope)
