"""Check the report wording and coverage plot limits with synthetic inputs."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from make_section import BREAKDOWNS, _band_comment, _deviations, _recommendation, _recommendation_text, write_section
from qcqr.config import Config
from qcqr.plots import _coverage_limits


class CoveragePlotTest(unittest.TestCase):
    def test_limits_for_clustered_or_missing_coverage(self):
        for values in ([0.76, 0.83], [], [np.nan, np.inf, -np.inf]):
            with self.subTest(values=values):
                self.assertEqual(_coverage_limits(values), (0.70, 0.90))

    def test_limits_expand_for_finite_coverage_extremes(self):
        low, high = _coverage_limits([[0.62, np.nan], [np.inf, 0.94]])
        self.assertAlmostEqual(low, 0.60)
        self.assertAlmostEqual(high, 0.96)
        self.assertLess(low, 0.80)
        self.assertGreater(high, 0.80)
        self.assertEqual(_coverage_limits([0.0, 1.0]), (0.0, 1.0))


class SectionTest(unittest.TestCase):
    def test_deviations_use_run_snapshot(self):
        config = dict(lqr_solver="highs-ds", lqr_n_fit=1_234, lqr_n_tune=567,
                      xgb_n_tune=8_901, mondrian_min_n=23)
        row = dict(pipeline="pooled", H=15, model="xgb", fold="fold1", n_folds=1,
                   coverage_raw=0.78, coverage_cqr=0.81, width_raw=1., width_cqr=1.1,
                   n_inf=0, empty_cqr_rate=0., winkler_cqr=1.2, q50_mae=0.5, q50_r2_vs_base=0.1)
        for band in ("raw", "cqr"):
            for percentile in (10, 50, 90):
                row[f"hit_q{percentile}_{band}"] = percentile / 100
                row[f"pinball_q{percentile}_{band}"] = 0.1

        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            (output / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
            for suffix in ("", "_by_fold"):
                pd.DataFrame([row]).to_csv(output / f"val_quantile_metrics{suffix}.csv", index=False)
            groups = pd.DataFrame([dict(row, group="Group", n=10)])
            for filename in BREAKDOWNS:
                groups.to_csv(output / filename, index=False)

            section = write_section(output).read_text(encoding="utf-8")

        deviations = section.split("### Deviations from the specification\n\n", 1)[1]
        deviations = deviations.split("\n\n## Validation results", 1)[0]
        self.assertIn('> Use sklearn.linear_model.QuantileRegressor(solver="highs") ... '
                      'Fit on a random subsample of training rows (start at 150k) if the full set is too slow.',
                      deviations)
        self.assertIn("up to 1,234 rows for each fit and refit and up to 567 rows for alpha tuning", deviations)
        self.assertIn('We chose `solver="highs-ds"`, the dual simplex method', deviations)
        self.assertIn("Both settings solve the same linear program.", deviations)
        self.assertIn("at most 8,901 inner-train rows", deviations)
        self.assertIn("`xgb_params.json` unused", deviations)
        self.assertIn("XGBoost parameters were tuned independently within each fold's training window, "
                      "not reused from Neil's settings.", deviations)
        self.assertIn("`XGB_PARAMS_PATH` hook", deviations)
        self.assertIn("LQR uses up to 1,234 sampled rows for each, including the full-window refit", deviations)
        self.assertIn("`min(low, 0)` and `max(high, 0)`", deviations)
        self.assertIn("`n < 23`", deviations)
        self.assertIn("Split variants use the inner-train selection (`sel_in`).", deviations)
        self.assertIn("Refit variants use the full-train selection (`sel`).", deviations)
        self.assertIn("For xgb (pooled, averaged over folds), CQR coverage moved closer", section)
        self.assertIn("The rule recommends split", section)
        self.assertNotIn("relative to the primary split result", section)

    def test_uncapped_rows_and_spec_solver(self):
        config = vars(Config(lqr_solver="highs", lqr_n_fit=None, lqr_n_tune=None, xgb_n_tune=None))
        deviations = _deviations(config)
        self.assertIn("all eligible rows for each fit and refit and all eligible rows for alpha tuning", deviations)
        self.assertIn('The specification calls for `solver="highs"`. The run uses that setting.', deviations)
        self.assertIn("all eligible inner-train rows", deviations)
        self.assertNotIn("Both caps are below", deviations)

    def test_band_comment_describes_each_primary_model(self):
        frame = pd.DataFrame([
            ("lqr", 0.75, 0.81, 1.0, 1.2),
            ("xgb", 0.79, 0.83, 1.4, 1.7),
            ("bench", 0.78, 0.82, 1.3, 1.3),
            ("xgb_mondrian", 0.45, 0.8, 1.4, 2.5),
        ], columns=["model", "coverage_raw", "coverage_cqr", "width_raw", "width_cqr"])
        comments = _band_comment(frame, lambda row: row.model).split("\n\n")
        self.assertEqual(len(comments), 3)
        self.assertIn("lqr, CQR coverage moved closer to the 0.80 target (0.750 → 0.810)", comments[0])
        self.assertIn("mean width 1.000 → 1.200 log units", comments[0])
        self.assertIn("xgb, CQR coverage moved further from the 0.80 target (0.790 → 0.830)", comments[1])
        self.assertIn("bench, CQR coverage stayed equally close to the 0.80 target (0.780 → 0.820)", comments[2])
        breakdown_comment = _band_comment(frame, lambda row: row.model, largest_change=True)
        self.assertEqual(breakdown_comment, comments[0])

    def test_band_comment_uses_display_precision(self):
        for raw, cqr, expected in (
            (0.7947, 0.7952, "was unchanged at 0.795"),
            (0.7994, 0.8013, "stayed equally close to the 0.80 target (0.799 → 0.801)"),
        ):
            with self.subTest(raw=raw, cqr=cqr):
                frame = pd.DataFrame([dict(model="lqr", coverage_raw=raw, coverage_cqr=cqr,
                                           width_raw=1.0, width_cqr=1.2)])
                self.assertEqual(_band_comment(frame, lambda row: row.model),
                                 f"For lqr, CQR coverage {expected}, with mean width 1.000 → 1.200 log units.")

    def test_recommendation_treats_negligible_gap_differences_as_ties(self):
        by_fold = pd.DataFrame([
            ("lqr", 0.79728),
            ("lqr_mondrian", 0.79733),
            ("lqr_refit", 0.79650),
        ], columns=["model", "coverage_cqr"]).assign(pipeline="pooled", H=15, width_cqr=1.0, n_inf=0)
        text = _recommendation_text(by_fold)
        self.assertIn("The three CQR variants (Mondrian, split and refit) are effectively tied", text)
        self.assertIn("The difference in mean coverage gaps is negligible", text)
        self.assertNotIn("closer", text)
        self.assertNotIn("recommends", text)

        by_fold.loc[by_fold.model.eq("lqr_refit"), "coverage_cqr"] = 0.79
        text = _recommendation_text(by_fold)
        self.assertIn("Mondrian and split are effectively tied", text)
        self.assertNotIn("closer", text)

    def test_recommendation_excludes_benchmark_and_omits_split_self_comparison(self):
        by_fold = pd.DataFrame([
            ("lqr", "fold1", 0.74),
            ("lqr", "fold2", 0.88),
            ("xgb", "fold1", 0.81),
            ("lqr_refit", "fold1", 0.77),
            ("xgb_refit", "fold1", 0.83),
            ("bench", "fold1", 0.35),
            ("bench_refit", "fold1", 0.80),
            ("bench_mondrian", "fold1", 0.80),
        ], columns=["model", "fold", "coverage_cqr"]).assign(pipeline="pooled", H=15, width_cqr=1.0, n_inf=0)
        ranking = _recommendation(by_fold)
        self.assertEqual(ranking.index.tolist(), ["split", "refit"])
        self.assertAlmostEqual(ranking.loc["split", "gap"], 0.01)
        self.assertAlmostEqual(ranking.loc["refit", "gap"], 0.03)
        text = _recommendation_text(by_fold)
        self.assertIn("The rule recommends split, with a mean coverage gap of 0.0100.", text)
        self.assertNotIn("relative to the primary split result", text)

        by_fold.loc[by_fold.model.isin(["lqr_refit", "xgb_refit"]), "coverage_cqr"] = 0.80
        text = _recommendation_text(by_fold)
        self.assertIn("The rule recommends refit", text)
        self.assertIn("closer to 0.80 relative to the primary split result (gap 0.0100)", text)
        self.assertIn("no LQR or XGBoost forecasts", _recommendation_text(by_fold[by_fold.model.str.startswith("bench")]))
