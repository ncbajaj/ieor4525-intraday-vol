"""Trace the exact rows used by the models and the validation assembly."""

import contextlib
import importlib
import unittest
import warnings
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from qcqr import evaluate, framework as fw, models
from qcqr.assemble import assemble
from qcqr.config import TAUS, Config
from qcqr.conformal import PREDICTION_COLUMNS, calibrate, correction
from qcqr.data import JULY, dataset_signature, load_dataset, make_fold
from run_quantile import _part_path, _run_unit
from tests.make_synthetic import SYNTH, make_synthetic


def importable(name):
    try:
        return importlib.import_module(name) is not None
    except (ImportError, OSError):
        return False
    except Exception as exc:
        if exc.__class__.__name__ == "XGBoostError" and "libomp" in str(exc):
            return False
        raise


class TracedRows(np.ndarray):
    """Carry explicit source rows alongside each test matrix."""

    def __new__(cls, values, rows):
        matrix = np.asarray(values).view(cls)
        matrix.rows = rows.copy()
        return matrix


class LeakageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        SYNTH.parent.mkdir(parents=True, exist_ok=True)
        temp = TemporaryDirectory(prefix="q2-test-", dir=SYNTH.parent)
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.inputs = make_synthetic(cls.root / "synth")
        cls.original = pd.read_parquet(cls.inputs / "features.parquet")
        with patch.object(fw, "ROOT", str(cls.inputs)):
            cls.dataset = load_dataset(["pooled", "pooled+id+norm"])

    def test_linear_fit_predict_and_calibration_boundaries(self):
        fold = make_fold(self.dataset, "pooled", 15, "fold2")
        calls = []
        selection = {}
        estimator = models.QuantileRegressor
        prep, take = models.prep, models._lqr_features
        run_linear = fw.run_linear

        def record_features(fold, rows, selected):
            feature_calls.append(selected)
            return TracedRows(take(fold, rows, selected), rows)

        def record_prep(X_fit, X_eval):
            tf, te = prep(np.asarray(X_fit), np.asarray(X_eval))
            return TracedRows(tf, X_fit.rows), TracedRows(te, X_eval.rows)

        def record_lasso(meta, X, *args, **kwargs):
            np.testing.assert_array_equal(meta.index, fold.meta.index.to_numpy()[fold.train])
            self.assertTrue(np.all(meta.timestamp.to_numpy() < JULY))
            np.testing.assert_array_equal(X, fold.X[fold.train])
            result = run_linear(meta, X, *args, **kwargs)
            selection.update({key: result[key][fold.name] for key in ("sel", "sel_in")})
            return result

        class TracedQuantile:
            def __init__(self, **kwargs):
                self.model = estimator(**kwargs)

            def fit(self, X, y):
                np.testing.assert_array_equal(y, fold.y[X.rows])
                calls.append((stage, "fit", X.rows))
                self.model.fit(np.asarray(X), y)
                return self

            def predict(self, X):
                calls.append((stage, "predict", X.rows))
                return self.model.predict(np.asarray(X))

        stage = None
        feature_calls = []

        @contextlib.contextmanager
        def timed(name):
            nonlocal stage
            stage = name
            yield

        config = replace(Config(), lqr_n_fit=180, lqr_n_tune=120, lqr_alphas=(0, 0.001))
        with (threadpool_limits(limits=2), patch.object(models, "QuantileRegressor", TracedQuantile),
              patch.object(models, "prep", record_prep), patch.object(models, "_lqr_features", record_features),
              patch.object(fw, "run_linear", side_effect=record_lasso) as lasso,
              patch("qcqr.conformal.correction", wraps=correction) as quantile):
            forecasts = models.linear_quantiles(fold, config, timed)
            part, _ = calibrate(fold, forecasts, "lqr", "pooled")
        lasso.assert_called_once()
        for selected, key in zip(feature_calls, ["sel_in"] * 4 + ["sel"] * 2, strict=True):
            self.assertIs(selected, selection[key])

        for _, _, rows in calls:
            self.assertTrue(np.all(fold.timestamps[rows] < JULY))
        tune_fits = [rows for s, op, rows in calls if (s, op) == ("lqr_tune", "fit")]
        tune_preds = [rows for s, op, rows in calls if (s, op) == ("lqr_tune", "predict")]
        refits = [rows for s, op, rows in calls if (s, op) == ("lqr_fit", "fit")]
        outer_preds = [rows for s, op, rows in calls if (s, op) == ("predict", "predict")]
        rng = np.random.default_rng(config.seed)
        tune, split, refit = [
            np.sort(rng.choice(rows, size, replace=False))
            for rows, size in ((fold.inner_train, 120), (fold.inner_train, 180), (fold.train, 180))
        ]
        for observed, expected in ((tune_fits, [tune] * 6), (tune_preds, [fold.inner_val] * 6),
                                   (refits, [split] * 3 + [refit] * 3),
                                   (outer_preds, [np.r_[fold.inner_val, fold.val]] * 3 + [fold.val] * 3)):
            for got, want in zip(observed, expected, strict=True):
                np.testing.assert_array_equal(got, want)

        y = fold.y[fold.inner_val] + fold.offset[fold.inner_val]
        scores = np.maximum(forecasts.inner_val[:, 0] - y, y - forecasts.inner_val[:, 2])
        np.testing.assert_array_equal(quantile.call_args_list[0].args[0], scores)
        assets = fold.meta.asset.to_numpy()
        for call, asset in zip(quantile.call_args_list[1:], np.unique(assets[fold.inner_val]), strict=True):
            np.testing.assert_array_equal(call.args[0], scores[assets[fold.inner_val] == asset])

        evaluator = evaluate.Evaluation(fold.meta, ["fold2"], ("pooled", 15), np.array([]))
        original_score = evaluate._score_variant

        def record_score(frame):
            np.testing.assert_array_equal(frame.idx, fold.meta.index[fold.val])
            return original_score(frame)

        with patch.object(evaluate, "_score_variant", side_effect=record_score) as score:
            evaluator.add_part(part, "pooled", 15, "fold2")
        self.assertEqual(score.call_count, 3)

    def test_lqr_solver_passed_to_every_estimator(self):
        fold = make_fold(self.dataset, "pooled", 15, "fold2")
        with patch("qcqr.config.os.environ", {
            "LQR_SOLVER": "highs-ds", "LQR_N_FIT": "30", "LQR_N_TUNE": "20",
        }):
            config = Config.from_env()
        with (patch.object(models, "lasso_selection", return_value=([0], [0])),
              patch.object(models, "QuantileRegressor", wraps=models.QuantileRegressor) as estimator):
            models.linear_quantiles(fold, config, lambda _: contextlib.nullcontext())
        # Each alpha and tau is tried in tuning, followed by one split and one refit per tau.
        expected_taus = [tau for tau in TAUS for _ in config.lqr_alphas] + list(TAUS) * 2
        self.assertEqual([call.kwargs["quantile"] for call in estimator.call_args_list], expected_taus)
        self.assertEqual([call.kwargs["solver"] for call in estimator.call_args_list],
                         ["highs-ds"] * len(expected_taus))

    def test_benchmark_rows_and_offsets(self):
        quantile = np.quantile
        for pipeline in ("pooled", "pooled+id+norm"):
            with self.subTest(pipeline=pipeline):
                fold = make_fold(self.dataset, pipeline, 15, "fold3")
                with patch.object(models.np, "quantile", wraps=quantile) as offsets:
                    forecasts = models.benchmark(fold, lambda _: contextlib.nullcontext())
                for call, rows in zip(offsets.call_args_list, [fold.inner_train, fold.train], strict=True):
                    valid = np.isfinite(fold.baseline[rows])
                    raw_y, _ = fw.target(fold.meta.iloc[rows], fold.H)
                    np.testing.assert_allclose(call.args[0], (raw_y - fold.baseline[rows])[valid])
                for pred, rows in [(forecasts.inner_val, fold.inner_val), (forecasts.split_val, fold.val),
                                   (forecasts.refit_val, fold.val)]:
                    np.testing.assert_array_equal(pred[:, 1], np.log(fold.meta.rv_15.to_numpy()[rows] + fw.EPS))
                    self.assertTrue(np.all(np.diff(pred, axis=1) >= 0))
                    self.assertTrue(np.all(fold.timestamps[rows] < JULY))
                shifted = replace(fold, y=fold.y + 10)
                forecasts = models.benchmark(shifted, lambda _: contextlib.nullcontext())
                np.testing.assert_array_equal(forecasts.split_val[:, 0], fold.baseline[fold.val])
                np.testing.assert_array_equal(forecasts.split_val[:, 1], fold.baseline[fold.val])

    def test_assemble_idx_roundtrip(self):
        output = self.root / "assembly"
        output.joinpath("parts").mkdir(parents=True)
        with patch.object(fw, "ROOT", str(self.inputs)):
            signature = dataset_signature()
            for name in ("fold1", "fold2"):
                for pipeline in ("pooled", "pooled+id+norm"):
                    fold = make_fold(self.dataset, pipeline, 15, name)
                    _run_unit(fold, pipeline, "bench", output, _part_path(output, pipeline, 15, name, "bench"),
                              Config(), signature, "tiny")
            assemble(output)
        predictions = pd.read_parquet(output / "val_quantile_predictions.parquet")
        self.assertEqual(list(predictions.columns), PREDICTION_COLUMNS)
        # July rows precede some validation rows in the source, so filtering leaves gaps in original indices.
        self.assertTrue((self.original.index[self.original.timestamp.ge(JULY)].min() < predictions.idx.max()))
        for (pipeline, name), frame in predictions.groupby(["pipeline", "fold"]):
            fold = make_fold(self.dataset, pipeline, 15, name)
            _, start, end = fw.FOLDS[name]
            ts = self.dataset.meta.loc[frame.idx, "timestamp"]
            self.assertTrue(ts.between(start, end, inclusive="left").all())
            for _, variant in frame.groupby("model"):
                np.testing.assert_array_equal(variant.idx, self.dataset.meta.index[fold.val])

    def test_baseline_drops_from_all_model_windows(self):
        fold = make_fold(self.dataset, "pooled", 15, "fold2")
        self.assertEqual(fold.n_dropped_inner_val, 1)
        self.assertEqual(fold.n_dropped_val, 1)
        self.assertTrue(np.isfinite(fold.baseline[np.r_[fold.inner_val, fold.val]]).all())
        np.testing.assert_array_equal(fold.train, np.sort(np.r_[fold.inner_train, fold.inner_val]))
        self.assertFalse(np.isin(np.flatnonzero(~np.isfinite(fold.baseline)), fold.train).any())

    def test_mondrian_fallback(self):
        fold = make_fold(self.dataset, "pooled", 15, "fold2")
        assets = fold.meta.asset.to_numpy()
        aapl = fold.inner_val[assets[fold.inner_val] == "AAPL"][:2]
        tgp = fold.inner_val[assets[fold.inner_val] == "TGP"][:60]
        fold = replace(fold, inner_val=np.r_[aapl, tgp])
        y = fold.y[fold.inner_val]
        scores = np.arange(len(y))[::-1]
        calibration = np.column_stack((y - scores, y, y - scores))
        outer = np.tile([-10., -5., 0.], (len(fold.val), 1))
        forecasts = models.Predictions(calibration, outer, outer)
        part, records = calibrate(fold, forecasts, "bench", "pooled")
        audit = pd.DataFrame(records).set_index("asset")
        self.assertEqual(audit.n_cal.to_dict(), {"AAPL": 2, "COIN": 0, "TGP": 60})
        self.assertEqual(audit.fallback.to_dict(), {"AAPL": True, "COIN": True, "TGP": False})
        self.assertEqual(audit.q.AAPL, correction(scores))
        self.assertEqual(audit.q.COIN, correction(scores))
        self.assertEqual(audit.q.TGP, correction(scores[2:]))
        band = part[part.model == "bench_mondrian"]
        np.testing.assert_array_equal(band.q90_cqr, audit.loc[assets[fold.val], "q"].to_numpy())

    def test_unbounded_fold_aggregation(self):
        evaluator = evaluate.Evaluation(self.dataset.meta, ["fold1", "fold2"], ("pooled", 15), np.array([]))
        for name in ("fold1", "fold2"):
            fold = make_fold(self.dataset, "pooled", 15, name)
            fold = replace(fold, inner_val=fold.inner_val[:3] if name == "fold1" else fold.inner_val,
                           val=fold.val[:7])
            forecasts = models.benchmark(fold, lambda _: contextlib.nullcontext())
            part, _ = calibrate(fold, forecasts, "bench", "pooled")
            evaluator.add_part(part, "pooled", 15, name)
        summary, by_fold, breakdowns, _ = evaluator.results()
        all_inf = by_fold[by_fold.fold.eq("fold1")]
        self.assertTrue(all_inf.coverage_cqr.eq(1).all())
        self.assertTrue(all_inf.n_inf.eq(7).all())
        self.assertTrue(np.isposinf(all_inf.width_cqr).all())
        self.assertTrue(summary.n_inf.eq(7).all())
        self.assertTrue(np.isfinite(summary.width_cqr).all())
        by_asset = breakdowns["metrics_by_asset.csv"]
        self.assertTrue(by_asset.n_inf.eq(7).all())
        self.assertTrue(np.isfinite(by_asset.width_cqr).all())

    def test_load_drops_july_and_preserves_row_positions(self):
        july = self.original.timestamp.ge("2021-07-01")
        self.assertGreater(july.sum(), 0)
        np.testing.assert_array_equal(self.dataset.meta.index, self.original.index[~july])
        self.assertTrue((self.dataset.meta.timestamp < JULY).all())

    def test_guard_rejects_july_even_if_given_an_allowed_index(self):
        fold = make_fold(self.dataset, "pooled", 15, "fold2")
        row = fold.val[0]
        meta = fold.meta.copy()
        meta.iloc[row, meta.columns.get_loc("timestamp")] = pd.Timestamp("2021-07-01")
        with self.assertRaisesRegex(AssertionError, "July"):
            replace(fold, meta=meta).check(np.array([row]), fold.val)

    def test_normalized_pipe_excludes_coin_warmup_and_missing_offsets(self):
        fold = make_fold(self.dataset, "pooled+id+norm", 15, "fold3")
        coin = fold.meta.asset.eq("COIN")
        coin_days = fold.meta.timestamp[coin].dt.normalize().unique()
        kept_dates = fold.meta.timestamp.iloc[np.r_[fold.train, fold.val]].dt.normalize()
        self.assertTrue(np.isfinite(fold.offset[np.r_[fold.train, fold.val]]).all())
        mature_coin = coin & fold.meta.timestamp.dt.normalize().ge(coin_days[fw.WARMUP_DAYS])
        self.assertTrue(np.intersect1d(fold.val, np.flatnonzero(mature_coin)).size)
        early_coin_rows = np.flatnonzero(coin & ~mature_coin)
        self.assertFalse(np.isin(early_coin_rows, np.r_[fold.train, fold.val]).any())
        self.assertTrue((kept_dates.to_numpy() < JULY).all())

    def test_lqr_convergence_failure_is_logged(self):
        fold = make_fold(self.dataset, "pooled", 15, "fold2")
        output = self.root / "warning"
        output.mkdir()

        def fail(*args):
            warnings.warn("test HiGHS numerical failure", models.ConvergenceWarning)

        path = _part_path(output, "pooled", 15, "fold2", "lqr")
        with (patch.object(models.QuantileRegressor, "fit", fail),
              patch.object(models, "lasso_selection", return_value=([0], [0])),
              self.assertRaisesRegex(models.LQRConvergenceError, "fold2 H=15 lqr_tune tau=0.1 alpha=0")):
            _run_unit(fold, "pooled", "lqr", output, path, Config(lqr_n_tune=20), {}, "tiny")
        self.assertIn("count=1 fold2 H=15 lqr_tune tau=0.1 alpha=0", (output / "warnings.log").read_text())
        self.assertFalse(path.exists())

    @unittest.skipUnless(importable("xgboost"), "XGBoost requires a working OpenMP runtime")
    def test_xgb_fit_predict_boundaries(self):
        import xgboost as xgb

        fold = make_fold(self.dataset, "pooled", 15, "fold2")
        config = replace(Config(), n_threads=2, xgb_grid={"max_depth": [2]},
                         xgb_n_tune=120, xgb_max_trees=35)
        constructor = xgb.XGBRegressor
        rng = np.random.default_rng(config.seed)
        tune_rows = np.sort(rng.choice(fold.inner_train, config.xgb_n_tune, replace=False))
        fit_windows = [tune_rows, fold.inner_train, fold.train]
        predict_windows = [(fold.inner_val,), (fold.inner_val, fold.val), (fold.val,)]
        fits, predictors = [], []

        class TracedXGB:
            def __init__(self, **params):
                self.model = constructor(**params)
                self.index = len(predictors)
                self.predict_rows = iter(predict_windows[self.index])
                predictors.append(self)

            @property
            def best_iteration(self):
                return self.model.best_iteration

            def fit(self, X, y, **kwargs):
                rows = fit_windows[self.index]
                np.testing.assert_array_equal(X, fold.X[rows])
                np.testing.assert_array_equal(y, fold.y[rows])
                assert np.all(fold.timestamps[rows] < JULY)
                if self.index < 2:
                    (X_eval, y_eval), = kwargs["eval_set"]
                    np.testing.assert_array_equal(X_eval, fold.X[fold.inner_val])
                    np.testing.assert_array_equal(y_eval, fold.y[fold.inner_val])
                else:
                    assert "eval_set" not in kwargs
                fits.append(self.index)
                self.model.fit(X, y, **kwargs)
                return self

            def predict(self, X):
                rows = next(self.predict_rows)
                np.testing.assert_array_equal(X, fold.X[rows])
                assert np.all(fold.timestamps[rows] < JULY)
                return self.model.predict(X)

        with patch.object(xgb, "XGBRegressor", TracedXGB):
            predictions, records = models.xgb_quantiles(fold, config, lambda _: contextlib.nullcontext())
        self.assertEqual(fits, [0, 1, 2])
        self.assertTrue(all(not list(model.predict_rows) for model in predictors))
        self.assertEqual(predictions.split_val.shape, (len(fold.val), 3))
        chosen, = records
        self.assertTrue(chosen["chosen"])
        self.assertEqual(chosen["n_tune_fit"], len(tune_rows))
        self.assertEqual(chosen["n_inner_fit"], len(fold.inner_train))
        self.assertEqual(chosen["best_iteration"], predictors[1].best_iteration)
        trees = predictors[1].best_iteration + 1
        self.assertEqual(chosen["inner_trees"], trees)
        self.assertEqual(chosen["refit_trees"], round(trees * len(fold.train) / len(fold.inner_train)))


if __name__ == "__main__":
    unittest.main()
