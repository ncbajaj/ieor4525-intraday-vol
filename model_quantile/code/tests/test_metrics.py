"""Small examples with hand-computed finite-sample and scoring results."""

import unittest
from contextlib import redirect_stderr
from io import StringIO
from unittest.mock import patch

import numpy as np
import pandas as pd

from make_section import _matched_width
from qcqr.config import Config
from qcqr.conformal import correction
from qcqr.evaluate import _add_band_stats, _score_variant
from run_quantile import PROJECT, fw, main


class MetricsTest(unittest.TestCase):
    def test_smoke_selection_and_tiny_guard(self):
        with (patch.object(fw, "ROOT", str(PROJECT / "data/features_ffill")),
              patch("run_quantile._run") as run):
            main(["--smoke"])
            output, args = run.call_args.args
            self.assertEqual(output, PROJECT.parent / "results/smoke")  # <repo>/model_quantile/results/smoke
            self.assertEqual((args.pipelines, args.H, args.folds, args.models),
                             (("pooled",), (15,), ("fold1",), ("lqr", "xgb", "bench")))
            self.assertFalse(args.tiny)
            with redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit):
                main(["--tiny"])
            self.assertIn("requires synthetic FEATURES_DIR", stderr.getvalue())
            run.assert_called_once()
        with patch("qcqr.config.os.environ", {}):
            production = Config.from_env()
            tiny = Config.from_env(tiny=True)
        self.assertEqual((production.lqr_solver, production.lqr_n_fit, production.lqr_n_tune),
                         ("highs-ipm", 50_000, 20_000))
        self.assertEqual(production.xgb_n_tune, 400_000)
        self.assertEqual(production.xgb_max_trees, 2000)
        self.assertEqual(tiny.xgb_max_trees, 120)
        self.assertLess(tiny.lqr_n_fit, production.lqr_n_fit)

    def test_benchmark_width_at_matched_coverage(self):
        model = pd.Series(dict(coverage_raw=0.7, width_raw=1., coverage_cqr=0.9, width_cqr=3., n_inf=0))
        bench = pd.Series(dict(coverage_raw=0.75, width_raw=3., coverage_cqr=0.85, width_cqr=5., n_inf=0))
        match, ratio = _matched_width(model, bench)
        self.assertAlmostEqual(match, 0.8)
        self.assertAlmostEqual(ratio, 0.5)
        bench["coverage_raw"] = 0.95
        bench["n_inf"] = 1
        self.assertTrue(np.isnan(_matched_width(model, bench)[1]))

    def test_correction_order_statistic(self):
        scores = np.array([2, -7, 0, 8, -5, -1, 4, 1, 5, 7])
        self.assertEqual(correction(scores), 7)  # k=9, not the largest score
        self.assertEqual(correction([-3, -2, -1, -4]), -1)
        for n in range(4):
            with self.subTest(n=n):
                self.assertEqual(correction(np.arange(n)), np.inf)
        self.assertEqual(correction(np.arange(10), alpha=0.05), np.inf)

    def test_metrics_hand_computed(self):
        frame = pd.DataFrame(dict(
            y=[0., 2., 5.], baseline=[1., 1., 1.],
            q10=[-1., 1., 0.], q50=[0., 2., 1.], q90=[1., 3., 2.],
            q10_cqr=[-0.5, 3., -np.inf], q90_cqr=[0.5, 1., np.inf],
        ))
        _add_band_stats(frame)
        self.assertTrue(frame.width_cqr.eq([1, 0, np.inf]).all())
        actual = _score_variant(frame)
        expected = dict(
            coverage_raw=2/3, hit_q10_raw=0, hit_q50_raw=2/3, hit_q90_raw=2/3,
            pinball_q10_raw=0.7/3, pinball_q50_raw=2/3, pinball_q90_raw=2.9/3,
            width_raw=2, winkler_raw=12, q50_mae=4/3, q50_r2_vs_base=1-16/18,
            coverage_cqr=2/3, hit_q10_cqr=1/3, hit_q90_cqr=2/3,
            pinball_q10_cqr=0.475, pinball_q90_cqr=0.475,
            width_cqr=0.5, winkler_cqr=10.5, empty_cqr_rate=1/3, n_inf=1,
        )
        for metric, value in expected.items():
            with self.subTest(metric=metric):
                self.assertAlmostEqual(actual[metric], value)


if __name__ == "__main__":
    unittest.main()
