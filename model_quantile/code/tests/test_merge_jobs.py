"""Exercise the CLI snapshots and merge with synthetic Parquet parts."""

import contextlib
import json
import subprocess
import sys
import unittest
from io import StringIO
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import run_quantile
from qcqr.data import FORMAT_VERSION, PART_FORMAT, PART_MODE, PART_SIGNATURE
from tools.merge_jobs import main as merge_jobs

SIGNATURE = {"features.parquet": "synthetic"}
PROJECT = Path(__file__).resolve().parents[1]


def _write_part(path, mode="full", signature=SIGNATURE):
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table({"idx": [1]}).replace_schema_metadata({
        PART_SIGNATURE: json.dumps(signature).encode(),
        PART_FORMAT: FORMAT_VERSION,
        PART_MODE: mode.encode(),
    })
    pq.write_table(table, path)
    return path


class MergeJobsTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / "merged"
        self.expect = ["--expect-pipelines", "pooled", "--expect-H", "5", "15",
                       "--expect-folds", "fold1", "--expect-models", "bench"]

    def _job(self, name, **overrides):
        job = self.root / name
        job.mkdir()
        config = dict(dataset_signature=SIGNATURE, mode="full", n_threads=4)
        config.update(overrides)
        (job / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
        return job

    def _merge(self, *jobs):
        merge_jobs([*map(str, jobs), "--into", str(self.output), *self.expect])

    def test_duplicate_unit(self):
        first = self._job("H5")
        second = self._job("H15")
        for job in (first, second):
            _write_part(job / "parts" / "pooled__H5__fold1__bench.parquet")
        with self.assertRaisesRegex(SystemExit, "Duplicate part pooled__H5__fold1__bench"):
            self._merge(first, second)
        self.assertFalse(self.output.exists())

    def test_disagreeing_configs(self):
        first = self._job("H5")
        second = self._job("H15", n_threads=2)
        with self.assertRaisesRegex(SystemExit, "Jobs disagree on run_config.json"):
            self._merge(first, second)
        self.assertFalse(self.output.exists())

    def test_missing_and_unexpected_units_in_legacy_jobs(self):
        job = self._job("legacy")
        _write_part(job / "parts" / "pooled__H5__fold1__bench.parquet")
        with self.assertRaisesRegex(SystemExit, "missing parts: pooled__H15__fold1__bench"):
            self._merge(job)
        self.assertFalse(self.output.exists())

        _write_part(job / "parts" / "pooled__H15__fold1__bench.parquet")
        _write_part(job / "parts" / "pooled__H30__fold1__bench.parquet")
        with self.assertRaisesRegex(SystemExit, "unexpected parts: pooled__H30__fold1__bench"):
            self._merge(job)
        self.assertFalse(self.output.exists())

    def test_each_recorded_selection_is_checked_even_with_complete_union(self):
        job = self._job("H5", selection=dict(pipelines=["pooled"], H=[5], folds=["fold1"], models=["bench"]))
        other = self._job("H15")
        _write_part(job / "parts" / "pooled__H15__fold1__bench.parquet")
        _write_part(other / "parts" / "pooled__H5__fold1__bench.parquet")
        with self.assertRaisesRegex(SystemExit, "H5: missing parts: pooled__H5__fold1__bench"):
            self._merge(job, other)
        self.assertFalse(self.output.exists())

    def test_bad_part_metadata(self):
        job = self._job("legacy")
        _write_part(job / "parts" / "pooled__H5__fold1__bench.parquet")
        last = job / "parts" / "pooled__H15__fold1__bench.parquet"
        for kwargs, message in [({"mode": "smoke"}, "different run mode"),
                                ({"signature": {}}, "different inputs")]:
            with self.subTest(kwargs=kwargs):
                _write_part(last, **kwargs)
                with self.assertRaisesRegex(ValueError, message):
                    self._merge(job)
                self.assertFalse(self.output.exists())

    def test_cli_merges_default_matrix_and_labels_runtime_sources(self):
        folds, models = [f"fold{i}" for i in range(1, 5)], ["lqr", "xgb", "bench"]
        jobs = []
        source_parts = []
        for horizon in (5, 15, 30):
            # Cover both legacy and new snapshots in the same merge.
            config = {"selection": dict(pipelines=["pooled"], H=[horizon], folds=folds, models=models)}
            job = self._job(f"H{horizon}", **(config if horizon != 15 else {}))
            jobs.append(job)
            for fold, model in product(folds, models):
                source_parts.append(_write_part(job / "parts" / f"pooled__H{horizon}__{fold}__{model}.parquet"))
            (job / "runtimes.csv").write_text(f"H,mode,seconds\n{horizon},full,1.0\n", encoding="utf-8")
            (job / "xgb_tuning.csv").write_text(f"H,inner_pinball\n{horizon},1.0\n", encoding="utf-8")

        result = subprocess.run(
            [sys.executable, "tools/merge_jobs.py", *map(str, jobs), "--into", str(self.output)],
            cwd=PROJECT, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("merged 36 parts", result.stdout)
        targets = {part.name for part in (self.output / "parts").iterdir()}
        self.assertEqual(targets, {part.name for part in source_parts})
        for part in source_parts:
            self.assertEqual(part.read_bytes(), (self.output / "parts" / part.name).read_bytes())
        runtimes = pd.read_csv(self.output / "runtimes.csv")
        self.assertEqual(runtimes.run_label.tolist(), ["H5", "H15", "H30"])
        self.assertNotIn("run_label", pd.read_csv(jobs[0] / "runtimes.csv"))
        self.assertNotIn("run_label", pd.read_csv(self.output / "xgb_tuning.csv"))
        merged = json.loads((self.output / "run_config.json").read_text(encoding="utf-8"))
        self.assertEqual(merged["selection"], dict(pipelines=["pooled"], H=[5, 15, 30], folds=folds, models=models))


class RunSelectionTest(unittest.TestCase):
    def test_run_config_records_resolved_cli_selection_even_when_parts_are_skipped(self):
        temporary = PROJECT / "tmp"
        temporary.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=temporary) as root:
            output = Path(root) / "run"
            pipeline, horizon, fold, models = "pooled+id+norm", 30, "fold2", ["bench", "lqr"]
            for model in models:
                _write_part(run_quantile._part_path(output, pipeline, horizon, fold, model), mode="tiny")
            with (patch.object(run_quantile.fw, "ROOT", str(Path(root) / "features")),
                  patch.object(run_quantile, "dataset_signature", return_value=SIGNATURE),
                  patch.object(run_quantile, "load_dataset", side_effect=AssertionError("expected a skipped run")),
                  contextlib.redirect_stdout(StringIO())):
                run_quantile.main(["--tiny", "--pipelines", pipeline, "--H", str(horizon), "--folds", fold,
                                   "--models", ",".join(models), "--output-dir", str(output)])
            snapshot = json.loads((output / "run_config.json").read_text(encoding="utf-8"))
        self.assertEqual(snapshot["selection"], dict(pipelines=[pipeline], H=[horizon], folds=[fold], models=models))
        self.assertEqual(snapshot["dataset_signature"], SIGNATURE)
        self.assertEqual(snapshot["mode"], "tiny")
