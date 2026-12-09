"""Run resumable quantile/CQR units or assemble their validation outputs."""

import argparse
import json
import os
import subprocess
from contextlib import contextmanager
from dataclasses import asdict
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

if __name__ == "__main__":
    # Set vendor thread limits before NumPy or scikit-learn initializes BLAS.
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                     "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = os.environ.get("N_THREADS", "6")

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from joblib import parallel_config
from threadpoolctl import threadpool_limits

# Layout: this file is <repo>/model_quantile/code/run_quantile.py.
CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parents[1]
RESULTS_DIR = CODE_DIR.parent / "results"  # <repo>/model_quantile/results

# Default input: the group repo keeps its feature matrices in <repo>/features_ffill.
# An explicit FEATURES_DIR still wins. Must run before qcqr.framework is imported.
os.environ.setdefault("FEATURES_DIR", str(REPO_ROOT / "features_ffill"))

from qcqr import framework as fw
from qcqr.config import DEFAULT_XGB_GRID, MODEL_NAMES, PIPELINE_NAMES, Config
from qcqr.conformal import calibrate
from qcqr.data import (
    FORMAT_VERSION, PART_FORMAT, PART_MODE, PART_SIGNATURE,
    BaselineRowsError, check_part, dataset_signature, fold_table, load_dataset, make_fold,
)
from qcqr.models import LQRConvergenceError, benchmark, linear_quantiles, xgb_quantiles

PROJECT = CODE_DIR


class StageTimes:
    def __init__(self):
        self.seconds = {}

    @contextmanager
    def __call__(self, stage):
        start = perf_counter()
        try:
            yield
        finally:
            self.seconds[stage] = self.seconds.get(stage, 0) + perf_counter() - start


def _record_csv(path, key, records, *, append=False):
    table = pd.DataFrame([{**key, **row} for row in records])
    if path.exists():
        older = pd.read_csv(path)
        if append:
            if "mode" not in older:
                older["mode"] = "legacy"
        else:
            same = pd.DataFrame({col: older[col].eq(value) for col, value in key.items()}).all(axis=1)
            older = older.loc[~same]
        table = pd.concat([older, table], ignore_index=True)
    temp = path.with_suffix(".csv.partial")
    table.to_csv(temp, index=False)
    temp.replace(path)


def _part_path(output, pipeline, H, fold, model):
    return output / "parts" / f"{pipeline}__H{H}__{fold}__{model}.parquet"


def _run_unit(fold, pipeline, model, output, path, config, signature, mode):
    key = dict(pipeline=pipeline, H=fold.H, fold=fold.name, model=model)
    timed = StageTimes()
    tuning = None
    if model == "lqr":
        try:
            forecasts = linear_quantiles(fold, config, timed)
        except LQRConvergenceError as error:
            with (output / "warnings.log").open("a") as log:
                print(f"pipeline={pipeline} mode={mode} count=1 {error}", file=log)
            raise
    elif model == "xgb":
        forecasts, tuning = xgb_quantiles(fold, config, timed)
    else:
        forecasts = benchmark(fold, timed)
    with timed("cqr"):
        frame, mondrian = calibrate(fold, forecasts, model, pipeline, config.mondrian_min_n)
    table = pa.Table.from_pandas(frame, preserve_index=False)
    table = table.replace_schema_metadata({
        PART_SIGNATURE: json.dumps(signature).encode(),
        PART_FORMAT: FORMAT_VERSION,
        PART_MODE: mode.encode(),
    })
    with TemporaryDirectory(prefix=".unit-", dir=path.parent) as temp:
        staged = Path(temp) / path.name
        pq.write_table(table, staged)
        if tuning is not None:
            _record_csv(output / "xgb_tuning.csv", key, tuning)
        _record_csv(output / "mondrian_calibration.csv", key, mondrian)
        _record_csv(output / "runtimes.csv", {**key, "mode": mode}, [
            dict(stage=stage, seconds=seconds) for stage, seconds in timed.seconds.items()
        ], append=True)
        staged.replace(path)
    print(f"{pipeline} H={fold.H} {fold.name} {model} "
          f"{sum(timed.seconds.values()):.2f}s " +
          ", ".join(f"{stage}={seconds:.2f}s" for stage, seconds in timed.seconds.items()),
          flush=True)


def _write_run_config(output, config, signature, mode, selection):
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT, stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None

    snapshot = asdict(config)
    if config.xgb_grid is None and config.xgb_params_path is None:
        snapshot["xgb_grid"] = DEFAULT_XGB_GRID
    if config.xgb_params_path is not None:
        snapshot["xgb_params_path"] = str(config.xgb_params_path)
    snapshot.update(mode=mode, dataset_signature=signature, git_commit=commit, selection=selection)

    output.mkdir(parents=True, exist_ok=True)
    staged = output / "run_config.json.partial"
    staged.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
    staged.replace(output / "run_config.json")


def _run(output, args):
    config = Config.from_env(args.tiny)
    mode = "tiny_smoke" if args.tiny and args.smoke else (
        "tiny" if args.tiny else "smoke" if args.smoke else "full"
    )
    signature = dataset_signature()
    selection = dict(pipelines=args.pipelines, H=args.H, folds=args.folds, models=args.models)
    _write_run_config(output, config, signature, mode, selection)
    pending = []
    for pipeline, H, name, model in product(args.pipelines, args.H, args.folds, args.models):
        part = _part_path(output, pipeline, H, name, model)
        if part.exists() and not args.force:
            check_part(part, signature, mode)
            print(f"Skipping {part.name}", flush=True)
        else:
            pending.append((pipeline, H, name, model, part))
    if not pending:
        return
    output.joinpath("parts").mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=config.n_threads), parallel_config(n_jobs=config.n_threads):
        dataset = load_dataset(args.pipelines)
        print(fold_table(dataset, args.pipelines, args.H, args.folds).to_string(index=False), flush=True)
        previous = None
        for pipeline, H, name, model, part in pending:
            if (pipeline, H, name) != previous:
                fold = make_fold(dataset, pipeline, H, name)
                _record_csv(output / "dropped_rows.csv", dict(pipeline=pipeline, H=H, fold=name), [
                    dict(n_dropped_inner_val=fold.n_dropped_inner_val, n_dropped_val=fold.n_dropped_val),
                ])
                previous = pipeline, H, name
            _run_unit(fold, pipeline, model, output, part, config, signature, mode)


def _parse_list(parser, value, choices, convert=str):
    try:
        items = tuple(dict.fromkeys(convert(item.strip()) for item in value.split(",")))
    except ValueError:
        parser.error(f"Invalid list {value!r}. Choose from {list(choices)}.")
    if not items or any(item not in choices for item in items):
        parser.error(f"Invalid list {value!r}. Choose from {list(choices)}.")
    return items


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipelines", default="pooled")
    parser.add_argument("--H")
    parser.add_argument("--folds")
    parser.add_argument("--models")
    parser.add_argument("--smoke", action="store_true", help="Select pooled H=15 fold1 and all models")
    parser.add_argument("--tiny", action="store_true", help="Use small fitting budgets with fixtures under tmp/")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--assemble", action="store_true")
    parser.add_argument("--output-dir", type=Path, help="Directory for parts and assembled outputs")
    args = parser.parse_args(argv)
    args.pipelines = _parse_list(parser, args.pipelines, PIPELINE_NAMES)
    args.H = _parse_list(parser, args.H or ("15" if args.smoke else "5,15,30"), fw.HORIZONS, int)
    args.folds = _parse_list(
        parser, args.folds or ("fold1" if args.smoke else ",".join(fw.FOLDS)), fw.FOLDS,
    )
    args.models = _parse_list(parser, args.models or ",".join(MODEL_NAMES), MODEL_NAMES)
    if args.smoke and (args.pipelines != ("pooled",) or args.H != (15,)
                       or args.folds != ("fold1",) or set(args.models) != set(MODEL_NAMES)):
        parser.error("--smoke selects pooled H=15 fold1 with lqr,xgb,bench.")
    root = Path(fw.ROOT).resolve()
    project_tmp = PROJECT / "tmp"
    development = root.is_relative_to(project_tmp)
    if args.tiny and not development:
        parser.error("--tiny requires synthetic FEATURES_DIR under the project's tmp/ directory.")
    default_output = project_tmp / "model_quantile" if development else RESULTS_DIR
    if args.smoke:
        default_output /= "smoke"
    elif args.tiny:
        default_output /= "tiny"
    output = (args.output_dir or default_output).resolve()
    if development and not output.is_relative_to(project_tmp):
        parser.error("Fixture outputs must stay under the project's tmp/ directory.")
    if args.smoke and not development and output != default_output:
        parser.error("Production smoke outputs go to model_quantile/results/smoke/.")
    if args.assemble:
        from qcqr.assemble import assemble

        assemble(output)
    else:
        try:
            _run(output, args)
        except BaselineRowsError as error:
            _record_csv(output / "dropped_rows.csv", error.key, [error.counts])
            raise


if __name__ == "__main__":
    main()
