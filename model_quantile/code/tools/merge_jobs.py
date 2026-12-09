"""Merge per-job output directories (model_quantile/jobs/*) into one output directory.

The merge copies validated parts, concatenates bookkeeping CSVs, and records the
merged selection with the shared run settings.
"""
import argparse
import json
import shutil
import sys
from itertools import product
from pathlib import Path

import pandas as pd

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qcqr.config import MODEL_NAMES, PIPELINE_NAMES
from qcqr.data import check_part
from qcqr.framework import FOLDS, HORIZONS

CSVS = ("runtimes.csv", "xgb_tuning.csv", "mondrian_calibration.csv", "dropped_rows.csv")


def _part_names(selection):
    return {f"{pipeline}__H{H}__{fold}__{model}.parquet"
            for pipeline, H, fold, model in product(
                selection["pipelines"], selection["H"], selection["folds"], selection["models"]
            )}


def _check_expected(actual, expected, scope):
    missing = expected - actual
    unexpected = actual - expected
    if missing or unexpected:
        details = []
        if missing:
            details.append("missing parts: " + ", ".join(sorted(missing)))
        if unexpected:
            details.append("unexpected parts: " + ", ".join(sorted(unexpected)))
        raise SystemExit(f"{scope}: {'; '.join(details)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", nargs="+", type=Path)
    parser.add_argument("--into", type=Path, required=True)
    parser.add_argument("--expect-pipelines", nargs="+", choices=PIPELINE_NAMES, default=["pooled"])
    parser.add_argument("--expect-H", nargs="+", type=int, choices=HORIZONS, default=HORIZONS)
    parser.add_argument("--expect-folds", nargs="+", choices=tuple(FOLDS), default=list(FOLDS))
    parser.add_argument("--expect-models", nargs="+", choices=MODEL_NAMES, default=MODEL_NAMES)
    args = parser.parse_args(argv)
    selection = dict(pipelines=args.expect_pipelines, H=args.expect_H,
                     folds=args.expect_folds, models=args.expect_models)

    configs = [json.loads((job / "run_config.json").read_text(encoding="utf-8")) for job in args.jobs]
    settings = [{k: v for k, v in config.items() if k not in {"git_commit", "selection"}}
                for config in configs]
    if any(config != settings[0] for config in settings[1:]):
        raise SystemExit("Jobs disagree on run_config.json; refusing to merge")
    signature = settings[0]["dataset_signature"]

    parts = {}
    for job, config in zip(args.jobs, configs, strict=True):
        job_parts = sorted((job / "parts").glob("*.parquet"))
        for part in job_parts:
            check_part(part, signature, "full")
            if part.name in parts:
                raise SystemExit(f"Duplicate part {part.name}: {parts[part.name]} and {part}")
            parts[part.name] = part
        if "selection" in config:
            _check_expected({part.name for part in job_parts}, _part_names(config["selection"]), str(job))
    _check_expected(parts.keys(), _part_names(selection), "Expected full matrix")

    target = args.into / "parts"
    existing = sorted(target.glob("*.parquet"))
    if existing:
        raise SystemExit(f"Destination {target} already contains parts, including {existing[0].name}")

    csvs = {}
    for name in CSVS:
        frames = []
        for job in args.jobs:
            if (job / name).exists():
                frame = pd.read_csv(job / name)
                if name == "runtimes.csv":
                    frame["run_label"] = job.name
                frames.append(frame)
        if frames:
            csvs[name] = pd.concat(frames, ignore_index=True)

    target.mkdir(parents=True, exist_ok=True)
    for part in parts.values():
        shutil.copy2(part, target / part.name)
    snapshot = {**configs[0], "selection": selection}
    (args.into / "run_config.json").write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
    for name, frame in csvs.items():
        frame.to_csv(args.into / name, index=False)
    print("merged", len(parts), "parts into", args.into)


if __name__ == "__main__":
    main()
