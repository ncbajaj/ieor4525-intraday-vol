"""Aligned input data, chronological splits and fit/score boundaries."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import framework as fw

PART_SIGNATURE = b"qcqr_dataset"
PART_FORMAT = b"qcqr_format"
PART_MODE = b"qcqr_mode"
FORMAT_VERSION = b"2"
JULY = np.datetime64("2021-07-01")
META_COLUMNS = ["asset", "timestamp"] + [
    f"{prefix}_{h}" for prefix in ("rv_fwd", "rv", "fwd_filled") for h in fw.HORIZONS
]


def before_july(timestamps):
    assert not fw.RUN_TEST, "The July test is disabled"
    assert np.all(timestamps < JULY), "A fit, prediction, calibration or score row reaches July"


def _eligible(meta):
    return np.ones(len(meta), bool) if fw.RUN_TEST else (meta.timestamp < JULY).to_numpy()


def load_meta():
    """Read only the columns needed for assembly, in the same order as load()."""
    meta = pd.read_parquet(Path(fw.ROOT) / "features.parquet", columns=META_COLUMNS)
    return meta.loc[_eligible(meta)]


def dataset_signature():
    """Identify the same inputs and row order even after copying files to another host."""
    root = Path(fw.ROOT).resolve()
    signature = {}
    for name in ("feature_list.csv", "features.parquet", "features_norm.parquet"):
        path = root / name
        with path.open("rb") as source:
            signature[name] = hashlib.file_digest(source, "sha256").hexdigest()
    return signature


def check_part(path, signature, mode=None):
    metadata = pq.read_schema(path).metadata or {}
    if PART_SIGNATURE not in metadata or json.loads(metadata[PART_SIGNATURE]) != signature:
        raise ValueError(f"{path} was built from different inputs. Rerun its unit with --force.")
    if metadata.get(PART_FORMAT) != FORMAT_VERSION:
        raise ValueError(f"{path} uses an older model implementation. Rerun its unit with --force.")
    if mode is not None and metadata.get(PART_MODE) != mode.encode():
        raise ValueError(f"{path} belongs to a different run mode. Use a separate output directory.")


@dataclass
class Dataset:
    meta: pd.DataFrame
    pipes: dict
    pipe_rows: dict


def load_dataset(pipelines):
    meta, _, feats, raw, raw_blocks, znames, norm, norm_blocks = fw.load()
    keep = _eligible(meta)
    if not keep.all():
        meta, raw, norm = meta.loc[keep], raw[keep], norm[keep]
    before_july(meta.timestamp.to_numpy())
    pipes, pipe_rows = fw.build_pipes(meta, feats, raw, raw_blocks, znames, norm, norm_blocks)
    return Dataset(meta, {key: pipes[key] for key in pipelines}, pipe_rows)


@dataclass
class Fold:
    meta: pd.DataFrame
    X: np.ndarray
    names: list
    H: int
    name: str
    train: np.ndarray
    inner_train: np.ndarray
    inner_val: np.ndarray
    val: np.ndarray
    y: np.ndarray
    offset: np.ndarray
    baseline: np.ndarray
    n_dropped_inner_val: int
    n_dropped_val: int

    @property
    def timestamps(self):
        return self.meta.timestamp.to_numpy()

    def check(self, rows, allowed):
        """Assert both the July cutoff and membership in the intended fitting/scoring set."""
        before_july(self.timestamps[rows])
        assert np.isin(rows, allowed).all(), f"Rows outside the {self.name} stage window"


class BaselineRowsError(ValueError):
    def __init__(self, pipeline, H, name, inner_val, val):
        self.key = dict(pipeline=pipeline, H=H, fold=name)
        self.counts = dict(n_dropped_inner_val=inner_val, n_dropped_val=val)
        super().__init__(f"{pipeline}/{H}/{name} has no usable calibration or validation rows "
                         f"after dropping {inner_val} inner-val and {val} val rows")


def make_fold(dataset, pipeline, H, name):
    meta = dataset.meta
    X, names, _, offset, _ = dataset.pipes[pipeline]
    y, offset = fw.target(meta, H, offset=offset)
    train, val, ts = fw.split_rows(meta, y, fw.FOLDS[name], dataset.pipe_rows.get(pipeline))
    inner_mask = fw.inner_mask(ts, train)
    if not len(val) or inner_mask is None or not inner_mask.any() or inner_mask.all():
        raise ValueError(f"{pipeline}/{H}/{name} lacks fitting, calibration or validation rows")
    inner_train, inner_val = train[~inner_mask], train[inner_mask]
    with np.errstate(divide="ignore", invalid="ignore"):
        baseline = np.log(meta[f"rv_{H}"].to_numpy() + fw.EPS)
    finite = np.isfinite(baseline)
    n_dropped_inner_val = int((~finite[inner_val]).sum())
    n_dropped_val = int((~finite[val]).sum())
    train = train[~inner_mask | finite[train]]
    inner_val, val = inner_val[finite[inner_val]], val[finite[val]]
    if not len(inner_val) or not len(val):
        raise BaselineRowsError(pipeline, H, name, n_dropped_inner_val, n_dropped_val)
    before_july(ts[train])
    before_july(ts[val])
    assert ts[inner_train].max() < ts[inner_val].min()
    assert ts[train].max() < ts[val].min()
    return Fold(meta, X, names, H, name, train, inner_train, inner_val, val, y, offset,
                baseline, n_dropped_inner_val, n_dropped_val)


def fold_table(dataset, pipelines, horizons, folds):
    rows = []
    for pipeline in pipelines:
        for H in horizons:
            for name in folds:
                f = make_fold(dataset, pipeline, H, name)
                rows.append(dict(pipeline=pipeline, H=H, fold=name, train=len(f.train),
                                 inner_train=len(f.inner_train), inner_val=len(f.inner_val),
                                 val=len(f.val)))
    return pd.DataFrame(rows)
