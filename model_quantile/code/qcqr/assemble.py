"""Stream completed model units into the validation deliverables."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq

from . import framework as fw
from .config import MODEL_NAMES, PIPELINE_NAMES
from .conformal import PREDICTION_COLUMNS
from .data import before_july, check_part, dataset_signature, load_meta
from .evaluate import Evaluation
from .plots import save_figures


@dataclass(frozen=True)
class Part:
    path: Path
    pipeline: str
    H: int
    fold: str
    model: str

    @classmethod
    def from_path(cls, path, signature):
        check_part(path, signature)
        pipeline, horizon, fold, model = path.stem.split("__")
        H = int(horizon.removeprefix("H"))
        if pipeline not in PIPELINE_NAMES or H not in fw.HORIZONS or fold not in fw.FOLDS or model not in MODEL_NAMES:
            raise ValueError(f"Unexpected part name {path.name}")
        return cls(path, pipeline, H, fold, model)

    def validate(self, frame):
        if list(frame.columns) != PREDICTION_COLUMNS or frame.empty:
            raise ValueError(f"Invalid prediction schema or empty part {self.path}")
        keys = dict(pipeline=self.pipeline, H=self.H, fold=self.fold)
        if any(not frame[key].eq(value).all() for key, value in keys.items()):
            raise ValueError(f"Prediction keys disagree with the filename {self.path}")
        variants = [self.model, f"{self.model}_refit", f"{self.model}_mondrian"]
        if set(frame.model) != set(variants) or frame.duplicated(["model", "idx"]).any():
            raise ValueError(f"Missing variants or repeated prediction rows in {self.path}")
        primary = np.sort(frame.loc[frame.model == self.model, "idx"].to_numpy())
        for variant in variants[1:]:
            if not np.array_equal(primary, np.sort(frame.loc[frame.model == variant, "idx"].to_numpy())):
                raise ValueError(f"Variant row sets disagree in {self.path}")
        if not ((frame.q10 <= frame.q50) & (frame.q50 <= frame.q90)).all():
            raise ValueError(f"Raw quantile crossing in {self.path}")


def _plot_settings(parts, meta):
    # Prefer the same pipeline and horizon as the project's smoke comparison.
    scopes = {(part.pipeline, part.H) for part in parts}
    scope = min(scopes, key=lambda key: (key[0] != "pooled", key[1] != 15, key))
    used = np.zeros(len(meta), dtype=bool)
    for part in parts:
        if (part.pipeline, part.H) != scope:
            continue
        idx = pq.read_table(part.path, columns=["idx"]).column("idx").to_numpy()
        rows = meta.index.get_indexer(idx)
        if (rows < 0).any():
            raise ValueError(f"{part.path} has row positions unavailable before July")
        used[rows] = True
    rv = meta[f"rv_{scope[1]}"].to_numpy()
    rv = rv[used & np.isfinite(rv)]
    edges = np.unique(np.quantile(rv, np.arange(1, 10) / 10)) if rv.size else np.array([])
    return scope, edges


def assemble(output):
    paths = sorted((output / "parts").glob("*.parquet"))
    if not paths:
        raise ValueError(f"No completed parts in {output / 'parts'}")
    signature = dataset_signature()
    parts = [Part.from_path(path, signature) for path in paths]
    meta = load_meta()
    before_july(meta.timestamp.to_numpy())
    scope, edges = _plot_settings(parts, meta)
    evaluator = Evaluation(meta, {part.fold for part in parts}, scope, edges)

    with TemporaryDirectory(prefix=".assemble-", dir=output) as temp:
        staging = Path(temp)
        dest = staging / "val_quantile_predictions.parquet"
        schema = pq.read_schema(parts[0].path).remove_metadata()
        with pq.ParquetWriter(dest, schema, compression="snappy") as writer:
            for part in parts:
                table = pq.read_table(part.path).replace_schema_metadata(None)
                frame = table.to_pandas()
                part.validate(frame)
                evaluator.add_part(frame, part.pipeline, part.H, part.fold)
                writer.write_table(table)

        summary, by_fold, breakdowns, width = evaluator.results()
        summary.to_csv(staging / "val_quantile_metrics.csv", index=False)
        by_fold.to_csv(staging / "val_quantile_metrics_by_fold.csv", index=False)
        for filename, frame in breakdowns.items():
            frame.to_csv(staging / filename, index=False)
        save_figures(staging, summary, breakdowns, width, scope)
        for file in staging.iterdir():
            file.replace(output / file.name)
    print(f"Assembled {len(parts)} parts in {output}", flush=True)
