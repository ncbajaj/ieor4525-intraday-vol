"""Configuration shared by the CLI and the notebook."""

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path

TAUS = (0.1, 0.5, 0.9)
ALPHA = 0.2
PIPELINE_NAMES = ("pooled", "pooled+id+norm")
MODEL_NAMES = ("lqr", "xgb", "bench")
MONDRIAN_MIN_N = 50
DEFAULT_XGB_GRID = {
    "max_depth": (4, 8),
    "learning_rate": (0.05, 0.1),
    "min_child_weight": (20, 100),
}


def is_primary(model):
    return model in MODEL_NAMES


def _limit(name, default):
    value = os.environ.get(name, str(default))
    if value.lower() in ("none", "null"):
        return None
    limit = int(value)
    if limit <= 0:
        raise ValueError(f"{name} must be positive or None")
    return limit


@dataclass(frozen=True)
class Config:
    n_threads: int = 6
    seed: int = 4525
    lqr_n_fit: int | None = 50_000
    lqr_n_tune: int | None = 20_000
    lqr_alphas: tuple = (0, 1e-4, 1e-3, 1e-2)
    xgb_grid: dict | None = None
    xgb_n_tune: int | None = 400_000
    xgb_params_path: Path | None = None
    xgb_max_trees: int = 2000
    mondrian_min_n: int = MONDRIAN_MIN_N
    lqr_solver: str = "highs-ipm"

    def __post_init__(self):
        if self.lqr_solver not in ("highs", "highs-ds", "highs-ipm"):
            raise ValueError("LQR_SOLVER must be highs, highs-ds, or highs-ipm")

    @classmethod
    def from_env(cls, tiny=False):
        defaults = cls()
        grid = os.environ.get("XGB_GRID")
        alphas = os.environ.get("LQR_ALPHAS")
        params = os.environ.get("XGB_PARAMS_PATH")
        config = cls(
            n_threads=_limit("N_THREADS", defaults.n_threads),
            lqr_n_fit=_limit("LQR_N_FIT", defaults.lqr_n_fit),
            lqr_n_tune=_limit("LQR_N_TUNE", defaults.lqr_n_tune),
            lqr_alphas=tuple(json.loads(alphas)) if alphas else defaults.lqr_alphas,
            lqr_solver=os.environ.get("LQR_SOLVER", defaults.lqr_solver),
            xgb_grid=json.loads(grid) if grid else None,
            xgb_n_tune=_limit("XGB_N_TUNE", defaults.xgb_n_tune),
            xgb_params_path=Path(params) if params and params.lower() != "none" else None,
            mondrian_min_n=int(os.environ.get("MONDRIAN_MIN_N", defaults.mondrian_min_n)),
        )
        if config.n_threads is None:
            raise ValueError("N_THREADS must be a positive integer")
        if config.mondrian_min_n < 1:
            raise ValueError("MONDRIAN_MIN_N must be a positive integer")
        if tiny:
            config = replace(
                config,
                lqr_n_fit=min(config.lqr_n_fit or 600, 600),
                lqr_n_tune=min(config.lqr_n_tune or 400, 400),
                xgb_n_tune=min(config.xgb_n_tune or 20_000, 20_000),
                xgb_max_trees=120,
            )
        return config
