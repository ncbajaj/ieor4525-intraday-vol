"""Quantile models, fit exclusively on the supplied fold's training rows."""

import json
import warnings
from dataclasses import dataclass
from itertools import product

import numpy as np
from sklearn.linear_model import QuantileRegressor
from sklearn.exceptions import ConvergenceWarning

from . import framework as fw
from .config import DEFAULT_XGB_GRID, TAUS
from .data import before_july
from .framework import prep
from .metrics import pinball


@dataclass
class Predictions:
    inner_val: np.ndarray
    split_val: np.ndarray
    refit_val: np.ndarray


def sorted_quantiles(prediction):
    return np.sort(np.asarray(prediction).reshape(-1, len(TAUS)), axis=1)


def lasso_selection(fold):
    train = fold.train
    before_july(fold.timestamps[train])
    train_end = fw.FOLDS[fold.name][0]
    # The framework's diagnostic block stays inside the training window.
    inner_start = str(fold.timestamps[fold.inner_val].min().astype("datetime64[D]"))
    spec = {fold.name: (train_end, inner_start, train_end)}
    result = fw.run_linear(
        fold.meta.iloc[train], fold.X[train], fold.names, fold.H,
        folds=spec, offset=fold.offset[train],
    )
    if result is None:
        raise ValueError(f"{fold.name} has too few rows for the notebook's Lasso selection")
    return result["sel_in"][fold.name], result["sel"][fold.name]


def _sample(rows, limit, rng):
    if limit is None or len(rows) <= limit:
        return rows
    return np.sort(rng.choice(rows, limit, replace=False))


def _lqr_features(fold, rows, selected):
    if len(selected) == 0:
        # The solver requires a column even for an intercept-only quantile fit.
        return np.zeros((len(rows), 1))
    return fold.X[np.ix_(rows, selected)]


class LQRConvergenceError(RuntimeError):
    def __init__(self, fold, stage, tau, alpha, warning):
        super().__init__(f"{fold.name} H={fold.H} {stage} tau={tau} alpha={alpha}: {warning}")


def _fit_lqr(fold, stage, X, y, tau, alpha, solver):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            return QuantileRegressor(quantile=tau, alpha=alpha, solver=solver).fit(X, y)
        except ConvergenceWarning as warning:
            raise LQRConvergenceError(fold, stage, tau, alpha, warning) from warning


def _fit_lqr_quantiles(fold, stage, X, y, alphas, solver):
    return [_fit_lqr(fold, stage, X, y, tau, alpha, solver)
            for tau, alpha in zip(TAUS, alphas, strict=True)]


def _predict_lqr(models, X, offset):
    return sorted_quantiles(np.column_stack([model.predict(X) for model in models]) + offset[:, None])


def linear_quantiles(fold, config, timed):
    rng = np.random.default_rng(config.seed)
    with timed("lasso_selection"):
        sel_in, sel = lasso_selection(fold)

    with timed("lqr_tune"):
        tune_rows = _sample(fold.inner_train, config.lqr_n_tune, rng)
        fold.check(tune_rows, fold.inner_train)
        fold.check(fold.inner_val, fold.train)
        X_tune, X_cal = prep(
            _lqr_features(fold, tune_rows, sel_in), _lqr_features(fold, fold.inner_val, sel_in)
        )
        alphas = []
        for tau in TAUS:
            losses = []
            for alpha in config.lqr_alphas:
                model = _fit_lqr(fold, "lqr_tune", X_tune, fold.y[tune_rows], tau, alpha,
                                 config.lqr_solver)
                losses.append(pinball(fold.y[fold.inner_val], model.predict(X_cal), tau).mean())
            alphas.append(config.lqr_alphas[int(np.argmin(losses))])

    with timed("lqr_fit"):
        split_rows = _sample(fold.inner_train, config.lqr_n_fit, rng)
        refit_rows = _sample(fold.train, config.lqr_n_fit, rng)
        fold.check(split_rows, fold.inner_train)
        fold.check(refit_rows, fold.train)
        eval_rows = np.concatenate([fold.inner_val, fold.val])
        before_july(fold.timestamps[fold.val])
        X_split, X_eval = prep(
            _lqr_features(fold, split_rows, sel_in), _lqr_features(fold, eval_rows, sel_in)
        )
        X_refit, X_val = prep(
            _lqr_features(fold, refit_rows, sel), _lqr_features(fold, fold.val, sel)
        )
        split_models = _fit_lqr_quantiles(fold, "lqr_split", X_split, fold.y[split_rows], alphas,
                                          config.lqr_solver)
        refit_models = _fit_lqr_quantiles(fold, "lqr_refit", X_refit, fold.y[refit_rows], alphas,
                                          config.lqr_solver)

    with timed("predict"):
        pred = _predict_lqr(split_models, X_eval, fold.offset[eval_rows])
        cal, val = np.split(pred, [len(fold.inner_val)])
        refit = _predict_lqr(refit_models, X_val, fold.offset[fold.val])
    return Predictions(cal, val, refit)


def _xgb_candidates(config):
    if config.xgb_params_path is not None:
        params = json.loads(config.xgb_params_path.read_text())
        if not isinstance(params, dict):
            raise ValueError("XGB_PARAMS_PATH should contain a JSON object of XGBRegressor parameters")
        return [params]
    grid = config.xgb_grid if config.xgb_grid is not None else DEFAULT_XGB_GRID
    candidates = [dict(zip(grid, values)) for values in product(*grid.values())]
    if not candidates:
        raise ValueError("XGB_GRID contains an empty parameter range")
    return candidates


def _mean_pinball(y, prediction):
    return float(pinball(np.asarray(y).reshape(-1, 1), sorted_quantiles(prediction)).mean())


def xgb_quantiles(fold, config, timed):
    from xgboost import XGBRegressor

    rng = np.random.default_rng(config.seed)
    cal = fold.inner_val
    tune = _sample(fold.inner_train, config.xgb_n_tune, rng)
    fold.check(tune, fold.inner_train)
    fold.check(cal, fold.train)
    common = dict(objective="reg:quantileerror", quantile_alpha=list(TAUS), tree_method="hist",
                  n_jobs=config.n_threads, random_state=config.seed, missing=np.nan,
                  disable_default_eval_metric=True)
    X_cal, y_cal = fold.X[cal], fold.y[cal]

    def fit_early(candidate, X, y):
        params = {**candidate, **common}
        params.update(n_estimators=config.xgb_max_trees, early_stopping_rounds=30,
                      eval_metric=_mean_pinball, callbacks=None)
        return XGBRegressor(**params).fit(X, y, eval_set=[(X_cal, y_cal)], verbose=False)

    records, best = [], None
    with timed("xgb_tune"):
        X_tune, y_tune = fold.X[tune], fold.y[tune]
        for candidate in _xgb_candidates(config):
            model = fit_early(candidate, X_tune, y_tune)
            loss = _mean_pinball(y_cal, model.predict(X_cal))
            records.append(dict(params=json.dumps(candidate, sort_keys=True), inner_pinball=loss,
                                tune_best_iteration=model.best_iteration, best_iteration=None,
                                inner_trees=None, split_inner_pinball=None,
                                n_train=len(fold.train), n_inner_train=len(fold.inner_train),
                                n_tune_fit=len(tune), n_inner_fit=None, n_inner_val=len(cal),
                                params_source="json" if config.xgb_params_path else "grid",
                                chosen=False, refit_trees=None, **{
                                    key: candidate.get(key) for key in DEFAULT_XGB_GRID
                                }))
            if best is None or loss < best[0]:
                best = loss, candidate, len(records) - 1
        del X_tune, model
    _, candidate, best_index = best

    with timed("xgb_inner_fit"):
        inner = fold.inner_train
        before_july(fold.timestamps[inner])
        split_model = fit_early(candidate, fold.X[inner], fold.y[inner])
        trees = split_model.best_iteration + 1
        refit_trees = round(trees * len(fold.train) / len(inner))
        records[best_index].update(
            chosen=True, n_inner_fit=len(inner), best_iteration=split_model.best_iteration,
            inner_trees=trees, refit_trees=refit_trees,
        )

    with timed("xgb_refit"):
        before_july(fold.timestamps[fold.train])
        params = {**candidate, **common}
        params.update(n_estimators=refit_trees, early_stopping_rounds=None,
                      eval_metric=None, callbacks=None)
        refit_model = XGBRegressor(**params).fit(fold.X[fold.train], fold.y[fold.train], verbose=False)

    with timed("predict"):
        def predict(model, X, rows):
            return sorted_quantiles(model.predict(X)) + fold.offset[rows, None]

        before_july(fold.timestamps[fold.val])
        X_val = fold.X[fold.val]
        predictions = Predictions(
            predict(split_model, X_cal, cal),
            predict(split_model, X_val, fold.val),
            predict(refit_model, X_val, fold.val),
        )
        records[best_index]["split_inner_pinball"] = _mean_pinball(y_cal, predictions.inner_val - fold.offset[cal, None])
    return predictions, records


def benchmark(fold, timed):
    def fit(rows):
        fold.check(rows, fold.train)
        naive = fold.baseline[rows]
        residuals = (fold.y[rows] + fold.offset[rows] - naive)[np.isfinite(naive)]
        if not len(residuals):
            raise ValueError(f"{fold.name} has no finite baseline residuals")
        low, high = np.quantile(residuals, [TAUS[0], TAUS[-1]])
        # Repair crossing at the endpoints while keeping the benchmark median fixed.
        return np.array([min(low, 0.0), 0.0, max(high, 0.0)])

    def predict(rows, offsets):
        return fold.baseline[rows, None] + offsets

    with timed("benchmark_fit"):
        inner_offsets = fit(fold.inner_train)
        refit_offsets = fit(fold.train)
    with timed("predict"):
        fold.check(fold.inner_val, fold.train)
        before_july(fold.timestamps[fold.val])
        return Predictions(
            predict(fold.inner_val, inner_offsets), predict(fold.val, inner_offsets),
            predict(fold.val, refit_offsets),
        )
