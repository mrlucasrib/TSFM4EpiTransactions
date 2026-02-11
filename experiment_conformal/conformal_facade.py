from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
from gluonts.dataset.common import FileDataset
from mapie.regression import MapieTimeSeriesRegressor
from sklearn.base import BaseEstimator, RegressorMixin

from utils_exp.fixed_window_splitter import FixedWindowSplitter

logger = logging.getLogger(__name__)


class PrefitPredictionRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, y_pred: np.ndarray) -> None:
        self.y_pred = np.asarray(y_pred, dtype=float)

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "PrefitPredictionRegressor":
        X = np.asarray(X)
        self.n_features_in_ = 1 if X.ndim == 1 else X.shape[1]
        self.is_fitted_ = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        indices = X.reshape(-1).astype(int)
        if indices.min() < 0 or indices.max() >= len(self.y_pred):
            raise ValueError("Prediction indices are out of bounds for stored predictions.")
        return self.y_pred[indices]


class ConformalExperimentFacade:
    def __init__(
        self,
        experiment_name: str,
        artifacts_path: str,
        prediction_length: int,
        context_length: int,
        frequency: str,
        calibration_ratio: float = 0.2,
        confidence_level: float = 0.9,
        gamma: float = 0.05,
    ) -> None:
        self.experiment_name = experiment_name
        self.artifacts_path = artifacts_path
        self.prediction_length = prediction_length
        self.context_length = context_length
        self.frequency = frequency
        self.calibration_ratio = calibration_ratio
        self.confidence_level = confidence_level
        self.gamma = gamma
        self.splitter = FixedWindowSplitter(
            window_size=context_length,
            step_size=prediction_length,
        )

    def get_data(self, path: str, frequency: str) -> Any:
        return FileDataset(path=Path(path), freq=frequency)

    def run_experiment(
        self,
        model_name: str,
        dataset: Any,
        predictor: Any,
        num_samples: int,
        save_predictions: bool = True,
    ) -> dict[str, np.ndarray]:
        logger.info("Starting conformal run for %s", model_name)
        forecast_it, test_data = self._make_evaluation_predictions(
            predictor=predictor,
            dataset=dataset,
            num_samples=num_samples,
        )
        forecasts = list(forecast_it)

        y_true_all, y_pred_all, window_index, horizon_step, item_ids = self._flatten_predictions(
            forecasts=forecasts,
            test_data=test_data,
        )

        if len(y_true_all) == 0:
            raise ValueError("No predictions available for conformal calibration.")
        indices_by_item: dict[str, list[int]] = {}
        for idx, item_id in enumerate(item_ids):
            indices_by_item.setdefault(item_id, []).append(idx)

        results_by_item: dict[str, list[np.ndarray]] = {
            "item_id": [],
            "y_true": [],
            "y_pred": [],
            "y_lower": [],
            "y_upper": [],
            "window_index": [],
            "horizon_step": [],
        }

        for item_id, indices in indices_by_item.items():
            series_indices = np.asarray(indices, dtype=int)
            series = self._run_conformal_for_series(
                y_true=y_true_all[series_indices],
                y_pred=y_pred_all[series_indices],
            )
            if series is None:
                continue
            split_idx, y_test, y_pred_test, y_lower, y_upper = series
            results_by_item["item_id"].extend([item_id] * len(y_test))
            results_by_item["y_true"].append(y_test)
            results_by_item["y_pred"].append(y_pred_test)
            results_by_item["y_lower"].append(y_lower)
            results_by_item["y_upper"].append(y_upper)
            results_by_item["window_index"].append(window_index[series_indices][split_idx:])
            results_by_item["horizon_step"].append(horizon_step[series_indices][split_idx:])

        result = {
            "item_id": np.asarray(results_by_item["item_id"], dtype=object),
            "y_true": np.concatenate(results_by_item["y_true"]) if results_by_item["y_true"] else np.array([]),
            "y_pred": np.concatenate(results_by_item["y_pred"]) if results_by_item["y_pred"] else np.array([]),
            "y_lower": np.concatenate(results_by_item["y_lower"]) if results_by_item["y_lower"] else np.array([]),
            "y_upper": np.concatenate(results_by_item["y_upper"]) if results_by_item["y_upper"] else np.array([]),
            "window_index": np.concatenate(results_by_item["window_index"]) if results_by_item["window_index"] else np.array([]),
            "horizon_step": np.concatenate(results_by_item["horizon_step"]) if results_by_item["horizon_step"] else np.array([]),
        }

        if save_predictions:
            self._save_predictions(model_name=model_name, results=result)

        return result

    def _make_evaluation_predictions(
        self,
        predictor: Any,
        dataset: Any,
        num_samples: int,
    ) -> tuple[Any, Any]:
        _, test_template = self.splitter.split(dataset)
        test_data = test_template.generate_instances(
            prediction_length=self.prediction_length,
            distance=None,
        )
        return predictor.predict(test_data.input, num_samples=num_samples), test_data

    def _flatten_predictions(
        self,
        forecasts: list[Any],
        test_data: Any,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        y_true: list[float] = []
        y_pred: list[float] = []
        window_index: list[int] = []
        horizon_step: list[int] = []
        item_ids: list[str] = []

        window = 0
        for label_entry, forecast in zip(test_data.label, forecasts):
            actual_values = label_entry["target"]
            predicted_mean = forecast.mean
            item_id = label_entry.get("item_id") or getattr(forecast, "item_id", None) or "unknown"
            steps = min(len(actual_values), len(predicted_mean), self.prediction_length)
            for step in range(steps):
                y_true.append(float(actual_values[step]))
                y_pred.append(float(predicted_mean[step]))
                window_index.append(window)
                horizon_step.append(step + 1)
                item_ids.append(str(item_id))
            window += 1

        return (
            np.asarray(y_true, dtype=float),
            np.asarray(y_pred, dtype=float),
            np.asarray(window_index, dtype=int),
            np.asarray(horizon_step, dtype=int),
            np.asarray(item_ids, dtype=object),
        )

    def _run_conformal_for_series(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        if len(y_true) == 0:
            return None

        finite_mask = np.isfinite(y_true)
        if not np.all(finite_mask):
            y_true = y_true[finite_mask]
            y_pred = y_pred[finite_mask]
        if len(y_true) == 0:
            return None

        split_idx = max(1, int(len(y_true) * self.calibration_ratio))
        if split_idx >= len(y_true):
            return None

        X_all = np.arange(len(y_true), dtype=int).reshape(-1, 1)
        X_calib, y_calib = X_all[:split_idx], y_true[:split_idx]
        X_test, y_test = X_all[split_idx:], y_true[split_idx:]

        estimator = PrefitPredictionRegressor(y_pred)
        mapie = MapieTimeSeriesRegressor(
            estimator,
            method="aci",
            cv=None,
            n_jobs=-1,
        )
        mapie.fit(X_calib, y_calib)

        alpha = 1.0 - self.confidence_level
        gap = max(1, self.prediction_length)

        y_pred_test = np.zeros(len(y_test), dtype=float)
        y_lower = np.zeros(len(y_test), dtype=float)
        y_upper = np.zeros(len(y_test), dtype=float)

        init_end = min(gap, len(X_test))
        init_pred, init_pis = mapie.predict(
            X_test[:init_end],
            alpha=alpha,
            ensemble=True,
            optimize_beta=True,
            allow_infinite_bounds=False,
        )
        y_pred_test[:init_end], y_lower[:init_end], y_upper[:init_end] = (
            self._unpack_mapie_outputs(init_pred, init_pis)
        )

        for step in range(init_end, len(X_test), gap):
            end = min(step + gap, len(X_test))
            prev_start = max(0, step - gap)
            mapie.partial_fit(X_test[prev_start:step], y_test[prev_start:step])
            mapie.adapt_conformal_inference(
                X_test[prev_start:step],
                y_test[prev_start:step],
                gamma=self.gamma,
            )
            step_pred, step_pis = mapie.predict(
                X_test[step:end],
                alpha=alpha,
                ensemble=True,
                optimize_beta=True,
                allow_infinite_bounds=False,
            )
            y_pred_test[step:end], y_lower[step:end], y_upper[step:end] = (
                self._unpack_mapie_outputs(step_pred, step_pis)
            )

        return split_idx, y_test, y_pred_test, y_lower, y_upper

    def _unpack_mapie_outputs(
        self, y_pred: np.ndarray, y_pis: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
        y_pis = np.asarray(y_pis, dtype=float)
        if y_pis.ndim == 2:
            y_lower = y_pis[:, 0]
            y_upper = y_pis[:, 1]
        else:
            y_lower = y_pis[:, 0, 0]
            y_upper = y_pis[:, 1, 0]
        non_finite = ~np.isfinite(y_lower) | ~np.isfinite(y_upper)
        if np.any(non_finite):
            y_lower = y_lower.copy()
            y_upper = y_upper.copy()
            y_lower[~np.isfinite(y_lower)] = y_pred[~np.isfinite(y_lower)]
            y_upper[~np.isfinite(y_upper)] = y_pred[~np.isfinite(y_upper)]
        y_lower, y_upper = np.minimum(y_lower, y_upper), np.maximum(y_lower, y_upper)
        return y_pred, y_lower, y_upper

    def _save_predictions(self, model_name: str, results: dict[str, np.ndarray]) -> str:
        predictions_dir = (
            Path(self.artifacts_path) / "predictions" / "conformal"
        )
        predictions_dir.mkdir(parents=True, exist_ok=True)
        output_path = (
            predictions_dir
            / f"{self.experiment_name}_{model_name}_conformal.npz"
        )
        np.savez(
            output_path,
            **results,
            calibration_ratio=np.asarray(self.calibration_ratio, dtype=float),
            confidence_level=np.asarray(self.confidence_level, dtype=float),
            gamma=np.asarray(self.gamma, dtype=float),
        )
        logger.info("Saved conformal predictions to %s", output_path)
        return str(output_path)
