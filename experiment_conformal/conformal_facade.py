from __future__ import annotations

import logging
from pathlib import Path
from typing import Any
from datetime import datetime

import numpy as np
import pandas as pd
from gluonts.dataset.common import FileDataset
from mapie.regression import TimeSeriesRegressor
from sklearn.base import BaseEstimator, RegressorMixin

from utils_exp.fixed_window_splitter import FixedWindowSplitter
import pickle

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
        alpha: float = 0.1,
        gamma: float = 0.05,
        quantile_levels: list[float] | None = None,
    ) -> None:
        self.experiment_name = experiment_name
        self.artifacts_path = artifacts_path
        self.prediction_length = prediction_length
        self.context_length = context_length
        self.frequency = frequency
        self.calibration_ratio = calibration_ratio
        self.alpha = alpha
        self.gamma = gamma
        self.quantile_levels = quantile_levels or [
            0.1,
            0.2,
            0.3,
            0.4,
            0.5,
            0.6,
            0.7,
            0.8,
            0.9,
        ]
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
        save_checkpoints: bool = True,
    ) -> dict[str, np.ndarray]:
        logger.info("Starting conformal run for %s", model_name)
        forecast_it, test_data = self._make_evaluation_predictions(
            predictor=predictor,
            dataset=dataset,
            num_samples=num_samples,
        )
        forecasts = list(forecast_it)
        forecasts_path = Path(self.artifacts_path) / "predictions" / "conformal" / f"{self.experiment_name}_{model_name}_forecasts.pkl"
        forecasts_path.parent.mkdir(parents=True, exist_ok=True)
        with open(forecasts_path, "wb") as f:
            pickle.dump(forecasts, f)
        
        logger.info("Saved forecasts to %s", forecasts_path)
        (
            y_true_all,
            y_pred_all,
            window_index,
            horizon_step,
            item_ids,
            quantile_map,
            datetimes,
        ) = self._flatten_predictions(
            forecasts=forecasts,
            test_data=test_data,
        )

        if save_checkpoints:
            self._save_checkpoint(
                model_name=model_name,
                y_true=y_true_all,
                y_pred=y_pred_all,
                window_index=window_index,
                horizon_step=horizon_step,
                item_ids=item_ids,
                quantile_map=quantile_map,
                datetimes=datetimes,
            )

        if len(y_true_all) == 0:
            raise ValueError("No predictions available for conformal calibration.")
        indices_by_item: dict[str, list[int]] = {}
        for idx, item_id in enumerate(item_ids):
            indices_by_item.setdefault(item_id, []).append(idx)

        results_by_item: dict[str, list[np.ndarray]] = {
            "item_id": [],
            "datetime": [],
            "y_true": [],
            "y_pred": [],
            "y_lower": [],
            "y_upper": [],
            "alpha_used": [],
            "confidence_level_used": [],
            "window_index": [],
            "horizon_step": [],
        }
        for key in quantile_map:
            results_by_item[key] = []

        fallback_lower_key, fallback_upper_key, fallback_alpha = self._select_fallback_interval_keys(
            quantile_map
        )

        for item_id, indices in indices_by_item.items():
            series_indices = np.asarray(indices, dtype=int)
            series_y_true = y_true_all[series_indices]
            series_y_pred = y_pred_all[series_indices]
            finite_mask = np.isfinite(series_y_true)
            if not np.all(finite_mask):
                series_indices = series_indices[finite_mask]
                series_y_true = series_y_true[finite_mask]
                series_y_pred = series_y_pred[finite_mask]
            series = self._run_conformal_for_series(
                item_id=item_id,
                y_true=series_y_true,
                y_pred=series_y_pred,
            )
            if series is None:
                split_idx = max(1, int(len(series_y_true) * self.calibration_ratio))
                if split_idx >= len(series_y_true):
                    continue
                y_test = series_y_true[split_idx:]
                y_pred_test = series_y_pred[split_idx:]
                if fallback_lower_key and fallback_upper_key:
                    y_lower = quantile_map[fallback_lower_key][series_indices][split_idx:]
                    y_upper = quantile_map[fallback_upper_key][series_indices][split_idx:]
                    alpha_used = fallback_alpha
                    conf_used = 1.0 - fallback_alpha
                else:
                    y_lower = y_pred_test.copy()
                    y_upper = y_pred_test.copy()
                    alpha_used = self.alpha
                    conf_used = 1.0 - self.alpha
            else:
                split_idx, y_test, y_pred_test, y_lower, y_upper, alpha_used, conf_used = series
            results_by_item["item_id"].extend([item_id] * len(y_test))
            results_by_item["datetime"].append(datetimes[series_indices][split_idx:])
            results_by_item["y_true"].append(y_test)
            results_by_item["y_pred"].append(y_pred_test)
            results_by_item["y_lower"].append(y_lower)
            results_by_item["y_upper"].append(y_upper)
            results_by_item["alpha_used"].append(np.full(len(y_test), alpha_used))
            results_by_item["confidence_level_used"].append(np.full(len(y_test), conf_used))
            results_by_item["window_index"].append(window_index[series_indices][split_idx:])
            results_by_item["horizon_step"].append(horizon_step[series_indices][split_idx:])
            for key, values in quantile_map.items():
                results_by_item[key].append(values[series_indices][split_idx:])

            if save_predictions:
                item_result = {
                    "item_id": np.asarray([item_id] * len(y_test), dtype=object),
                    "datetime": datetimes[series_indices][split_idx:],
                    "y_true": y_test,
                    "y_pred": y_pred_test,
                    "y_lower": y_lower,
                    "y_upper": y_upper,
                    "alpha_used": np.full(len(y_test), alpha_used),
                    "confidence_level_used": np.full(len(y_test), conf_used),
                    "window_index": window_index[series_indices][split_idx:],
                    "horizon_step": horizon_step[series_indices][split_idx:],
                }
                for key, values in quantile_map.items():
                    item_result[key] = values[series_indices][split_idx:]
                self._save_item_predictions(model_name=model_name, item_id=item_id, results=item_result)

        result = {
            "item_id": np.asarray(results_by_item["item_id"], dtype=object),
            "datetime": np.concatenate(results_by_item["datetime"]) if results_by_item["datetime"] else np.array([]),
            "y_true": np.concatenate(results_by_item["y_true"]) if results_by_item["y_true"] else np.array([]),
            "y_pred": np.concatenate(results_by_item["y_pred"]) if results_by_item["y_pred"] else np.array([]),
            "y_lower": np.concatenate(results_by_item["y_lower"]) if results_by_item["y_lower"] else np.array([]),
            "y_upper": np.concatenate(results_by_item["y_upper"]) if results_by_item["y_upper"] else np.array([]),
            "alpha_used": np.concatenate(results_by_item["alpha_used"]) if results_by_item["alpha_used"] else np.array([]),
            "confidence_level_used": np.concatenate(results_by_item["confidence_level_used"]) if results_by_item["confidence_level_used"] else np.array([]),
            "window_index": np.concatenate(results_by_item["window_index"]) if results_by_item["window_index"] else np.array([]),
            "horizon_step": np.concatenate(results_by_item["horizon_step"]) if results_by_item["horizon_step"] else np.array([]),
        }
        for key in quantile_map:
            result[key] = (
                np.concatenate(results_by_item[key]) if results_by_item[key] else np.array([])
            )

        if save_predictions:
            self._save_predictions(model_name=model_name, results=result)

        return result

    def _save_checkpoint(
        self,
        model_name: str,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        window_index: np.ndarray,
        horizon_step: np.ndarray,
        item_ids: np.ndarray,
        quantile_map: dict[str, np.ndarray],
        datetimes: np.ndarray,
    ) -> None:
        checkpoints_dir = Path(self.artifacts_path) / "predictions" / "conformal" / "checkpoints"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "experiment_name": self.experiment_name,
            "model_name": model_name,
            "prediction_length": self.prediction_length,
            "context_length": self.context_length,
            "frequency": self.frequency,
            "calibration_ratio": self.calibration_ratio,
            "alpha": self.alpha,
            "gamma": self.gamma,
            "quantile_levels": self.quantile_levels,
            "saved_at": datetime.utcnow().isoformat() + "Z",
            "y_true": y_true,
            "y_pred": y_pred,
            "window_index": window_index,
            "horizon_step": horizon_step,
            "item_ids": item_ids,
            "datetimes": datetimes,
            "quantile_map": quantile_map,
        }
        output_path = checkpoints_dir / f"{self.experiment_name}_{model_name}_flattened.pkl"
        with open(output_path, "wb") as f:
            pickle.dump(payload, f)
        logger.info("Saved checkpoint to %s", output_path)

    def _make_evaluation_predictions(
        self,
        predictor: Any,
        dataset: Any,
        num_samples: int,
    ) -> tuple[Any, Any]:
        _, test_template = self.splitter.split(dataset)
        test_data = test_template.generate_instances(
            prediction_length=self.prediction_length,
            distance=self.prediction_length,
        )
        return predictor.predict(test_data.input, num_samples=num_samples), test_data

    def _flatten_predictions(
        self,
        forecasts: list[Any],
        test_data: Any,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        dict[str, np.ndarray],
        np.ndarray,
    ]:
        y_true: list[float] = []
        y_pred: list[float] = []
        window_index: list[int] = []
        horizon_step: list[int] = []
        item_ids: list[str] = []
        datetimes: list[pd.Timestamp] = []
        quantile_store: dict[str, list[float]] = {
            f"predicted_p{int(q * 100)}": [] for q in self.quantile_levels
        }

        window = 0
        for label_entry, forecast in zip(test_data.label, forecasts):
            actual_values = label_entry["target"]
            predicted_mean = forecast.mean
            item_id = label_entry.get("item_id") or getattr(forecast, "item_id", None) or "unknown"
            forecast_start = label_entry.get("start")
            quantile_values: dict[str, np.ndarray] = {}
            for q in self.quantile_levels:
                key = f"predicted_p{int(q * 100)}"
                try:
                    quantile_values[key] = forecast.quantile(q)
                except (AttributeError, KeyError, ValueError):
                    quantile_values[key] = None
            steps = min(len(actual_values), len(predicted_mean), self.prediction_length)
            for step in range(steps):
                datetimes.append(self._step_datetime(forecast_start, step))
                y_true.append(float(actual_values[step]))
                y_pred.append(float(predicted_mean[step]))
                window_index.append(window)
                horizon_step.append(step + 1)
                item_ids.append(str(item_id))
                for key, values in quantile_values.items():
                    if values is None:
                        quantile_store[key].append(float("nan"))
                    else:
                        quantile_store[key].append(float(values[step]))
            window += 1

        return (
            np.asarray(y_true, dtype=float),
            np.asarray(y_pred, dtype=float),
            np.asarray(window_index, dtype=int),
            np.asarray(horizon_step, dtype=int),
            np.asarray(item_ids, dtype=object),
            {key: np.asarray(values, dtype=float) for key, values in quantile_store.items()},
            np.asarray(datetimes, dtype="datetime64[ns]"),
        )

    def _run_conformal_for_series(
        self,
        item_id: str,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float] | None:
        if len(y_true) == 0:
            return None

        split_idx = max(1, int(len(y_true) * self.calibration_ratio))
        if split_idx >= len(y_true):
            return None

        # If alpha requires more calibration samples, increase split_idx when possible.
        alpha_target = float(self.alpha)
        required_samples = int(np.floor(max(1.0 / alpha_target, 1.0 / (1.0 - alpha_target))) + 1)
        if required_samples > split_idx and required_samples < len(y_true):
            split_idx = required_samples

        X_all = np.arange(len(y_true), dtype=int).reshape(-1, 1)
        X_calib, y_calib = X_all[:split_idx], y_true[:split_idx]
        X_test, y_test = X_all[split_idx:], y_true[split_idx:]

        estimator = PrefitPredictionRegressor(y_pred)
        mapie = TimeSeriesRegressor(
            estimator=estimator,
            method="aci",
            cv="prefit",
            n_jobs=-1,
        )
        # MAPIE v1.3.0 prefit workflow: use calibration split to compute conformity
        mapie.fit(X_calib, y_calib)

        def _effective_samples() -> int:
            n = len(y_calib)
            if hasattr(mapie, "conformity_scores_"):
                n = len(mapie.conformity_scores_)
                if hasattr(mapie, "conformity_score_function_") and hasattr(
                    mapie.conformity_score_function_, "get_effective_calibration_samples"
                ):
                    try:
                        n = int(
                            mapie.conformity_score_function_.get_effective_calibration_samples(
                                mapie.conformity_scores_
                            )
                        )
                    except Exception:
                        logger.warning(
                            "Failed to compute effective calibration samples; using raw count"
                        )
            return int(n)

        n_samples = _effective_samples()
        if n_samples <= 1:
            return None

        required_samples = int(
            np.floor(max(1.0 / self.alpha, 1.0 / (1.0 - self.alpha))) + 1
        )
        if n_samples < required_samples and split_idx < required_samples < len(y_true):
            split_idx = required_samples
            X_calib, y_calib = X_all[:split_idx], y_true[:split_idx]
            X_test, y_test = X_all[split_idx:], y_true[split_idx:]
            mapie.fit(X_calib, y_calib)
            n_samples = _effective_samples()
            if n_samples <= 1:
                return None

        alpha = self._clamp_alpha(n_samples, item_id)
        min_alpha = (1.0 / n_samples) + 1e-6
        if alpha < min_alpha:
            alpha = min_alpha
        conf_level = 1.0 - alpha
        gap = max(1, self.prediction_length)

        y_pred_test = np.zeros(len(y_test), dtype=float)
        y_lower = np.zeros(len(y_test), dtype=float)
        y_upper = np.zeros(len(y_test), dtype=float)

        init_end = min(gap, len(X_test))
        try:
            init_pred, init_pis = mapie.predict(
                X_test[:init_end],
                ensemble=True,
                confidence_level=conf_level,
                optimize_beta=True,
                allow_infinite_bounds=False,
            )
        except ValueError:
            n_samples = _effective_samples()
            if n_samples <= 1:
                return None
            alpha = self._clamp_alpha(n_samples, item_id)
            min_alpha = (1.0 / n_samples) + 1e-6
            if alpha < min_alpha:
                alpha = min_alpha
            conf_level = 1.0 - alpha
            try:
                init_pred, init_pis = mapie.predict(
                    X_test[:init_end],
                    ensemble=True,
                    confidence_level=conf_level,
                    optimize_beta=True,
                    allow_infinite_bounds=False,
                )
            except ValueError:
                return None
        y_pred_test[:init_end], y_lower[:init_end], y_upper[:init_end] = (
            self._unpack_mapie_outputs(init_pred, init_pis)
        )

        for step in range(init_end, len(X_test), gap):
            end = min(step + gap, len(X_test))
            prev_start = max(0, step - gap)
            update_X = X_test[prev_start:step]
            update_y = y_test[prev_start:step]
            if len(update_X) > len(X_calib):
                update_X = update_X[-len(X_calib):]
                update_y = update_y[-len(X_calib):]
            if len(update_X) == 0:
                continue
            try:
                mapie.update(update_X, update_y)
                try:
                    mapie.adapt_conformal_inference(
                        update_X,
                        update_y,
                        gamma=self.gamma,
                        confidence_level=conf_level,
                        optimize_beta=True,
                    )
                except KeyError:
                    if hasattr(mapie, "current_alpha"):
                        mapie.current_alpha[alpha] = alpha
                    else:
                        logger.warning("MAPIE current_alpha missing; skipping adaptive update")
            except ValueError:
                n_samples = _effective_samples()
                if n_samples <= 1:
                    continue
                alpha = self._clamp_alpha(n_samples, item_id)
                min_alpha = (1.0 / n_samples) + 1e-6
                if alpha < min_alpha:
                    alpha = min_alpha
                conf_level = 1.0 - alpha
            try:
                step_pred, step_pis = mapie.predict(
                    X_test[step:end],
                    ensemble=True,
                    confidence_level=conf_level,
                    optimize_beta=True,
                    allow_infinite_bounds=False,
                )
            except ValueError:
                return None
            y_pred_test[step:end], y_lower[step:end], y_upper[step:end] = (
                self._unpack_mapie_outputs(step_pred, step_pis)
            )

        return split_idx, y_test, y_pred_test, y_lower, y_upper, alpha, conf_level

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
        self._save_predictions_parquet(model_name=model_name, results=results)
        output_path = (
            predictions_dir
            / f"{self.experiment_name}_{model_name}_conformal.npz"
        )
        try:
            np.savez(
                output_path,
                **results,
                calibration_ratio=np.asarray(self.calibration_ratio, dtype=float),
                alpha_requested=np.asarray(self.alpha, dtype=float),
                confidence_level_requested=np.asarray(1.0 - self.alpha, dtype=float),
                gamma=np.asarray(self.gamma, dtype=float),
            )
            logger.info("Saved conformal predictions to %s", output_path)
        except MemoryError:
            logger.exception("Not enough memory to save combined npz output")
        return str(output_path)

    def _save_predictions_parquet(
        self, model_name: str, results: dict[str, np.ndarray]
    ) -> str:
        predictions_dir = (
            Path(self.artifacts_path) / "predictions" / "conformal"
        )
        predictions_dir.mkdir(parents=True, exist_ok=True)
        output_path = (
            predictions_dir
            / f"{self.experiment_name}_{model_name}_conformal.parquet"
        )
        df = self._build_predictions_dataframe(results)
        df.to_parquet(output_path, index=False)
        logger.info("Saved conformal predictions parquet to %s", output_path)
        return str(output_path)

    def _save_item_predictions(
        self, model_name: str, item_id: str, results: dict[str, np.ndarray]
    ) -> None:
        predictions_dir = (
            Path(self.artifacts_path) / "predictions" / "conformal" / "items"
        )
        predictions_dir.mkdir(parents=True, exist_ok=True)
        safe_item_id = self._safe_item_id(item_id)
        parquet_path = (
            predictions_dir
            / f"{self.experiment_name}_{model_name}_{safe_item_id}.parquet"
        )
        npz_path = (
            predictions_dir
            / f"{self.experiment_name}_{model_name}_{safe_item_id}.npz"
        )
        df = self._build_predictions_dataframe(results)
        df.to_parquet(parquet_path, index=False)
        try:
            np.savez(
                npz_path,
                **results,
                calibration_ratio=np.asarray(self.calibration_ratio, dtype=float),
                alpha_requested=np.asarray(self.alpha, dtype=float),
                confidence_level_requested=np.asarray(1.0 - self.alpha, dtype=float),
                gamma=np.asarray(self.gamma, dtype=float),
            )
        except MemoryError:
            logger.exception("Not enough memory to save item npz output")

    def _build_predictions_dataframe(self, results: dict[str, np.ndarray]) -> pd.DataFrame:
        data = {
            "item_id": results.get("item_id", []),
            "datetime": results.get("datetime", []),
            "y_true": results.get("y_true", []),
            "y_pred": results.get("y_pred", []),
            "y_lower": results.get("y_lower", []),
            "y_upper": results.get("y_upper", []),
            "alpha_used": results.get("alpha_used", []),
            "confidence_level_used": results.get("confidence_level_used", []),
        }
        for q in self.quantile_levels:
            key = f"predicted_p{int(q * 100)}"
            if key in results:
                data[key] = results[key]
        return pd.DataFrame(data)

    def _safe_item_id(self, item_id: str) -> str:
        safe = item_id.replace("/", "_").replace(" ", "_")
        return safe.replace(":", "_")

    def _select_fallback_interval_keys(
        self, quantile_map: dict[str, np.ndarray]
    ) -> tuple[str | None, str | None, float]:
        if "predicted_p5" in quantile_map and "predicted_p95" in quantile_map:
            return "predicted_p5", "predicted_p95", 0.10
        if "predicted_p05" in quantile_map and "predicted_p95" in quantile_map:
            return "predicted_p05", "predicted_p95", 0.10
        if "predicted_p10" in quantile_map and "predicted_p90" in quantile_map:
            return "predicted_p10", "predicted_p90", 0.20
        return None, None, self.alpha

    def _step_datetime(self, forecast_start: Any, step: int) -> pd.Timestamp:
        if forecast_start is None:
            return pd.NaT
        if isinstance(forecast_start, pd.Period):
            return (forecast_start + step).to_timestamp()
        if isinstance(forecast_start, pd.Timestamp):
            return forecast_start + step * pd.tseries.frequencies.to_offset(self.frequency)
        try:
            start_period = pd.Period(forecast_start, freq=self.frequency)
            return (start_period + step).to_timestamp()
        except (ValueError, TypeError):
            try:
                start_ts = pd.Timestamp(forecast_start)
                return start_ts + step * pd.tseries.frequencies.to_offset(self.frequency)
            except (ValueError, TypeError):
                return pd.NaT

    def _clamp_alpha(self, n_samples: int, item_id: str) -> float:
        eps = 1e-6
        min_alpha = (1.0 / n_samples) + eps
        max_alpha = 1.0 - min_alpha
        alpha = float(self.alpha)
        if alpha < min_alpha:
            logger.warning(
                "Alpha clamped for item_id=%s: requested=%s adjusted=%s (n=%s)",
                item_id,
                alpha,
                min_alpha,
                n_samples,
            )
            return min_alpha
        if alpha > max_alpha:
            logger.warning(
                "Alpha clamped for item_id=%s: requested=%s adjusted=%s (n=%s)",
                item_id,
                alpha,
                max_alpha,
                n_samples,
            )
            return max_alpha
        return alpha
