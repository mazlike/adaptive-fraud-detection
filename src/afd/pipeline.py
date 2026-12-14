"""Unified experiment pipeline, собранный из YAML config."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np
import pandas as pd

from afd.baseline import BaselineModel
from afd.data import SyntheticStreamConfig, SyntheticStreamGenerator, load_real_dataset
from afd.detector import DriftRetrainer, build_detector
from afd.features import ChronologicalFeatureAdapter
from afd.metrics import (
    best_f1_threshold,
    detection_delay,
    false_alarm_count,
    recovery_time,
    recovery_time_from_drop,
    retrigger_count,
)
from afd.simulator import StreamSimulator


_REAL_DATA_CACHE: dict[tuple[Any, ...], tuple[pd.DataFrame, pd.Series]] = {}


class ExperimentPipeline:
    """Собирает dataset, model, detector, AL loop, simulator и metrics."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config

    def run(self, seed: int) -> dict[str, Any]:
        """Запускает experiment для одного seed и возвращает metrics dict."""
        cfg = deepcopy(self.config)
        dataset_cfg = cfg["dataset"]
        X, y, drift_points = self._load_data(
            dataset_cfg,
            seed,
            batch_size=int(cfg["simulator"]["batch_size"]),
            warmup_batches=int(cfg["simulator"]["warmup_batches"]),
        )

        model_cfg = dict(cfg["model"])
        model_type = model_cfg.pop("type", "lightgbm")
        model_cfg.pop("random_state", None)
        model = BaselineModel(
            model_type=model_type,
            random_state=seed,
            **model_cfg,
        )

        simulator_cfg = cfg["simulator"]
        al_cfg = cfg["active_learning"]
        selected_threshold = self._validation_threshold(
            model,
            X,
            y,
            batch_size=int(cfg["simulator"]["batch_size"]),
            warmup_batches=int(cfg["simulator"]["warmup_batches"]),
            evaluation_cfg=cfg["evaluation"],
        )
        strategy_context = {
            "strategy": al_cfg.get("strategy", "uncertainty"),
            "uncertainty_measure": al_cfg.get("uncertainty_measure", "margin"),
            "rare_aware": al_cfg.get("rare_aware", {}),
            "f1_threshold": selected_threshold,
        }

        retrainer = None
        detector_cfg = cfg.get("detector", {})
        if detector_cfg.get("enabled", False):
            detector = build_detector(detector_cfg)
            retrainer = DriftRetrainer(
                detector=detector,
                retrain_window=int(detector_cfg.get("retrain_window", 5000)),
                cooldown_batches=int(detector_cfg.get("cooldown_batches", 5)),
                warmup_batches=int(detector_cfg.get("warmup_batches", simulator_cfg.get("warmup_batches", 0))),
            )

        budget_fraction = float(al_cfg.get("budget_fraction", 0.0)) if al_cfg.get("enabled", False) else 0.0
        update_window = int(simulator_cfg.get("update_window_samples", 0) or 0)
        simulator = StreamSimulator(
            model=model,
            batch_size=int(simulator_cfg["batch_size"]),
            warmup_batches=int(simulator_cfg["warmup_batches"]),
            budget_fraction=budget_fraction,
            total_budget=al_cfg.get("total_budget"),
            select_labels=None,
            strategy_context=strategy_context,
            seed=seed,
            adaptation_enabled=bool(simulator_cfg.get("adaptation_enabled", True)),
            drift_retrainer=retrainer,
            update_window_samples=update_window or None,
        )
        simulator.run(X, y)

        frame = simulator.results_frame()
        # Batch-level rolling PR-AUC считается по уже evaluated batch PR-AUC;
        # warm-up rows остаются NaN и не включаются.
        rolling_window = int(cfg["evaluation"].get("pr_auc_window", 50))
        frame["pr_auc_rolling"] = np.nan
        if rolling_window > 0 and len(frame) > simulator.warmup_batches:
            batch_pr = frame.loc[simulator.warmup_batches :, "pr_auc"]
            frame.loc[simulator.warmup_batches :, "pr_auc_rolling"] = (
                batch_pr.rolling(rolling_window, min_periods=1).mean().to_numpy()
            )

        batch_drift_points = [point // int(simulator_cfg["batch_size"]) for point in drift_points]
        alarm_batches = sorted({alarm.batch_index for alarm in simulator.drift_alarms})
        tolerance = int(cfg["evaluation"].get("false_alarm_tolerance_batches", 0))
        delays = detection_delay(alarm_batches, batch_drift_points, tolerance=tolerance)
        metrics = simulator.overall_metrics()
        recovery_metric = str(cfg["evaluation"].get("recovery_metric", "batch"))
        recovery_series = frame["pr_auc_rolling"] if recovery_metric == "rolling" else frame["pr_auc"]
        recovery_level = float(cfg["evaluation"].get("recovery_level", 0.95))
        recovery_definition = str(cfg["evaluation"].get("recovery_definition", "onset"))
        recovery_values: list[int | None] = []
        recovery_degraded: list[bool] = []
        for drift_batch in batch_drift_points:
            if drift_batch >= len(frame):
                continue
            if recovery_definition == "drop_registered":
                value, degraded = recovery_time_from_drop(
                    recovery_series.to_numpy(dtype=float),
                    drift_batch,
                    level=recovery_level,
                )
                recovery_values.append(value)
                recovery_degraded.append(degraded)
            else:
                recovery_values.append(
                    recovery_time(
                        recovery_series.to_numpy(dtype=float),
                        drift_batch,
                        level=recovery_level,
                    )
                )
        metrics.update(
            {
                "seed": seed,
                "drift_points": drift_points,
                "alarm_batches": alarm_batches,
                "detection_delay_batches": delays,
                "false_alarm_count": false_alarm_count(
                    alarm_batches,
                    batch_drift_points,
                    tolerance=tolerance,
                ),
                "retrigger_count": retrigger_count(
                    alarm_batches,
                    batch_drift_points,
                    tolerance=tolerance,
                ),
                "recovery_time_batches": recovery_values,
                "retrain_batches": simulator.retrain_batches,
                "fraud_rate": float(np.mean(y)),
                "selected_threshold": selected_threshold,
            }
        )
        if recovery_degraded:
            metrics["recovery_degraded"] = recovery_degraded
        return {
            "metrics": metrics,
            "batch_results": frame,
            "config": cfg,
        }

    @staticmethod
    def _validation_threshold(
        model: BaselineModel,
        X: pd.DataFrame,
        y: pd.Series,
        batch_size: int,
        warmup_batches: int,
        evaluation_cfg: dict[str, Any],
    ) -> float:
        """Настраивает decision threshold только на последнем warm-up batch."""
        default = float(evaluation_cfg.get("f1_threshold", 0.5))
        if evaluation_cfg.get("threshold_strategy", "fixed") != "validation_f1":
            return default
        if warmup_batches < 2:
            return default
        split = batch_size
        end = min(2 * batch_size, len(y))
        if end <= split:
            return default
        model.fit(X.iloc[:split], y.iloc[:split])
        score = model.predict_proba(X.iloc[split:end])
        return best_f1_threshold(y.iloc[split:end].to_numpy(), score, default=default)

    @staticmethod
    def _load_data(
        dataset_cfg: dict[str, Any],
        seed: int,
        batch_size: int = 1000,
        warmup_batches: int = 10,
    ) -> tuple[pd.DataFrame, pd.Series, list[int]]:
        source = dataset_cfg.get("source", "synthetic")
        if source == "synthetic":
            drift = dataset_cfg.get("drift", {})
            generator_cfg = SyntheticStreamConfig(
                n_samples=int(dataset_cfg.get("n_samples", 100_000)),
                n_features=int(dataset_cfg.get("n_features", 30)),
                informative_features=int(dataset_cfg.get("informative_features", 10)),
                fraud_rate=float(dataset_cfg.get("fraud_rate", 0.01)),
                drift_type=drift.get("type", "sudden"),
                t0=int(drift.get("t0", 50_000)),
                width=int(drift.get("width", 5_000)),
                interpolation=drift.get("interpolation", "linear"),
                prevalence=dataset_cfg.get("prevalence", "drift"),
                seed=int(dataset_cfg.get("seed", 7)) + int(seed),
                target_column=dataset_cfg.get("target_column", "isFraud"),
            )
            return SyntheticStreamGenerator(generator_cfg).generate()

        time_column = dataset_cfg.get("time_column", "TransactionDT")
        path = dataset_cfg.get("path")
        cache_key = (
            source,
            str(path),
            time_column,
            dataset_cfg.get("target_column", "isFraud"),
            bool(dataset_cfg.get("include_categorical", True)),
            batch_size,
            warmup_batches,
            bool(dataset_cfg.get("scale_numeric", False)),
            tuple(dataset_cfg.get("feature_columns") or ()),
            tuple(dataset_cfg.get("behavioral_entities") or ()),
        )
        cached = _REAL_DATA_CACHE.get(cache_key)
        if cached is not None:
            X_cached, y_cached = cached
            return X_cached, y_cached, []

        X, y = load_real_dataset(
            path=path,
            source=source,
            time_column=time_column,
            target_column=dataset_cfg.get("target_column", "isFraud"),
            include_categorical=bool(dataset_cfg.get("include_categorical", True)),
            feature_columns=dataset_cfg.get("feature_columns"),
        )
        adapter = ChronologicalFeatureAdapter(
            time_column=time_column,
            include_categorical=bool(dataset_cfg.get("include_categorical", True)),
            scale_numeric=bool(dataset_cfg.get("scale_numeric", False)),
            behavioral_entities=dataset_cfg.get("behavioral_entities"),
        )
        warmup_end = min(len(X), batch_size * warmup_batches)
        transformed_parts = [adapter.fit_transform(X.iloc[:warmup_end])]
        transformed_parts.extend(
            adapter.transform(X.iloc[start:end])
            for start in range(warmup_end, len(X), batch_size)
            for end in [min(start + batch_size, len(X))]
        )
        X = pd.concat(transformed_parts, axis=0)
        _REAL_DATA_CACHE[cache_key] = (X, y)
        return X, y, []

    @staticmethod
    def _preprocess_real_features(
        X: pd.DataFrame,
        time_column: str,
        batch_size: int,
        warmup_batches: int,
        include_categorical: bool = True,
        scale_numeric: bool = False,
        behavioral_entities: list[str] | None = None,
    ) -> pd.DataFrame:
        """Compatibility adapter для callers, передающих полный frame."""
        adapter = ChronologicalFeatureAdapter(
            time_column=time_column,
            include_categorical=include_categorical,
            scale_numeric=scale_numeric,
            behavioral_entities=behavioral_entities,
        )
        warmup_end = min(len(X), batch_size * warmup_batches)
        parts = [adapter.fit_transform(X.iloc[:warmup_end])]
        parts.extend(
            adapter.transform(X.iloc[start:end])
            for start in range(warmup_end, len(X), batch_size)
            for end in [min(start + batch_size, len(X))]
        )
        return pd.concat(parts, axis=0)
