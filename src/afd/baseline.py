"""Базовая модель без adaptation и обработка дисбаланса классов.

Модель обучается на начальном окне. Обработка дисбаланса задаётся конфигурацией
и использует sample/class weights, рассчитанные только по прошлым данным.

Варианты:
- class_weight: "none" | "balanced" | "manual"
- LightGBM scale_pos_weight
- cost-sensitive sample weights из cost_fp / cost_fn
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

try:
    from lightgbm import LGBMClassifier
except ImportError:  # pragma: no cover - LightGBM необязателен при импорте
    LGBMClassifier = None  # type: ignore[assignment]

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover - XGBoost необязателен при импорте
    XGBClassifier = None  # type: ignore[assignment]

from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.ensemble import HistGradientBoostingClassifier


class BaselineModel:
    """Модель, обученная на начальном окне без adaptation.

    ``fit`` работает только с прошлыми данными. ``partial_fit`` переобучает
    модель на переданном окне и используется на этапе drift-triggered retraining.
    """

    def __init__(
        self,
        model_type: str = "lightgbm",
        class_weight: Literal["none", "balanced", "manual"] = "balanced",
        scale_pos_weight: float | None = None,
        cost_fp: float = 1.0,
        cost_fn: float = 10.0,
        n_estimators: int = 100,
        learning_rate: float = 0.05,
        max_depth: int = -1,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        random_state: int = 42,
        **kwargs,
    ) -> None:
        self.model_type = model_type
        self.class_weight = class_weight
        self.scale_pos_weight = scale_pos_weight
        self.cost_fp = cost_fp
        self.cost_fn = cost_fn
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state
        self.kwargs = kwargs
        self._model: object | None = None
        self._feature_names: list[str] | None = None
        self._validate_model_configuration()

    # ------------------------------------------------------------------ #
    # Внутренние вспомогательные методы
    # ------------------------------------------------------------------ #
    def _as_array(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            if self._feature_names is None:
                self._feature_names = list(X.columns)
            return X.to_numpy(dtype=float)
        return np.asarray(X, dtype=float)

    def _sample_weights(
        self,
        y: np.ndarray,
        class_weight_mode: Literal["none", "balanced", "manual"],
    ) -> np.ndarray:
        """Строит схему weighting только по прошлым labels."""
        y = np.asarray(y)
        w = np.ones(y.shape[0], dtype=float)
        if class_weight_mode == "balanced":
            n = y.shape[0]
            n_pos = int((y == 1).sum())
            n_neg = int((y == 0).sum())
            if n_pos > 0:
                w[y == 1] = n / (2.0 * n_pos)
            if n_neg > 0:
                w[y == 0] = n / (2.0 * n_neg)
        elif class_weight_mode == "manual":
            w[y == 1] = self.cost_fn
            w[y == 0] = self.cost_fp
        if self.scale_pos_weight is not None:
            w[y == 1] *= self.scale_pos_weight
        return w

    def _validate_model_configuration(self) -> None:
        base_model = self._build_model(include_extra_kwargs=False)
        get_params = getattr(base_model, "get_params", None)
        if not callable(get_params):
            raise TypeError(
                f"Model type {self.model_type!r} does not expose estimator parameters"
            )

        supported_parameters = set(get_params(deep=False))
        unsupported_parameters = sorted(set(self.kwargs) - supported_parameters)
        if unsupported_parameters:
            names = ", ".join(unsupported_parameters)
            raise ValueError(
                f"Unsupported parameters for model_type {self.model_type!r}: {names}"
            )

        try:
            self._build_model()
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid parameters for model_type {self.model_type!r}: {exc}"
            ) from exc

    def _build_model(self, *, include_extra_kwargs: bool = True) -> object:
        if self.model_type == "lightgbm":
            if LGBMClassifier is None:  # pragma: no cover
                raise RuntimeError("LightGBM is not installed")
            params = dict(
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                subsample=self.subsample,
                colsample_bytree=self.colsample_bytree,
                random_state=self.random_state,
                n_jobs=1,
                verbosity=-1,
                force_col_wise=True,
            )
            if include_extra_kwargs:
                params.update(self.kwargs)
            return LGBMClassifier(**params)
        if self.model_type == "logistic":
            logistic_kwargs = dict(self.kwargs) if include_extra_kwargs else {}
            max_iter = int(logistic_kwargs.pop("max_iter", 1000))
            return LogisticRegression(
                max_iter=max_iter,
                random_state=self.random_state,
                **logistic_kwargs,
            )
        if self.model_type == "sgd":
            sgd_kwargs = dict(self.kwargs) if include_extra_kwargs else {}
            return SGDClassifier(
                loss=sgd_kwargs.pop("loss", "log_loss"),
                max_iter=int(sgd_kwargs.pop("max_iter", 100)),
                tol=sgd_kwargs.pop("tol", 1e-3),
                random_state=self.random_state,
                **sgd_kwargs,
            )
        if self.model_type == "hist_gbdt":
            gbdt_kwargs = dict(self.kwargs) if include_extra_kwargs else {}
            return HistGradientBoostingClassifier(
                max_iter=int(gbdt_kwargs.pop("max_iter", 100)),
                learning_rate=float(gbdt_kwargs.pop("learning_rate", 0.05)),
                max_leaf_nodes=int(gbdt_kwargs.pop("max_leaf_nodes", 31)),
                l2_regularization=float(gbdt_kwargs.pop("l2_regularization", 1.0)),
                random_state=self.random_state,
                **gbdt_kwargs,
            )
        if self.model_type == "xgboost":
            if XGBClassifier is None:  # pragma: no cover
                raise RuntimeError("XGBoost is not installed")
            xgb_kwargs = dict(self.kwargs) if include_extra_kwargs else {}
            return XGBClassifier(
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth if self.max_depth > 0 else 6,
                subsample=self.subsample,
                colsample_bytree=self.colsample_bytree,
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method="hist",
                n_jobs=1,
                random_state=self.random_state,
                **xgb_kwargs,
            )
        raise ValueError(f"Unknown model_type: {self.model_type!r}")

    def _positive_probability(self, proba: np.ndarray) -> np.ndarray:
        """Нормализует predict_proba к колонке P(fraud)."""
        proba = np.asarray(proba)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return proba[:, 1]
        return proba.reshape(-1)

    # ------------------------------------------------------------------ #
    # Публичный интерфейс
    # ------------------------------------------------------------------ #
    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "BaselineModel":
        """Обучает только на прошлых данных, без future information.

        При одном классе в ``y`` обучение пропускается, а прежняя модель
        сохраняется.
        """
        X_arr = self._as_array(X)
        y_arr = np.asarray(y).astype(np.int64).reshape(-1)
        if len(np.unique(y_arr)) < 2:
            # На окне одного класса обучиться нельзя; сохраняем прежнюю модель.
            return self
        if sample_weight is None:
            sample_weight = self._sample_weights(y_arr, self.class_weight)
        self._model = self._build_model()
        self._model.fit(X_arr, y_arr, sample_weight=sample_weight)
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Возвращает P(fraud) для каждой строки X.

        Returns zeros (predict all legitimate) if the model has not been fitted
        yet — e.g., when all warm-up data was single-class.
        """
        if self._model is None:
            n = self._as_array(X).shape[0]
            return np.zeros(n, dtype=float)
        X_arr = self._as_array(X)
        proba = self._model.predict_proba(X_arr)
        return self._positive_probability(proba)

    def predict(self, X: pd.DataFrame | np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Hard predictions при ``threshold`` на P(fraud)."""
        return (self.predict_proba(X) >= threshold).astype(np.int64)

    def partial_fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "BaselineModel":
        """Переобучает модель на переданном окне для drift-triggered retraining.

        For LightGBM this refits a fresh model on ``X, y``; there is no true
        incremental update, so the window must contain enough recent labeled
        samples to learn a new boundary.
        """
        return self.fit(X, y, sample_weight=sample_weight)
