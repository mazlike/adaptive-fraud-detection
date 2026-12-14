"""Загрузка данных и генерация синтетического потока.

Поддерживаются следующие источники:
1. IEEE-CIS Fraud Detection через
   ``kagglehub.competition_download('ieee-fraud-detection')`` или локальный CSV.
   Строки сортируются по оси времени ``TransactionDT`` без перемешивания.
2. Синтетический поток с внедрённым concept drift. Истинные точки дрейфа
   сохраняются для оценки детектора.
3. Bank Account Fraud (Kaggle
   ``sgpjesus/bank-account-fraud-dataset-neurips-2022``) с хронологическим
   порядком ``month`` и target ``fraud_bool``.
4. Credit Card Fraud (MLG-ULB), Kaggle dataset
   ``mlg-ulb/creditcardfraud``.
5. Credit Card Fraud Detection Dataset 2023, Kaggle dataset
   ``nelgiriyewithana/credit-card-fraud-detection-dataset-2023``.

Все решения preprocessing (масштабирование, кодирование, thresholds) принимаются
только на прошлых данных; этот модуль возвращает хронологические ``(X, y)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

DriftType = Literal["none", "sudden", "gradual"]
Interpolation = Literal["linear", "sigmoid"]
PrevalenceMode = Literal["drift", "constant"]


@dataclass
class SyntheticStreamConfig:
    """Конфигурация генератора синтетического потока.

    Attributes:
        n_samples: общее число samples в потоке.
        n_features: общее число features.
        informative_features: число информативных features (<= n_features).
        fraud_rate: целевая доля fraud-класса, 0.001-0.02.
        drift_type: "none" | "sudden" | "gradual".
        t0: начало drift (индекс sample), ground truth для оценки detector.
        width: окно интерполяции gradual drift в samples.
        interpolation: "linear" | "sigmoid" для gradual drift.
        prevalence: "drift" меняет долю fraud вместе с концепцией;
            "constant" калибрует каждую концепцию на ``fraud_rate``.
        seed: seed генератора случайных чисел.
        target_column: имя возвращаемого target Series.
    """

    n_samples: int = 100_000
    n_features: int = 30
    informative_features: int = 10
    fraud_rate: float = 0.01
    drift_type: DriftType = "sudden"
    t0: int = 50_000
    width: int = 5_000
    interpolation: Interpolation = "linear"
    prevalence: PrevalenceMode = "drift"
    seed: int = 7
    target_column: str = "isFraud"


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def _calibrate_bias(scores: np.ndarray, target_rate: float) -> float:
    """Подбирает bias, чтобы средняя sigmoid(score + bias) была target_rate."""
    lo, hi = -30.0, 30.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _sigmoid(scores + mid).mean() < target_rate:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


class SyntheticStreamGenerator:
    """Генерирует хронологический поток с внедрённым concept drift.

    Два class-conditional concepts задаются на informative features:

    * Concept 0 (pre-drift): fraud probability растёт с первой половиной
      informative features.
    * Concept 1 (post-drift): связь меняется — первая половина становится
      отрицательно связанной с fraud, вторая — положительно.

    Модель, обученная на concept 0, получает decision boundary, которая
    становится неверной после drift; это измеряют adaptation experiments.

    ``drift_points`` (ground truth) содержит индекс начала drift ``t0`` и
    используется для оценки detector (detection delay, false alarms).

    Fraud rate калибруется на concept 0 через bias term, чтобы наблюдаемая
    доля fraud была близка к ``fraud_rate``.
    """

    def __init__(self, cfg: SyntheticStreamConfig) -> None:
        if not 0 < cfg.fraud_rate < 1:
            raise ValueError("fraud_rate must be in (0, 1)")
        if cfg.informative_features > cfg.n_features:
            raise ValueError("informative_features cannot exceed n_features")
        if cfg.prevalence not in {"drift", "constant"}:
            raise ValueError("prevalence must be 'drift' or 'constant'")
        if not 0 <= cfg.t0 < cfg.n_samples:
            raise ValueError("t0 must be within [0, n_samples)")
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.drift_points: list[int] = []

    def generate(self) -> tuple[pd.DataFrame, pd.Series, list[int]]:
        """Генерирует (X, y, drift_points) в хронологическом порядке.

        Returns:
            X: feature DataFrame (n_samples, n_features), колонки f0..f{n-1}.
            y: target Series (n_samples,), 1 означает fraud.
            drift_points: индексы samples, с которых начинается drift.
        """
        cfg = self.cfg
        rng = self.rng
        n = cfg.n_samples

        # Признаки: независимые стандартно-нормальные значения; порядок задан генерацией.
        X = rng.standard_normal((n, cfg.n_features))
        X_inf = X[:, : cfg.informative_features]

        # --- class-conditional concepts -------------------------------------
        half = max(1, cfg.informative_features // 2)
        w0 = np.zeros(cfg.informative_features)
        w0[:half] = 1.5  # concept 0: первая половина информативна для fraud

        w1 = np.zeros(cfg.informative_features)
        w1[half:] = 1.5  # concept 1: вторая половина информативна для fraud
        w1[:half] = -1.0  # concept 1: первая половина стала антипредиктивной

        noise_scale = 0.5
        s0 = X_inf @ w0 + rng.normal(0.0, noise_scale, n)
        s1 = X_inf @ w1 + rng.normal(0.0, noise_scale, n)

        # --- калибровка доли fraud -----------------------------------------
        # constant: каждая концепция калибруется отдельно, prevalence не растёт.
        # drift: bias калибруется на concept 0, после дрейфа доля меняется.
        if cfg.prevalence == "constant":
            bias0 = _calibrate_bias(s0, cfg.fraud_rate)
            bias1 = _calibrate_bias(s1, cfg.fraud_rate)
        else:
            bias0 = _calibrate_bias(s0, cfg.fraud_rate)
            bias1 = bias0

        # --- вес интерполяции drift alpha(t) --------------------------------
        idx = np.arange(n)
        alpha = np.zeros(n)
        if cfg.drift_type == "sudden":
            alpha[idx >= cfg.t0] = 1.0
            self.drift_points = [int(cfg.t0)]
        elif cfg.drift_type == "gradual":
            end = min(cfg.t0 + cfg.width, n)
            if cfg.interpolation == "linear":
                ramp = np.clip((idx - cfg.t0) / cfg.width, 0.0, 1.0)
            else:  # sigmoid-интерполяция
                ramp = np.clip(
                    1.0 / (1.0 + np.exp(-6.0 * ((idx - cfg.t0) / max(cfg.width, 1)) - 3.0)),
                    0.0,
                    1.0,
                )
            alpha = np.where(idx < cfg.t0, 0.0, ramp)
            alpha[idx >= end] = 1.0
            self.drift_points = [int(cfg.t0)]
        else:
            self.drift_points = []

        # --- labels ----------------------------------------------------------
        if cfg.prevalence == "constant":
            p0 = _sigmoid(s0 + bias0)
            p1 = _sigmoid(s1 + bias1)
            p = (1.0 - alpha) * p0 + alpha * p1
        else:
            p = _sigmoid((1.0 - alpha) * s0 + alpha * s1 + bias0)
        y = (rng.random(n) < p).astype(np.int64)

        columns = [f"f{i}" for i in range(cfg.n_features)]
        Xdf = pd.DataFrame(X, columns=columns)
        yser = pd.Series(y, name=cfg.target_column)
        return Xdf, yser, list(self.drift_points)


def _kagglehub_ieee_path() -> Path | None:
    """Возвращает путь к train_transaction.csv через kagglehub или None.

    Требуются Kaggle API credentials (KAGGLE_USERNAME / KAGGLE_KEY или
    ~/.kaggle/kaggle.json). Возвращает None, если kagglehub недоступен или
    authentication fails.
    """
    try:
        import kagglehub  # type: ignore
    except ImportError:
        return None
    try:
        dl_dir = Path(kagglehub.competition_download("ieee-fraud-detection"))
    except Exception:
        return None
    csv_path = dl_dir / "train_transaction.csv"
    return csv_path if csv_path.exists() else None


def _drop_identifier_columns(df: pd.DataFrame) -> list[str]:
    """Возвращает identifier-подобные колонки без predictive signal."""
    drop = []
    for c in df.columns:
        cl = c.lower()
        if cl in {"transactionid"} or cl.endswith("id"):
            drop.append(c)
    return drop


def load_real_dataset(
    path: str | Path | None = None,
    source: str = "ieee-cis",
    time_column: str = "TransactionDT",
    target_column: str = "isFraud",
    include_categorical: bool = True,
    feature_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Загружает реальный хронологический fraud dataset.

    Для ``source="ieee-cis"`` сначала используется
    ``kagglehub.competition_download('ieee-fraud-detection')``, затем ``path``.
    Для ``source="creditcard"`` и других локальных источников нужен ``path``.
    Frame сортируется по ``time_column`` по возрастанию и не перемешивается.
    Identifier columns удаляются; остальные возвращаются как ``X``.

    Args:
        path: путь к локальному CSV.
        source: имя dataset: "ieee-cis", "creditcard", "creditcard_2023"
            или "bank_account_fraud".
        time_column: колонка хронологической оси времени.
        target_column: имя target-колонки.

    Returns:
        (X, y), где X отсортирован по времени, а y содержит target.
    """
    if source not in {
        "ieee-cis",
        "creditcard",
        "creditcard_2023",
        "bank_account_fraud",
    }:
        raise ValueError(f"Unsupported real dataset source: {source!r}")

    csv_path: Path | None = None
    if path is not None:
        csv_path = Path(path)
        if not csv_path.exists():
            raise FileNotFoundError(f"Dataset CSV not found: {csv_path}")
    elif source == "ieee-cis":
        csv_path = _kagglehub_ieee_path()
        if csv_path is None:
            raise RuntimeError(
                "Could not locate IEEE-CIS data. Provide `dataset.path` to a local "
                "train_transaction.csv, or configure Kaggle credentials so "
                "kagglehub.competition_download('ieee-fraud-detection') works."
            )
    elif source in {"creditcard", "creditcard_2023", "bank_account_fraud"}:
        raise RuntimeError(f"{source} data requires `dataset.path` to a local CSV file.")

    if source == "ieee-cis" and not include_categorical:
        # Numeric-only запуски IEEE-CIS не материализуют string-heavy columns.
        # Categorical columns известны из публичной train schema.
        header = pd.read_csv(csv_path, nrows=0).columns.tolist()
        categorical_columns = {
            "ProductCD",
            "card4",
            "card6",
            "P_emaildomain",
            "R_emaildomain",
            *{f"M{i}" for i in range(1, 10)},
        }
        if feature_columns is not None:
            requested = set(feature_columns) | {time_column, target_column}
            missing = requested.difference(header)
            if missing:
                raise ValueError(f"Requested feature columns not in dataset: {sorted(missing)}")
            usecols = [column for column in header if column in requested]
        else:
            usecols = [column for column in header if column not in categorical_columns]
        dtype = {column: "float32" for column in usecols if column not in {time_column, target_column}}
        dtype[time_column] = "int64"
        dtype[target_column] = "int8"
        df = pd.read_csv(
            csv_path,
            usecols=usecols,
            dtype=dtype,
            low_memory=True,
        )
    else:
        df = pd.read_csv(csv_path)

    if time_column not in df.columns:
        raise ValueError(f"time_column {time_column!r} not in dataset columns: {list(df.columns)}")
    if target_column not in df.columns:
        raise ValueError(f"target_column {target_column!r} not in dataset columns: {list(df.columns)}")

    # Только хронологический порядок, без перемешивания.
    df = df.sort_values(time_column, kind="mergesort").reset_index(drop=True)

    drop_cols = _drop_identifier_columns(df)
    X = df.drop(columns=[target_column] + drop_cols, errors="ignore")
    y = df[target_column].astype(np.int64)
    return X, y


def fraud_rate(y: pd.Series | np.ndarray) -> float:
    """Возвращает долю положительных (fraud) samples."""
    y = np.asarray(y)
    return float(y.mean()) if y.size else 0.0
