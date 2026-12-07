"""Подбирает параметры HistGBDT и XGBoost на warm-up train/validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import pandas as pd
import yaml
from sklearn.metrics import average_precision_score, f1_score

from afd.baseline import BaselineModel
from afd.data import load_real_dataset
from afd.features import ChronologicalFeatureAdapter
from afd.metrics import best_f1_threshold


_CANDIDATES = {
    "hist_gbdt": [
        {
            "max_iter": 100,
            "learning_rate": 0.05,
            "max_leaf_nodes": 31,
            "l2_regularization": 1.0,
        },
        {
            "max_iter": 150,
            "learning_rate": 0.05,
            "max_leaf_nodes": 31,
            "l2_regularization": 1.0,
        },
        {
            "max_iter": 100,
            "learning_rate": 0.05,
            "max_leaf_nodes": 63,
            "l2_regularization": 1.0,
        },
    ],
    "xgboost": [
        {
            "n_estimators": 100,
            "learning_rate": 0.05,
            "max_depth": 6,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        },
        {
            "n_estimators": 200,
            "learning_rate": 0.05,
            "max_depth": 4,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        },
        {
            "n_estimators": 200,
            "learning_rate": 0.05,
            "max_depth": 6,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        },
    ],
}


def _warmup_data(
    config: dict,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    dataset = config["dataset"]
    batch_size = int(config["simulator"]["batch_size"])
    X, y = load_real_dataset(
        path=dataset["path"],
        source=dataset["source"],
        time_column=dataset["time_column"],
        target_column=dataset["target_column"],
        include_categorical=bool(dataset.get("include_categorical", False)),
        feature_columns=dataset.get("feature_columns"),
    )
    train_raw = X.iloc[:batch_size]
    validation_raw = X.iloc[batch_size : 2 * batch_size]
    train_y = y.iloc[:batch_size]
    validation_y = y.iloc[batch_size : 2 * batch_size]
    if len(train_raw) != batch_size or len(validation_raw) != batch_size:
        raise ValueError("Для подбора нужны два полных warm-up batch.")

    adapter = ChronologicalFeatureAdapter(
        time_column=dataset["time_column"],
        include_categorical=bool(dataset.get("include_categorical", False)),
        scale_numeric=bool(dataset.get("scale_numeric", False)),
        behavioral_entities=dataset.get("behavioral_entities"),
    )
    adapter.fit(train_raw)
    train_X = adapter.transform(train_raw)
    validation_X = adapter.transform(validation_raw)
    if not train_X.columns.equals(validation_X.columns):
        raise ValueError("Схемы train и validation признаков различаются.")
    return train_X, train_y, validation_X, validation_y


def tune(config_path: Path, output_path: Path, seed: int) -> pd.DataFrame:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    train_X, train_y, validation_X, validation_y = _warmup_data(config)
    configured_model = config["model"]
    base_model_config = {
        key: configured_model[key]
        for key in ("class_weight", "scale_pos_weight", "cost_fp", "cost_fn")
        if key in configured_model
    }
    rows: list[dict[str, object]] = []

    for model_type, candidates in _CANDIDATES.items():
        for candidate in candidates:
            model_config = dict(base_model_config)
            model_config.update(candidate)
            model = BaselineModel(
                model_type=model_type,
                random_state=seed,
                **model_config,
            )
            started = time.perf_counter()
            model.fit(train_X, train_y)
            scores = model.predict_proba(validation_X)
            threshold = best_f1_threshold(
                validation_y.to_numpy(),
                scores,
                default=float(config["evaluation"].get("f1_threshold", 0.5)),
            )
            elapsed = time.perf_counter() - started
            rows.append(
                {
                    "model": model_type,
                    "seed": seed,
                    "train_rows": len(train_y),
                    "validation_rows": len(validation_y),
                    "validation_pr_auc": average_precision_score(validation_y, scores),
                    "validation_f1": f1_score(
                        validation_y,
                        scores >= threshold,
                        zero_division=0,
                    ),
                    "validation_threshold": threshold,
                    "parameters": json.dumps(candidate, sort_keys=True),
                    "elapsed_seconds": elapsed,
                }
            )

    result = pd.DataFrame(rows).sort_values(
        ["model", "validation_pr_auc"],
        ascending=[True, False],
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Подбор HistGBDT и XGBoost только на warm-up данных"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = tune(args.config, args.output, args.seed)
    print(result.to_string(index=False))
    print(f"Результаты сохранены: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
