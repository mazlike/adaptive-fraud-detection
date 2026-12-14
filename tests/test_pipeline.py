"""Тесты Stage 5 для config-driven experiment runner."""

from __future__ import annotations

from pathlib import Path

from afd.pipeline import ExperimentPipeline
from afd.run import run_sweep
import pandas as pd


def _config(tmp_path: Path) -> dict:
    return {
        "experiment": {"name": "test", "output_dir": str(tmp_path)},
        "dataset": {
            "source": "synthetic",
            "n_samples": 600,
            "n_features": 6,
            "informative_features": 3,
            "fraud_rate": 0.05,
            "target_column": "isFraud",
            "drift": {
                "type": "sudden",
                "t0": 300,
                "width": 100,
                "interpolation": "linear",
                "seed": 3,
            },
        },
        "simulator": {
            "batch_size": 100,
            "warmup_batches": 2,
            "adaptation_enabled": True,
        },
        "model": {
            "type": "logistic",
            "class_weight": "none",
            "cost_fp": 1.0,
            "cost_fn": 1.0,
        },
        "detector": {
            "enabled": True,
            "delta": 0.1,
            "clock": 1,
            "input_signal": "score",
            "retrain_window": 100,
            "cooldown_batches": 1,
            "warmup_batches": 2,
        },
        "active_learning": {
            "enabled": True,
            "budget_fraction": 0.2,
            "total_budget": 100,
            "strategy": "rare_aware",
            "uncertainty_measure": "margin",
            "rare_aware": {
                "fraud_score_share": 0.5,
                "exploration_share": 0.5,
            },
        },
        "evaluation": {
            "pr_auc_window": 3,
            "f1_threshold": 0.5,
        },
        "seeds": [1],
    }


def test_pipeline_runs_and_returns_serializable_outputs(tmp_path: Path) -> None:
    result = ExperimentPipeline(_config(tmp_path)).run(seed=1)
    assert result["metrics"]["seed"] == 1
    assert result["metrics"]["labels_spent_total"] <= 100
    assert not result["batch_results"].empty
    assert "pr_auc_rolling" in result["batch_results"].columns


def test_sweep_creates_output_directory_and_files(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config["experiment"]["sweep"] = {
        "drift_types": ["sudden"],
        "budgets": [0.0],
        "strategies": ["random"],
        "variants": ["baseline"],
    }
    output_dir = tmp_path / "nested" / "sweep"

    run_sweep(config, output_dir)

    assert (output_dir / "sweep_metrics.csv").exists()
    assert (output_dir / "sweep_batch_metrics.csv").exists()


def test_pipeline_uses_rolling_recovery_and_false_alarm_tolerance(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config["evaluation"].update({"recovery_metric": "rolling", "false_alarm_tolerance_batches": 2})

    result = ExperimentPipeline(config).run(seed=1)
    metrics = result["metrics"]

    assert metrics["false_alarm_count"] == 0
    assert len(metrics["recovery_time_batches"]) == 1
    assert "pr_auc_rolling" in result["batch_results"].columns


def test_sweep_runs_al_only_and_ph_al_variants(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config["experiment"]["sweep"] = {
        "drift_types": ["sudden"],
        "budgets": [0.2],
        "strategies": ["random"],
        "variants": ["al_only", "ph_al"],
    }
    output_dir = tmp_path / "variants"

    run_sweep(config, output_dir)

    summary = pd.read_csv(output_dir / "sweep_metrics.csv")
    assert set(summary["variant"]) == {"al_only", "ph_al"}
    assert set(summary["status"]) == {"success"}


def test_real_preprocessing_fits_imputation_and_categories_on_warmup() -> None:
    features = pd.DataFrame(
        {
            "month": [0, 0, 1, 1],
            "numeric": [1.0, None, 100.0, None],
            "category": ["known", "known", "future", None],
        }
    )

    encoded = ExperimentPipeline._preprocess_real_features(
        features,
        time_column="month",
        batch_size=2,
        warmup_batches=1,
    )

    assert "month" not in encoded.columns
    assert encoded.loc[1, "numeric"] == 1.0
    assert "category_future" not in encoded.columns
    assert encoded.loc[2, "category___unknown__"] == 1.0

    numeric_only = ExperimentPipeline._preprocess_real_features(
        features,
        time_column="month",
        batch_size=2,
        warmup_batches=1,
        include_categorical=False,
    )
    assert all(not column.startswith("category_") for column in numeric_only.columns)


def test_parallel_sweep_matches_sequential_artifacts(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config["experiment"]["sweep"] = {
        "drift_types": ["sudden"],
        "budgets": [0.2],
        "strategies": ["random"],
        "variants": ["baseline", "al_only", "ph_al"],
    }
    sequential_dir = tmp_path / "sequential"
    parallel_dir = tmp_path / "parallel"

    run_sweep(config, sequential_dir)
    run_sweep(config, parallel_dir, workers=2)

    for name in ("sweep_metrics.csv", "sweep_batch_metrics.csv"):
        assert (sequential_dir / name).read_bytes() == (parallel_dir / name).read_bytes()
