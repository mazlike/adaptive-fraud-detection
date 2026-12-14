"""Smoke-тесты Stage 0: загрузка config и запуск entry point."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from afd.run import validate_config

CONFIG = Path("configs/experiment.yaml")

MATRIX_CONFIGS = (
    Path("configs/report_experiment_v2_logistic.yaml"),
    Path("configs/report_experiment_v2_histgbdt.yaml"),
    Path("configs/prevalence_control_v2.yaml"),
)


@pytest.mark.parametrize("path", MATRIX_CONFIGS)
def test_v2_configs_use_calibrated_detector_and_short_window(path: Path) -> None:
    """Защищает design freeze v2: калиброванные детекторы и окно 300 меток."""
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    assert cfg["detector"]["retrain_window"] == 300
    assert cfg["detector"]["delta"] == pytest.approx(0.05)
    assert cfg["detector"]["warmup_batches"] == 10
    assert cfg["detector"]["page_hinkley"]["threshold"] == pytest.approx(5.0)
    assert cfg["dataset"]["n_samples"] == 20000
    assert cfg["evaluation"]["recovery_definition"] == "drop_registered"
    assert cfg["dataset"]["drift"]["t0"] == 10000
    assert cfg["dataset"]["drift"]["width"] == 2000
    assert set(cfg["experiment"]["sweep"]["variants"]) >= {
        "al_only",
        "recent_only",
        "adwin_al",
        "ph_al",
    }


def test_strategy_extension_adds_new_seeds_only_for_h3_h4_cells() -> None:
    """Добор seeds не пересекается с матрицей и покрывает только одну ячейку."""
    with Path("configs/strategy_extension_v2_histgbdt.yaml").open("r", encoding="utf-8") as fh:
        extension = yaml.safe_load(fh)
    with Path("configs/report_experiment_v2_histgbdt.yaml").open("r", encoding="utf-8") as fh:
        matrix = yaml.safe_load(fh)

    sweep = extension["experiment"]["sweep"]
    assert set(sweep["variants"]) == {"adwin_al"}
    assert sweep["drift_types"] == ["sudden"]
    assert sweep["budgets"] == [0.10]
    assert set(extension["seeds"]).isdisjoint(matrix["seeds"])
    assert extension["dataset"]["n_samples"] == matrix["dataset"]["n_samples"]


def test_baf_v2_uses_validation_threshold() -> None:
    """Внешняя проверка BAF перезапускается с порогом по прошлым данным."""
    with Path("configs/real_bank_account_fraud_v2.yaml").open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    assert cfg["evaluation"]["threshold_strategy"] == "validation_f1"
    # Окна согласованы с матрицей: обычное обновление длиннее, чем retrain
    # по тревоге, поэтому тревога даёт более свежую подгонку, а не более старую.
    assert cfg["simulator"]["update_window_samples"] == 10000
    assert cfg["detector"]["retrain_window"] == 2500
    assert cfg["detector"]["delta"] == pytest.approx(0.05)
    assert cfg["detector"]["warmup_batches"] == 10
    assert "recent_only" in cfg["experiment"]["sweep"]["variants"]


def test_prevalence_control_matches_matrix_cells() -> None:
    """Контроль prevalence сравнивается с матрицей в тех же ячейках."""
    with Path("configs/prevalence_control_v2.yaml").open("r", encoding="utf-8") as fh:
        control = yaml.safe_load(fh)
    with Path("configs/report_experiment_v2_histgbdt.yaml").open("r", encoding="utf-8") as fh:
        matrix = yaml.safe_load(fh)

    assert control["dataset"]["prevalence"] == "constant"
    assert control["model"]["type"] == matrix["model"]["type"]
    assert control["seeds"] == matrix["seeds"]
    assert set(control["experiment"]["sweep"]["strategies"]) == set(matrix["experiment"]["sweep"]["strategies"])
    assert set(control["experiment"]["sweep"]["budgets"]) <= set(matrix["experiment"]["sweep"]["budgets"])


def test_config_loads() -> None:
    """Проверяет разбор experiment config и наличие обязательных sections."""
    with CONFIG.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    required = [
        "experiment",
        "dataset",
        "simulator",
        "model",
        "detector",
        "active_learning",
        "evaluation",
        "seeds",
    ]
    for key in required:
        assert key in cfg, f"missing config section: {key}"
    assert cfg["dataset"]["drift"]["type"] in {"none", "sudden", "gradual"}
    assert cfg["active_learning"]["strategy"] in {"random", "uncertainty", "rare_aware"}


def test_entry_point_runs(tmp_path: Path) -> None:
    """Проверяет завершение CLI на малой воспроизводимой configuration."""
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "afd.run",
            "--config",
            str(_small_config(tmp_path)),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "completed" in result.stdout


def _small_config(tmp_path: Path) -> Path:
    with CONFIG.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["experiment"]["output_dir"] = str(tmp_path / "results")
    cfg["dataset"]["n_samples"] = 600
    cfg["dataset"]["n_features"] = 8
    cfg["dataset"]["informative_features"] = 4
    cfg["dataset"]["drift"]["t0"] = 300
    cfg["dataset"]["drift"]["width"] = 100
    cfg["simulator"]["batch_size"] = 100
    cfg["simulator"]["warmup_batches"] = 2
    cfg["model"]["type"] = "logistic"
    cfg["seeds"] = [42]
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


def test_validate_config_rejects_invalid_model_parameters() -> None:
    cfg = {
        "experiment": {},
        "dataset": {},
        "simulator": {},
        "model": {
            "type": "logistic",
            "unsupported_family_parameter": True,
        },
        "detector": {},
        "active_learning": {},
        "evaluation": {},
        "seeds": [],
    }

    with pytest.raises(ValueError, match="Invalid model configuration"):
        validate_config(cfg)
