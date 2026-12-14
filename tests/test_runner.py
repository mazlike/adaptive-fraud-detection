"""Тесты resumable experiment runner."""

from pathlib import Path

import pandas as pd
import pytest

from afd import experiment_runner
from afd.experiment_runner import ExperimentRunner, _sweep_cases


def _config() -> dict:
    return {
        "experiment": {
            "sweep": {
                "drift_types": ["sudden"],
                "budgets": [0.01],
                "strategies": ["random"],
                "variants": ["baseline", "adwin"],
            }
        },
        "dataset": {"drift": {}},
        "active_learning": {},
        "simulator": {},
        "detector": {},
    }


def test_sweep_plan_is_deterministic() -> None:
    cases = list(_sweep_cases({**_config(), "seeds": [7, 11]}))
    assert len(cases) == 4
    assert cases[0][0] == "sudden|0.01|random|baseline|7"
    assert cases == list(_sweep_cases({**_config(), "seeds": [7, 11]}))


def test_sweep_expands_class_weights() -> None:
    cfg = _config()
    cfg["experiment"]["sweep"]["class_weights"] = ["none", "balanced"]
    cases = list(_sweep_cases({**cfg, "seeds": [7]}))

    assert len(cases) == 4
    assert cases[0][-1] == "none"
    assert cases[1][0] == "sudden|0.01|random|baseline|cw=balanced|7"


def test_case_config_applies_variant_and_class_weight(tmp_path: Path) -> None:
    cfg = _config()
    cfg["seeds"] = [7]
    cfg["dataset"] = {"drift": {}}
    cfg["model"] = {"type": "logistic", "class_weight": "balanced"}
    runner = ExperimentRunner(cfg, tmp_path)

    al_only = runner._case_config("sudden", 0.01, "random", "al_only", "none")
    assert al_only["detector"]["enabled"] is False
    assert al_only["active_learning"]["enabled"] is True
    assert al_only["model"]["class_weight"] == "none"

    ph_al = runner._case_config("sudden", 0.01, "random", "ph_al")
    assert ph_al["detector"]["type"] == "page_hinkley"
    assert ph_al["detector"]["enabled"] is True

    ph_al_cfg = _config()
    ph_al_cfg["detector"]["page_hinkley"] = {"threshold": 20.0, "input_signal": "error"}
    runner_ph = ExperimentRunner(ph_al_cfg, tmp_path)
    ph_al = runner_ph._case_config("sudden", 0.01, "random", "ph_al")
    assert ph_al["detector"]["page_hinkley"]["threshold"] == 20.0

    adwin_cfg = _config()
    adwin_cfg["detector"]["page_hinkley"] = {"threshold": 20.0}
    adwin_cfg["detector"]["type"] = "page_hinkley"
    runner_adwin = ExperimentRunner(adwin_cfg, tmp_path)
    adwin = runner_adwin._case_config("sudden", 0.01, "random", "adwin")
    assert adwin["detector"]["type"] == "adwin"

    with pytest.raises(ValueError):
        runner._case_config("sudden", 0.01, "random", "unknown")


def test_resume_skips_successful_cases_and_records_failures(tmp_path: Path, monkeypatch) -> None:
    calls: list[int] = []

    class FakePipeline:
        def __init__(self, cfg: dict) -> None:
            self.cfg = cfg

        def run(self, seed: int) -> dict:
            calls.append(seed)
            return {
                "metrics": {"pr_auc": 0.2},
                "batch_results": pd.DataFrame({"batch": [0], "pr_auc": [0.2]}),
            }

    monkeypatch.setattr(experiment_runner, "ExperimentPipeline", FakePipeline)
    cfg = {**_config(), "seeds": [7]}
    runner = ExperimentRunner(cfg, tmp_path, progress=False)
    assert runner.run_sweep() == 0
    assert calls == [7, 7]
    assert (tmp_path / "checkpoint.json").exists()

    calls.clear()
    assert runner.run_sweep() == 0
    assert calls == []
    assert len((tmp_path / "sweep_checkpoint.jsonl").read_text().splitlines()) == 2
