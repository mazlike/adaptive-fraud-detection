"""Тесты resumable experiment runner."""

from pathlib import Path

import pandas as pd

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


def test_resume_skips_successful_cases_and_records_failures(
    tmp_path: Path, monkeypatch
) -> None:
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
