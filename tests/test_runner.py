"""Тесты resumable experiment runner."""

from concurrent.futures import Future
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from afd import experiment_runner
from afd.experiment_runner import (
    ExperimentRunner,
    _execute_case,
    _sweep_cases,
    execute_cases,
)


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
    cfg["detector"] = {"retrain_window": 300}
    cfg["simulator"]["update_window_samples"] = 2500
    runner = ExperimentRunner(cfg, tmp_path)

    al_only = runner._case_config("sudden", 0.01, "random", "al_only", "none")
    assert al_only["detector"]["enabled"] is False
    assert al_only["active_learning"]["enabled"] is True
    assert al_only["model"]["class_weight"] == "none"

    recent_only = runner._case_config("sudden", 0.01, "random", "recent_only")
    assert recent_only["detector"]["enabled"] is False
    assert recent_only["active_learning"]["enabled"] is True
    assert recent_only["simulator"]["update_window_samples"] == 300

    ph_al = runner._case_config("sudden", 0.01, "random", "ph_al")
    assert ph_al["detector"]["type"] == "page_hinkley"
    assert ph_al["detector"]["enabled"] is True
    assert ph_al["simulator"]["update_window_samples"] == 2500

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


def test_execute_cases_keeps_plan_order() -> None:
    def fake_worker(task: tuple[dict, str]) -> str:
        _, item = task
        return f"done:{item}"

    items = [f"case-{index}" for index in range(5)]

    assert list(execute_cases({}, items, worker=fake_worker, workers=1)) == [f"done:{item}" for item in items]


def test_execute_cases_parallel_keeps_order_and_bounded_window(monkeypatch) -> None:
    submitted: list[str] = []
    state: dict[str, object] = {}

    class LazyFuture(Future):
        def __init__(self, worker, task) -> None:
            super().__init__()
            self._worker, self._task = worker, task

        def result(self, timeout=None):
            state.setdefault("submitted_at_first_result", len(submitted))
            return self._worker(self._task)

    class FakePool:
        def __init__(self, *, max_workers: int, initializer=None) -> None:
            state["max_workers"] = max_workers
            state["initializer"] = initializer

        def submit(self, worker, task) -> LazyFuture:
            submitted.append(task[1])
            return LazyFuture(worker, task)

        def shutdown(self, wait=True, cancel_futures=False) -> None:
            state["shutdown"] = (wait, cancel_futures)

    def fake_worker(task: tuple[dict, str]) -> str:
        return f"done:{task[1]}"

    monkeypatch.setattr(experiment_runner, "ProcessPoolExecutor", FakePool)
    items = [f"case-{index}" for index in range(5)]

    results = execute_cases({}, items, worker=fake_worker, workers=2)
    assert submitted == []

    assert list(results) == [f"done:{item}" for item in items]
    assert state["max_workers"] == 2
    assert state["initializer"] is experiment_runner._limit_worker_threads
    assert state["shutdown"] == (True, True)
    assert state["submitted_at_first_result"] == 4
    assert len(submitted) == len(items)


def test_execute_case_records_failure_without_batch() -> None:
    cfg = {**_config(), "seeds": [7]}
    case = ("sudden|0.01|random|unknown|7", "sudden", 0.01, "random", "unknown", 7, None)

    records, batch = _execute_case((cfg, case))

    assert records[0]["status"] == "failed"
    assert "Unknown sweep variant" in records[0]["error"]
    assert batch is None


def test_baseline_runs_once_and_replicates_cells(tmp_path: Path, monkeypatch) -> None:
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
    cfg = _config()
    cfg["seeds"] = [7]
    cfg["experiment"]["sweep"] = {
        "drift_types": ["sudden"],
        "budgets": [0.01, 0.05],
        "strategies": ["random", "rare_aware"],
        "variants": ["baseline"],
    }
    runner = ExperimentRunner(cfg, tmp_path, progress=False)

    assert runner.run_sweep() == 0

    assert calls == [7]
    metrics = pd.read_csv(tmp_path / "sweep_metrics.csv")
    assert len(metrics) == 4
    assert set(metrics["budget_fraction"]) == {0.01, 0.05}
    assert set(metrics["strategy"]) == {"random", "rare_aware"}
    assert metrics["case_id"].nunique() == 4
    batch = pd.read_csv(tmp_path / "sweep_batch_metrics.csv")
    assert len(batch) == 1


def test_empty_plan_writes_summary(tmp_path: Path) -> None:
    cfg = {**_config(), "seeds": []}
    runner = ExperimentRunner(cfg, tmp_path, progress=False)

    assert runner.run_sweep() == 0

    summary = json.loads((tmp_path / "checkpoint.json").read_text())
    assert summary["total"] == 0
    assert summary["processed"] == 0


def test_retried_case_replaces_failed_row(tmp_path: Path, monkeypatch) -> None:
    attempts: list[str] = []

    class FlakyPipeline:
        def __init__(self, cfg: dict) -> None:
            self.cfg = cfg

        def run(self, seed: int) -> dict:
            attempts.append("run")
            if len(attempts) == 1:
                raise RuntimeError("boom")
            return {
                "metrics": {"pr_auc": 0.2},
                "batch_results": pd.DataFrame({"batch": [0], "pr_auc": [0.2]}),
            }

    monkeypatch.setattr(experiment_runner, "ExperimentPipeline", FlakyPipeline)
    cfg = {**_config(), "seeds": [7]}
    runner = ExperimentRunner(cfg, tmp_path, progress=False)

    assert runner.run_sweep() == 0
    summary = json.loads((tmp_path / "checkpoint.json").read_text())
    assert (summary["completed"], summary["failed"]) == (1, 1)

    assert runner.run_sweep() == 0

    summary = json.loads((tmp_path / "checkpoint.json").read_text())
    assert (summary["completed"], summary["failed"]) == (2, 0)
    metrics = pd.read_csv(tmp_path / "sweep_metrics.csv")
    assert len(metrics) == 2
    assert set(metrics["status"]) == {"success"}


def test_duplicated_batch_rows_collapse_on_resume(tmp_path: Path, monkeypatch) -> None:
    class FakePipeline:
        def __init__(self, cfg: dict) -> None:
            self.cfg = cfg

        def run(self, seed: int) -> dict:
            return {
                "metrics": {"pr_auc": 0.2},
                "batch_results": pd.DataFrame({"batch": [0, 1, 2], "pr_auc": [0.2, 0.2, 0.2]}),
            }

    monkeypatch.setattr(experiment_runner, "ExperimentPipeline", FakePipeline)
    cfg = {**_config(), "seeds": [7]}
    runner = ExperimentRunner(cfg, tmp_path, progress=False)
    assert runner.run_sweep() == 0

    checkpoint = tmp_path / "sweep_batch_checkpoint.csv"
    frame = pd.read_csv(checkpoint)
    pd.concat([frame, frame], ignore_index=True).to_csv(checkpoint, index=False)

    assert runner.run_sweep() == 0

    batch = pd.read_csv(tmp_path / "sweep_batch_metrics.csv")
    assert len(batch) == len(frame)
    assert batch.groupby("case_id").size().unique().tolist() == [3]


def test_main_resolves_workers_from_flag_and_config(tmp_path: Path, monkeypatch) -> None:
    from afd import run as run_module

    captured: dict[str, int] = {}

    class StubRunner:
        def __init__(self, cfg: dict, output_dir: Path, *, resume: bool, progress: bool, workers: int) -> None:
            captured["workers"] = workers

        def run_sweep(self) -> int:
            return 0

    monkeypatch.setattr(run_module, "ExperimentRunner", StubRunner)
    cfg = yaml.safe_load(Path("configs/pilot_v2_histgbdt.yaml").read_text())
    cfg["experiment"]["output_dir"] = str(tmp_path / "out")
    config_path = tmp_path / "cfg.yaml"
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    assert run_module.main(["--config", str(config_path), "--sweep", "--workers", "3"]) == 0
    assert captured["workers"] == 3

    cfg["experiment"]["workers"] = 2
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    assert run_module.main(["--config", str(config_path), "--sweep"]) == 0
    assert captured["workers"] == 2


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
