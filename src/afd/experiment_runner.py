"""Повторно используемый запуск экспериментов с progress и resume sweep."""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor
from copy import deepcopy
import json
import os
from pathlib import Path
import time
from typing import Any, Callable, Iterator, Sequence

import pandas as pd
import yaml

from afd.pipeline import ExperimentPipeline


_LIST_METRIC_KEYS = (
    "drift_points",
    "alarm_batches",
    "detection_delay_batches",
    "retrain_batches",
    "recovery_time_batches",
)

Task = tuple[dict[str, Any], Any]
Worker = Callable[[Task], Any]


def _json_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    result = dict(metrics)
    for key in _LIST_METRIC_KEYS:
        result[key] = json.dumps(result.get(key, []))
    return result


def _case_id(
    drift_type: str,
    budget: float,
    strategy: str,
    variant: str,
    seed: int,
    class_weight: str | None,
) -> str:
    """Стабильный идентификатор запуска для чекпоинта."""
    case_id = f"{drift_type}|{float(budget):g}|{strategy}|{variant}"
    if class_weight:
        case_id += f"|cw={class_weight}"
    return case_id + f"|{seed}"


def _sweep_cases(
    cfg: dict[str, Any],
) -> Iterator[tuple[str, str, float, str, str, int, str | None]]:
    sweep = cfg["experiment"].get("sweep", {})
    drift_types = sweep.get("drift_types", ["sudden", "gradual"])
    budgets = sweep.get("budgets", [0.01, 0.05, 0.10])
    strategies = sweep.get("strategies", ["random", "uncertainty", "rare_aware"])
    variants = sweep.get("variants", ["baseline", "adwin", "adwin_al"])
    class_weights = sweep.get("class_weights") or [None]
    seeds = [int(seed) for seed in cfg.get("seeds", [])]
    for drift_type in drift_types:
        for budget in budgets:
            for strategy in strategies:
                for variant in variants:
                    for class_weight in class_weights:
                        for seed in seeds:
                            if variant == "baseline" and (budget != budgets[0] or strategy != strategies[0]):
                                # baseline не зависит от бюджета и стратегии:
                                # один запуск, строки реплицируются в run_sweep.
                                continue
                            case_id = _case_id(drift_type, budget, strategy, variant, seed, class_weight)
                            yield (
                                case_id,
                                drift_type,
                                float(budget),
                                strategy,
                                variant,
                                seed,
                                class_weight,
                            )


def _baseline_cells(cfg: dict[str, Any]) -> list[tuple[float, str]]:
    """Ячейки бюджета и стратегии, в которые реплицируется baseline."""
    sweep = cfg["experiment"].get("sweep", {})
    budgets = [float(budget) for budget in sweep.get("budgets", [0.01, 0.05, 0.10])]
    strategies = list(sweep.get("strategies", ["random", "uncertainty", "rare_aware"]))
    return [(budget, strategy) for budget in budgets for strategy in strategies]


def _build_case_config(
    cfg: dict[str, Any],
    drift_type: str,
    budget: float,
    strategy: str,
    variant: str,
    class_weight: str | None = None,
) -> dict[str, Any]:
    cfg = deepcopy(cfg)
    cfg["dataset"]["drift"]["type"] = drift_type
    cfg["active_learning"]["budget_fraction"] = budget
    cfg["active_learning"]["strategy"] = strategy
    if class_weight is not None:
        cfg["model"]["class_weight"] = class_weight
    if variant == "baseline":
        cfg["simulator"]["adaptation_enabled"] = False
        cfg["detector"]["enabled"] = False
        cfg["active_learning"]["enabled"] = False
    elif variant == "adwin":
        cfg["simulator"]["adaptation_enabled"] = True
        cfg["detector"].update({"enabled": True, "type": "adwin"})
        cfg["active_learning"]["enabled"] = False
    elif variant == "al_only":
        cfg["simulator"]["adaptation_enabled"] = True
        cfg["detector"]["enabled"] = False
        cfg["active_learning"]["enabled"] = True
    elif variant == "recent_only":
        # То же окно, что у drift-retrain, но без детектора: обновление
        # каждым батчем. Отделяет эффект окна от эффекта триггера.
        cfg["simulator"]["adaptation_enabled"] = True
        cfg["detector"]["enabled"] = False
        cfg["active_learning"]["enabled"] = True
        cfg["simulator"]["update_window_samples"] = int(cfg["detector"].get("retrain_window", 300))
    elif variant == "adwin_al":
        cfg["simulator"]["adaptation_enabled"] = True
        cfg["detector"].update({"enabled": True, "type": "adwin"})
        cfg["active_learning"]["enabled"] = True
    elif variant == "ph_al":
        cfg["simulator"]["adaptation_enabled"] = True
        cfg["detector"].update({"enabled": True, "type": "page_hinkley"})
        cfg["active_learning"]["enabled"] = True
    else:
        raise ValueError(f"Unknown sweep variant: {variant!r}")
    return cfg


def _execute_case(task: Task) -> tuple[list[dict[str, Any]], pd.DataFrame | None]:
    """Один запуск sweep: строки чекпоинта и batch-строки для записи."""
    cfg, case = task
    case_id, drift_type, budget, strategy, variant, seed, class_weight = case
    try:
        run_cfg = _build_case_config(cfg, drift_type, budget, strategy, variant, class_weight)
        result = ExperimentPipeline(run_cfg).run(seed)
        metrics = _json_metrics(dict(result["metrics"]))
        metrics.update(
            {
                "case_id": case_id,
                "status": "success",
                "drift_type": drift_type,
                "budget_fraction": budget,
                "strategy": strategy,
                "variant": variant,
                "class_weight": class_weight or "config",
            }
        )
        batch: pd.DataFrame | None = result["batch_results"]
    except Exception as exc:
        metrics = {
            "case_id": case_id,
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "drift_type": drift_type,
            "budget_fraction": budget,
            "strategy": strategy,
            "variant": variant,
            "class_weight": class_weight or "config",
        }
        batch = None
    records = [metrics]
    if metrics["status"] == "success" and variant == "baseline":
        records = [
            {
                **metrics,
                "case_id": _case_id(drift_type, cell_budget, cell_strategy, variant, seed, class_weight),
                "budget_fraction": cell_budget,
                "strategy": cell_strategy,
            }
            for cell_budget, cell_strategy in _baseline_cells(cfg)
        ]
    return records, batch


def _execute_seed(task: Task) -> tuple[dict[str, Any], pd.DataFrame]:
    """Один запуск run_seeds: строка метрик и batch-строки с номером seed."""
    cfg, seed = task
    result = ExperimentPipeline(cfg).run(int(seed))
    batch = result["batch_results"].copy()
    batch.insert(0, "seed", int(seed))
    return _json_metrics(dict(result["metrics"])), batch


def _limit_worker_threads() -> None:
    """Отдаёт воркеру один поток: OpenMP внутри HistGBDT конкурирует за память."""
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)


def execute_cases(
    cfg: dict[str, Any],
    items: Sequence[Any],
    *,
    worker: Worker = _execute_case,
    workers: int = 1,
) -> Iterator[Any]:
    """Считает tasks и отдаёт результаты в порядке плана.

    ``workers=1`` — обычный ленивый цикл в текущем процессе. Больше
    одного воркера — пул процессов с окном ``2 * workers`` задач в полёте;
    порядок выдачи сохраняется, чтобы артефакты совпадали с последовательным
    прогоном.

    Ошибка одного запуска приходит обычным исключением и превращается в
    ``status=failed``; смерть самого процесса (``BrokenProcessPool``) роняет
    sweep целиком — resume продолжит с чекпоинта.
    """
    tasks = [(cfg, item) for item in items]
    if workers <= 1:
        for task in tasks:
            yield worker(task)
        return

    queue = deque(tasks)
    inflight: deque[Future] = deque()
    window = max(2 * workers, workers + 1)
    pool = ProcessPoolExecutor(max_workers=workers, initializer=_limit_worker_threads)
    try:
        while queue or inflight:
            while queue and len(inflight) < window:
                inflight.append(pool.submit(worker, queue.popleft()))
            yield inflight.popleft().result()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


class ExperimentRunner:
    """Модуль запуска воспроизводимых отдельных runs и sweeps."""

    def __init__(
        self,
        cfg: dict[str, Any],
        output_dir: Path,
        *,
        resume: bool = True,
        progress: bool = True,
        workers: int = 1,
    ) -> None:
        self.cfg = cfg
        self.output_dir = output_dir
        self.resume = resume
        self.progress = progress
        self.workers = workers

    def _baseline_cells(self) -> list[tuple[float, str]]:
        """Ячейки бюджета и стратегии, в которые реплицируется baseline."""
        return _baseline_cells(self.cfg)

    def run_sweep(self) -> int:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = self.output_dir / "sweep_checkpoint.jsonl"
        batch_checkpoint = self.output_dir / "sweep_batch_checkpoint.csv"
        existing = self._read_checkpoint_records(checkpoint) if self.resume else []
        plan = list(_sweep_cases(self.cfg))
        # В чекпоинте baseline лежит и реплицированными строками:
        # считаем только id из плана.
        plan_ids = {case[0] for case in plan}
        completed = {
            str(record["case_id"])
            for record in existing
            if record.get("status") == "success" and str(record["case_id"]) in plan_ids
        }
        failed_ids = {
            str(record["case_id"])
            for record in existing
            if record.get("status") == "failed" and str(record["case_id"]) not in completed
        }
        failed = len(failed_ids)
        total = len(plan)
        pending = [case for case in plan if case[0] not in completed]
        started = time.monotonic()
        done = len(completed)
        self._write_checkpoint_summary(total, done, len(completed), failed)
        if self.progress:
            self._report(done, total, started)

        results = execute_cases(self.cfg, pending, worker=_execute_case, workers=self.workers)
        for case, (records, batch) in zip(pending, results):
            case_id, drift_type, budget, strategy, variant, seed, class_weight = case
            if batch is not None:
                batch = batch.copy()
                for column, value in (
                    ("seed", seed),
                    ("drift_type", drift_type),
                    ("budget_fraction", budget),
                    ("strategy", strategy),
                    ("variant", variant),
                    ("class_weight", class_weight or "config"),
                    ("case_id", case_id),
                ):
                    batch.insert(0, column, value)
                batch.to_csv(
                    batch_checkpoint,
                    mode="a",
                    header=not batch_checkpoint.exists(),
                    index=False,
                )
                completed.add(case_id)
                failed_ids.discard(case_id)
            else:
                failed_ids.add(case_id)
            with checkpoint.open("a", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(record, default=str) + "\n")
            done += 1
            failed = len(failed_ids)
            self._write_checkpoint_summary(total, done, len(completed), failed)
            if self.progress:
                self._report(done, total, started)

        records = self._read_checkpoint_records(checkpoint)
        metrics_df = pd.DataFrame(records)
        if not metrics_df.empty:
            # Повторный запуск после падения оставляет строку failed и строку
            # success с тем же case_id: для анализа нужна последняя.
            metrics_df = metrics_df.drop_duplicates(subset="case_id", keep="last")
        metrics_df.to_csv(self.output_dir / "sweep_metrics.csv", index=False)
        if batch_checkpoint.exists():
            # Повторный запуск после падения дописывает те же batch-строки:
            # точные дубли схлопываются, разные строки кейса остаются.
            pd.read_csv(batch_checkpoint).drop_duplicates(keep="last").to_csv(
                self.output_dir / "sweep_batch_metrics.csv",
                index=False,
            )
        (self.output_dir / "sweep_config.yaml").write_text(
            yaml.safe_dump(self.cfg, sort_keys=False),
            encoding="utf-8",
        )
        print(f"[afd.run] completed sweep with {done}/{total} runs", flush=True)
        print(f"[afd.run] sweep results saved to: {self.output_dir}", flush=True)
        return 0

    def run_seeds(self) -> int:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        rows: list[dict[str, Any]] = []
        batches: list[pd.DataFrame] = []
        seeds = [int(seed) for seed in self.cfg["seeds"]]
        total = len(seeds)
        started = time.monotonic()
        results = execute_cases(self.cfg, seeds, worker=_execute_seed, workers=self.workers)
        for index, (row, batch) in enumerate(results, start=1):
            rows.append(row)
            batches.append(batch)
            if self.progress:
                self._report(index, total, started)
        pd.DataFrame(rows).to_csv(self.output_dir / "metrics_by_seed.csv", index=False)
        if batches:
            pd.concat(batches, ignore_index=True).to_csv(self.output_dir / "batch_metrics.csv", index=False)
        (self.output_dir / "metrics_by_seed.json").write_text(
            json.dumps(rows, indent=2, default=str),
            encoding="utf-8",
        )
        print(f"[afd.run] completed {total} seed(s)", flush=True)
        print(f"[afd.run] results saved to: {self.output_dir}", flush=True)
        return 0

    def _case_config(
        self,
        drift_type: str,
        budget: float,
        strategy: str,
        variant: str,
        class_weight: str | None = None,
    ) -> dict[str, Any]:
        return _build_case_config(self.cfg, drift_type, budget, strategy, variant, class_weight)

    @staticmethod
    def _read_checkpoint_records(checkpoint: Path) -> list[dict[str, Any]]:
        if not checkpoint.exists():
            return []
        records: list[dict[str, Any]] = []
        with checkpoint.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(record, dict):
                    records.append(record)
        return records

    def _write_checkpoint_summary(self, total: int, processed: int, completed: int, failed: int) -> None:
        summary = {
            "total": total,
            "processed": processed,
            "completed": completed,
            "failed": failed,
            "updated_at": time.time(),
        }
        target = self.output_dir / "checkpoint.json"
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        os.replace(temporary, target)

    def _report(self, done: int, total: int, started: float, current: str | None = None) -> None:
        elapsed = max(time.monotonic() - started, 1e-9)
        rate = done / elapsed
        remaining = (total - done) / rate if rate > 0 else float("inf")
        eta = "unknown" if remaining == float("inf") else f"{remaining / 60:.1f} min"
        percent = 100.0 * done / total if total else 100.0
        print(
            f"[afd.progress] {done}/{total} ({percent:5.1f}%) "
            f"rate={rate * 60:.2f} runs/min eta={eta}" + (f" current={current}" if current else ""),
            flush=True,
        )
