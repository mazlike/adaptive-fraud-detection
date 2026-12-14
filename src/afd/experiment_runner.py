"""Повторно используемый запуск экспериментов с progress и resume sweep."""

from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import time
from typing import Any, Iterator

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


def _json_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    result = dict(metrics)
    for key in _LIST_METRIC_KEYS:
        result[key] = json.dumps(result.get(key, []))
    return result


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
                            case_id = f"{drift_type}|{float(budget):g}|{strategy}|{variant}"
                            if class_weight:
                                case_id += f"|cw={class_weight}"
                            case_id += f"|{seed}"
                            yield (
                                case_id,
                                drift_type,
                                float(budget),
                                strategy,
                                variant,
                                seed,
                                class_weight,
                            )


class ExperimentRunner:
    """Модуль запуска воспроизводимых отдельных runs и sweeps."""

    def __init__(
        self,
        cfg: dict[str, Any],
        output_dir: Path,
        *,
        resume: bool = True,
        progress: bool = True,
    ) -> None:
        self.cfg = cfg
        self.output_dir = output_dir
        self.resume = resume
        self.progress = progress

    def run_sweep(self) -> int:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = self.output_dir / "sweep_checkpoint.jsonl"
        batch_checkpoint = self.output_dir / "sweep_batch_checkpoint.csv"
        completed = self._completed_ids(checkpoint) if self.resume else set()
        cases = list(_sweep_cases(self.cfg))
        total = len(cases)
        started = time.monotonic()
        done = len(completed)
        if self.progress:
            self._report(done, total, started)

        for case in cases:
            case_id, drift_type, budget, strategy, variant, seed, class_weight = case
            if case_id in completed:
                continue
            try:
                run_cfg = self._case_config(drift_type, budget, strategy, variant, class_weight)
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
            with checkpoint.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(metrics, default=str) + "\n")
            if metrics["status"] == "success":
                batch = result["batch_results"].copy()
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
            done += 1
            self._write_checkpoint_summary(checkpoint, completed, total, done)
            if self.progress:
                self._report(done, total, started)

        records = self._read_checkpoint_records(checkpoint)
        metrics_df = pd.DataFrame(records)
        metrics_df.to_csv(self.output_dir / "sweep_metrics.csv", index=False)
        if batch_checkpoint.exists():
            pd.read_csv(batch_checkpoint).to_csv(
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
        total = len(self.cfg["seeds"])
        started = time.monotonic()
        for index, seed in enumerate(self.cfg["seeds"], start=1):
            result = ExperimentPipeline(self.cfg).run(int(seed))
            rows.append(_json_metrics(dict(result["metrics"])))
            batch = result["batch_results"].copy()
            batch.insert(0, "seed", int(seed))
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
        cfg = deepcopy(self.cfg)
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

    @staticmethod
    def _completed_ids(checkpoint: Path) -> set[str]:
        completed: set[str] = set()
        for record in ExperimentRunner._read_checkpoint_records(checkpoint):
            if record.get("status") == "success":
                completed.add(str(record["case_id"]))
        return completed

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

    def _write_checkpoint_summary(self, checkpoint: Path, completed: set[str], total: int, processed: int) -> None:
        records = self._read_checkpoint_records(checkpoint)
        summary = {
            "total": total,
            "processed": processed,
            "completed": len(completed),
            "failed": sum(record.get("status") == "failed" for record in records),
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
