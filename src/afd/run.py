"""Command-line adapter для воспроизводимых fraud experiments."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import yaml

from afd.baseline import BaselineModel
from afd.experiment_runner import ExperimentRunner


def load_config(path: str) -> dict[str, Any]:
    """Загружает YAML configuration file."""
    with open(path, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config file {path!r} must contain a YAML mapping")
    return cfg


def validate_config(cfg: dict[str, Any]) -> None:
    """Проверяет обязательные sections и model settings до запуска."""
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
    missing = [key for key in required if key not in cfg]
    if missing:
        raise ValueError(f"Config missing required sections: {missing}")

    model_config = cfg["model"]
    if not isinstance(model_config, dict):
        raise ValueError("Config section 'model' must be a YAML mapping")
    model_params = dict(model_config)
    model_type = model_params.pop("type", "lightgbm")
    try:
        BaselineModel(model_type=model_type, **model_params)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid model configuration: {exc}") from exc


def run_sweep(
    cfg: dict[str, Any],
    output_dir: Path,
    *,
    resume: bool = True,
    progress: bool = False,
    workers: int = 1,
) -> int:
    """Compatibility wrapper над deep experiment runner interface."""
    return ExperimentRunner(
        cfg,
        output_dir,
        resume=resume,
        progress=progress,
        workers=workers,
    ).run_sweep()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="afd.run")
    parser.add_argument("--config", required=True, help="Путь к YAML config")
    parser.add_argument("--sweep", action="store_true", help="Запустить настроенный sweep")
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Игнорировать checkpoint sweep и начать заново",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Отключить progress и ETA",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Число процессов для sweep/seeds (по умолчанию 1 или experiment.workers)",
    )
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    validate_config(cfg)

    output_dir = Path(cfg["experiment"].get("output_dir", "results"))
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"[afd.run] config loaded: {args.config}", flush=True)
    print(f"[afd.run] experiment: {cfg['experiment']['name']}", flush=True)

    runner = ExperimentRunner(
        cfg,
        output_dir,
        resume=not args.no_resume,
        progress=not args.no_progress,
        workers=args.workers if args.workers is not None else int(cfg["experiment"].get("workers", 1)),
    )
    if args.sweep or cfg["experiment"].get("sweep", {}).get("enabled", False):
        return runner.run_sweep()
    return runner.run_seeds()


if __name__ == "__main__":
    sys.exit(main())
