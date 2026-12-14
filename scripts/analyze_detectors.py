"""Сводит сравнение ADWIN и Page-Hinkley на одинаковых прогонах.

Читает ``sweep_metrics.csv`` из каталогов ``v2_detector_comparison_*`` и печатает
сводку по детекции, ложным тревогам и downstream-метрикам. Запуск:
``python scripts/analyze_detectors.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

MODELS = ("logistic", "histgbdt")
BASELINE = "al_only"
METRICS = (
    ("pr_auc_overall", "PR-AUC"),
    ("recall_at_budget_overall", "Recall@budget"),
)


def load_runs(results_root: Path) -> pd.DataFrame:
    """Читает успешные runs всех моделей в один DataFrame."""
    frames = []
    for model in MODELS:
        path = results_root / f"v2_detector_comparison_{model}" / "sweep_metrics.csv"
        frame = pd.read_csv(path)
        frame = frame[frame["status"] == "success"].copy()
        frame["model"] = model
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def first_alarm(value: object) -> int | None:
    """Первый alarm из JSON-списка батчей."""
    batches = [batch for batch in json.loads(value) if batch is not None]
    return int(batches[0]) if batches else None


def first_delay(value: object) -> float | None:
    """Первый непустой detection delay."""
    delays = [delay for delay in json.loads(value) if delay is not None]
    return float(delays[0]) if delays else None


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    """Сводка по model, drift_type и variant."""
    rows = []
    for keys, block in frame.groupby(["model", "drift_type", "variant"]):
        model, drift_type, variant = keys
        delays = [first_delay(value) for value in block["detection_delay_batches"]]
        detected = [delay for delay in delays if delay is not None]
        rows.append(
            {
                "model": model,
                "drift_type": drift_type,
                "variant": variant,
                "n": len(block),
                "alarmed": int(block["alarm_batches"].apply(lambda value: bool(json.loads(value))).sum()),
                "detected": len(detected),
                "median_delay": float(pd.Series(detected).median()) if detected else float("nan"),
                "false_alarms": float(block["false_alarm_count"].mean()),
                "pr_auc_mean": float(block["pr_auc_overall"].mean()),
                "pr_auc_std": float(block["pr_auc_overall"].std(ddof=1)),
                "recall_mean": float(block["recall_at_budget_overall"].mean()),
            }
        )
    return pd.DataFrame(rows)


def paired_deltas(frame: pd.DataFrame) -> pd.DataFrame:
    """Разница метрик к ``al_only`` на каждом seed."""
    rows = []
    keys = ["model", "drift_type", "seed"]
    baseline = frame[frame["variant"] == BASELINE]
    for variant, block in frame[frame["variant"] != BASELINE].groupby("variant"):
        merged = block.merge(baseline, on=keys, suffixes=("", "_baseline"))
        for column, label in METRICS:
            for _, row in merged.iterrows():
                rows.append(
                    {
                        "model": row["model"],
                        "drift_type": row["drift_type"],
                        "seed": int(row["seed"]),
                        "variant": variant,
                        "metric": label,
                        "delta": float(row[column] - row[f"{column}_baseline"]),
                    }
                )
    return pd.DataFrame(rows)


def format_summary(summary: pd.DataFrame) -> str:
    """Markdown-таблица сводки."""
    lines = [
        "| Model | Drift | Variant | Alarm | Detected | Median delay | FA | PR-AUC | Recall@budget |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in summary.iterrows():
        delay = "—" if pd.isna(row["median_delay"]) else f"{row['median_delay']:.1f}"
        lines.append(
            f"| {row['model']} | {row['drift_type']} | {row['variant']} | "
            f"{row['alarmed']}/{row['n']} | {row['detected']}/{row['n']} | {delay} | "
            f"{row['false_alarms']:.1f} | {row['pr_auc_mean']:.4f} ± {row['pr_auc_std']:.4f} | "
            f"{row['recall_mean']:.4f} |"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Сравнение ADWIN и Page-Hinkley")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/v2_detector_comparison"))
    args = parser.parse_args()

    frame = load_runs(args.results)
    if frame.empty:
        raise ValueError("No successful detector comparison runs")

    args.output.mkdir(parents=True, exist_ok=True)
    summary = summarize(frame)
    deltas = paired_deltas(frame)
    summary.to_csv(args.output / "detector_comparison_summary.csv", index=False)
    deltas.to_csv(args.output / "detector_comparison_deltas.csv", index=False)

    print(format_summary(summary))
    print()
    print("paired delta vs al_only")
    print(
        deltas.groupby(["variant", "metric"])
        .agg(
            mean_delta=("delta", "mean"),
            positive=("delta", lambda values: int((values > 0).sum())),
            negative=("delta", lambda values: int((values < 0).sum())),
            n=("delta", "size"),
        )
        .round(5)
        .to_string()
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
