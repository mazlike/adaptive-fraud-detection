"""Сводит ablation по class_weight: средние и paired deltas к ``none``.

Запуск:
``python scripts/analyze_imbalance.py --results results/v2_imbalance_ablation``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

METRICS = [
    ("pr_auc_overall", "PR-AUC"),
    ("f1_overall", "F1"),
    ("recall_at_budget_overall", "Recall@budget"),
]
BASELINE = "none"


def load_success(path: Path) -> pd.DataFrame:
    """Читает sweep_metrics.csv и оставляет успешные запуски."""
    frame = pd.read_csv(path)
    return frame[frame["status"] == "success"].copy()


def summary_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """mean и std метрик по drift_type и class_weight."""
    rows = []
    grouped = frame.groupby(["drift_type", "class_weight"], dropna=False)
    for (drift_type, class_weight), block in grouped:
        for column, label in METRICS:
            rows.append(
                {
                    "drift_type": drift_type,
                    "class_weight": class_weight,
                    "metric": label,
                    "mean": float(block[column].mean()),
                    "std": float(block[column].std(ddof=1)),
                    "n": int(block[column].count()),
                }
            )
    return pd.DataFrame(rows)


def paired_delta_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Разница метрики к baseline ``none`` на каждом seed."""
    rows = []
    for drift_type, block in frame.groupby("drift_type"):
        for class_weight, variant_block in block.groupby("class_weight"):
            if class_weight == BASELINE:
                continue
            merged = variant_block.merge(
                block[block["class_weight"] == BASELINE],
                on="seed",
                suffixes=("", "_baseline"),
            )
            for column, label in METRICS:
                for _, row in merged.iterrows():
                    rows.append(
                        {
                            "drift_type": drift_type,
                            "seed": int(row["seed"]),
                            "class_weight": class_weight,
                            "metric": label,
                            "value": float(row[column]),
                            "baseline": float(row[f"{column}_baseline"]),
                            "delta": float(row[column] - row[f"{column}_baseline"]),
                        }
                    )
    return pd.DataFrame(rows)


def _markdown_table(frame: pd.DataFrame, index: list[str], column: str) -> str:
    pivot = frame.pivot(index=index, columns="metric", values=column)
    headers = [" | ".join(index + [label for _, label in METRICS])]
    lines = ["| " + headers[0] + " |", "|" + "---|" * (len(index) + len(METRICS))]
    for key, row in pivot.iterrows():
        key_values = key if isinstance(key, tuple) else (key,)
        cells = [str(value) for value in key_values]
        cells += [f"{row[label]:.5f}" for _, label in METRICS]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Анализ class_weight ablation")
    parser.add_argument("--results", type=Path, default=Path("results/v2_imbalance_ablation"))
    args = parser.parse_args()

    frame = load_success(args.results / "sweep_metrics.csv")
    if frame.empty:
        raise ValueError("No successful runs in sweep_metrics.csv")

    summary = summary_rows(frame)
    deltas = paired_delta_rows(frame)
    summary.to_csv(args.results / "imbalance_summary.csv", index=False)
    deltas.to_csv(args.results / "imbalance_deltas.csv", index=False)

    print("mean")
    print(_markdown_table(summary, ["drift_type", "class_weight"], "mean"))
    print()
    print("std")
    print(_markdown_table(summary, ["drift_type", "class_weight"], "std"))
    print()
    print("paired delta vs none")
    print(
        deltas.groupby(["class_weight", "metric"])
        .agg(
            mean_delta=("delta", "mean"),
            positive=("delta", lambda values: int((values > 0).sum())),
            n=("delta", "size"),
        )
        .round(5)
        .to_string()
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
