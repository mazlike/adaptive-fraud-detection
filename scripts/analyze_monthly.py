"""Сводит real-data batch metrics по наблюдаемому порядку месяцев."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    results = Path(args.results)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    raw = pd.read_csv(args.data, usecols=[cfg["dataset"]["time_column"]])
    batch_size = int(cfg["simulator"]["batch_size"])
    month_by_batch = (
        raw.groupby(raw.index // batch_size)[cfg["dataset"]["time_column"]]
        .agg(lambda values: int(values.mode().iloc[0]))
        .rename("month")
    )
    batch = pd.read_csv(results / "sweep_batch_metrics.csv")
    batch = batch.join(month_by_batch, on="batch_index")
    evaluation = batch[batch["batch_index"] >= int(cfg["simulator"]["warmup_batches"])]
    monthly = (
        evaluation.groupby(
            ["month", "budget_fraction", "strategy", "variant"], dropna=False
        )
        .agg(
            pr_auc_mean=("pr_auc", "mean"),
            pr_auc_std=("pr_auc", "std"),
            rolling_pr_auc_mean=("pr_auc_rolling", "mean"),
            labels_mean=("labels_acquired", "mean"),
            n_batches=("batch_index", "count"),
        )
        .reset_index()
        .sort_values(["month", "budget_fraction", "strategy", "variant"])
    )
    monthly.to_csv(results / "monthly_metrics.csv", index=False)
    print(f"saved monthly metrics to {results / 'monthly_metrics.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
