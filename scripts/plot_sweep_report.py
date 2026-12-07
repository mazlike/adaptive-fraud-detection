"""Создаёт figures публикационного качества из factorial sweep."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot factorial sweep report")
    parser.add_argument("--results", required=True)
    args = parser.parse_args()
    results = Path(args.results)
    frame = pd.read_csv(results / "sweep_metrics.csv")
    frame["label"] = frame["strategy"] + " / " + frame["variant"]
    frame["recovery_time_numeric"] = frame["recovery_time_batches"].map(
        lambda value: (
            json.loads(value)[0]
            if isinstance(value, str) and json.loads(value) and json.loads(value)[0] is not None
            else float("nan")
        )
    )
    summary = (
        frame.groupby(["drift_type", "budget_fraction", "strategy", "variant"], as_index=False)
        .agg(
            pr_auc_mean=("pr_auc_overall", "mean"),
            pr_auc_std=("pr_auc_overall", "std"),
            recall_mean=("recall_at_budget_overall", "mean"),
            recall_std=("recall_at_budget_overall", "std"),
            labels_mean=("labels_spent_total", "mean"),
            recovery_mean=("recovery_time_numeric", "mean"),
        )
    )

    for drift_type in sorted(summary["drift_type"].unique()):
        subset = summary[summary["drift_type"] == drift_type]
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
        for (strategy, variant), group in subset.groupby(["strategy", "variant"]):
            group = group.sort_values("budget_fraction")
            label = f"{strategy} / {variant}"
            axes[0].errorbar(
                group["budget_fraction"] * 100,
                group["pr_auc_mean"],
                yerr=group["pr_auc_std"].fillna(0),
                marker="o",
                capsize=3,
                label=label,
            )
            axes[1].errorbar(
                group["budget_fraction"] * 100,
                group["recall_mean"],
                yerr=group["recall_std"].fillna(0),
                marker="o",
                capsize=3,
                label=label,
            )
        axes[0].set_title(f"{drift_type.capitalize()} drift: PR-AUC")
        axes[1].set_title(f"{drift_type.capitalize()} drift: recall at labeling budget")
        for axis in axes:
            axis.set_xlabel("Labeling budget (%)")
            axis.grid(alpha=0.25)
        axes[0].set_ylabel("Overall PR-AUC")
        axes[1].set_ylabel("Recall")
        axes[0].legend(fontsize=7, ncol=2)
        fig.savefig(results / f"{drift_type}_quality_budget.png", dpi=180)
        plt.close(fig)

    batch = pd.read_csv(results / "sweep_batch_metrics.csv")
    selected = batch[
        (batch["budget_fraction"] == 0.05)
        & (batch["strategy"].isin(["random", "uncertainty", "rare_aware"]))
        & (batch["variant"].isin(["baseline", "adwin_al"]))
    ]
    grouped = (
        selected.groupby(["drift_type", "variant", "batch_index"], as_index=False)
        .agg(pr_auc=("pr_auc_rolling", "mean"))
    )
    drift_types = sorted(grouped["drift_type"].unique())
    fig, axes = plt.subplots(
        1, len(drift_types), figsize=(7 * len(drift_types), 5), squeeze=False,
        constrained_layout=True,
    )
    for axis, drift_type in zip(axes[0], drift_types):
        subset = grouped[grouped["drift_type"] == drift_type]
        for variant, group in subset.groupby("variant"):
            group = group.groupby("batch_index", as_index=False)["pr_auc"].mean()
            axis.plot(group["batch_index"], group["pr_auc"], marker="o", label=variant)
        axis.set_title(f"{drift_type.capitalize()} drift: temporal quality")
        axis.set_xlabel("Batch")
        axis.set_ylabel("Mean rolling PR-AUC")
        axis.grid(alpha=0.25)
        axis.legend()
    fig.savefig(results / "temporal_quality_budget_5pct.png", dpi=180)
    plt.close(fig)
    print(f"saved figures to {results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
