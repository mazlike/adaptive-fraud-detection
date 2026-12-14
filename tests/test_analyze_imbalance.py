"""Тесты вспомогательных функций scripts/analyze_imbalance.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from analyze_imbalance import paired_delta_rows, summary_rows  # noqa: E402


def _frame() -> pd.DataFrame:
    rows = []
    for seed, none_value, balanced_value in ((1, 0.10, 0.12), (2, 0.20, 0.19)):
        for class_weight, value in (("none", none_value), ("balanced", balanced_value)):
            rows.append(
                {
                    "drift_type": "sudden",
                    "seed": seed,
                    "class_weight": class_weight,
                    "pr_auc_overall": value,
                    "f1_overall": value,
                    "recall_at_budget_overall": value,
                    "status": "success",
                }
            )
    return pd.DataFrame(rows)


def test_summary_rows_computes_mean_and_std() -> None:
    summary = summary_rows(_frame())

    balanced = summary[(summary["class_weight"] == "balanced") & (summary["metric"] == "PR-AUC")].iloc[0]
    assert balanced["mean"] == pytest.approx(0.155)
    assert balanced["n"] == 2


def test_paired_delta_uses_seed_wise_baseline() -> None:
    deltas = paired_delta_rows(_frame())

    pr_auc = deltas[deltas["metric"] == "PR-AUC"].sort_values("seed")
    assert pr_auc["delta"].tolist() == pytest.approx([0.02, -0.01])
