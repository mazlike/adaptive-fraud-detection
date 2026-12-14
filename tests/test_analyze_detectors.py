"""Тесты вспомогательных функций scripts/analyze_detectors.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from analyze_detectors import first_alarm, first_delay, paired_deltas, summarize  # noqa: E402


def _frame() -> pd.DataFrame:
    rows = [
        {
            "model": "logistic",
            "drift_type": "sudden",
            "variant": "al_only",
            "seed": 1,
            "alarm_batches": json.dumps([]),
            "detection_delay_batches": json.dumps([None]),
            "false_alarm_count": 0,
            "pr_auc_overall": 0.10,
            "recall_at_budget_overall": 0.20,
        },
        {
            "model": "logistic",
            "drift_type": "sudden",
            "variant": "adwin_al",
            "seed": 1,
            "alarm_batches": json.dumps([16, 21]),
            "detection_delay_batches": json.dumps([4.0]),
            "false_alarm_count": 1,
            "pr_auc_overall": 0.12,
            "recall_at_budget_overall": 0.23,
        },
        {
            "model": "logistic",
            "drift_type": "sudden",
            "variant": "adwin_al",
            "seed": 2,
            "alarm_batches": json.dumps([10]),
            "detection_delay_batches": json.dumps([None]),
            "false_alarm_count": 1,
            "pr_auc_overall": 0.08,
            "recall_at_budget_overall": 0.18,
        },
        {
            "model": "logistic",
            "drift_type": "sudden",
            "variant": "al_only",
            "seed": 2,
            "alarm_batches": json.dumps([]),
            "detection_delay_batches": json.dumps([None]),
            "false_alarm_count": 0,
            "pr_auc_overall": 0.09,
            "recall_at_budget_overall": 0.19,
        },
    ]
    return pd.DataFrame(rows)


def test_first_helpers_skip_none() -> None:
    assert first_alarm(json.dumps([None, 7, 9])) == 7
    assert first_alarm(json.dumps([])) is None
    assert first_delay(json.dumps([None, 3.0])) == 3.0
    assert first_delay(json.dumps([None])) is None


def test_summarize_counts_detected_and_delays() -> None:
    summary = summarize(_frame())
    adwin = summary[summary["variant"] == "adwin_al"].iloc[0]

    assert adwin["alarmed"] == 2
    assert adwin["detected"] == 1
    assert adwin["median_delay"] == pytest.approx(4.0)
    assert adwin["false_alarms"] == pytest.approx(1.0)


def test_paired_deltas_use_seed_wise_baseline() -> None:
    deltas = paired_deltas(_frame())
    pr_auc = deltas[deltas["metric"] == "PR-AUC"].sort_values("seed")

    assert pr_auc["delta"].tolist() == pytest.approx([0.02, -0.01])
