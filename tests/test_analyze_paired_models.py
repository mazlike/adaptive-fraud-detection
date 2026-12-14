"""Тесты вспомогательных функций scripts/analyze_paired_models.py."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from analyze_paired_models import (  # noqa: E402
    bootstrap_mean_ci,
    budget_trend,
    detector_recovery,
    holm,
    paired_deltas,
    per_seed_means,
    phase_aligned_baseline,
    wilcoxon_p,
)


def test_holm_is_monotone_and_capped() -> None:
    adjusted = holm([0.01, 0.03, 0.04])

    assert adjusted == pytest.approx([0.03, 0.06, 0.06])
    assert all(value <= 1.0 for value in adjusted)


def test_wilcoxon_all_zero_deltas_returns_one() -> None:
    statistic, p_value = wilcoxon_p(np.zeros(5))

    assert statistic == 0.0
    assert p_value == 1.0


def test_paired_deltas_use_only_shared_seeds() -> None:
    seeds, deltas = paired_deltas({"a": 1.0, "b": 2.0}, {"b": 1.5, "c": 9.0})

    assert seeds == ["b"]
    assert deltas.tolist() == pytest.approx([0.5])


def test_per_seed_means_average_settings_within_seed() -> None:
    rows = [
        {
            "drift_type": "sudden",
            "variant": "adwin_al",
            "seed": "1",
            "budget_fraction": "0.01",
            "strategy": "random",
            "metric": "2.0",
        },
        {
            "drift_type": "sudden",
            "variant": "adwin_al",
            "seed": "1",
            "budget_fraction": "0.05",
            "strategy": "random",
            "metric": "4.0",
        },
        {
            "drift_type": "sudden",
            "variant": "adwin_al",
            "seed": "2",
            "budget_fraction": "0.01",
            "strategy": "random",
            "metric": "6.0",
        },
    ]

    means = per_seed_means(rows, "metric", drift_type="sudden", variant="adwin_al")

    assert means == pytest.approx({"1": 3.0, "2": 6.0})


def test_bootstrap_empty_input_returns_nan() -> None:
    low, high = bootstrap_mean_ci(np.array([]), n_resamples=10, rng=np.random.default_rng(0))

    assert np.isnan(low)
    assert np.isnan(high)


def test_phase_aligned_baseline_uses_phase_cutoffs() -> None:
    rows = [
        {
            "variant": "baseline",
            "drift_type": "sudden",
            "seed": "1",
            "batch_index": str(batch),
            "n_samples": "10",
            "n_fraud": "1",
            "pr_auc": "0.5" if batch < 12 else "0.1",
        }
        for batch in range(16)
    ]

    result = phase_aligned_baseline(rows, np.random.default_rng(0), 10)
    sudden = result[0]

    assert sudden["pre_pr_auc_mean"] == pytest.approx(0.5)
    assert sudden["post_pr_auc_mean"] == pytest.approx(0.1)
    assert sudden["drop_mean"] == pytest.approx(0.4)


def test_detector_recovery_counts_conditional_runs() -> None:
    rows = [
        {
            "variant": "adwin_al",
            "drift_type": "sudden",
            "recovery_time_batches": "[2]",
            "detection_delay_batches": "[1]",
            "false_alarm_count": "1",
        },
        {
            "variant": "adwin_al",
            "drift_type": "sudden",
            "recovery_time_batches": "[]",
            "detection_delay_batches": "[null]",
            "false_alarm_count": "3",
        },
    ]

    result = detector_recovery(rows, "test")[0]

    assert result["n_runs"] == 2
    assert result["recovery_runs"] == 1
    assert result["recovery_mean_batches"] == pytest.approx(2.0)
    assert result["detection_runs"] == 1
    assert result["false_alarm_mean"] == pytest.approx(2.0)


def test_budget_trend_delta_uses_rare_aware_minus_random() -> None:
    rows = [
        {
            "variant": "adwin_al",
            "drift_type": "sudden",
            "budget_fraction": "0.05",
            "strategy": "random",
            "recall_at_budget_overall": "0.1",
        },
        {
            "variant": "adwin_al",
            "drift_type": "sudden",
            "budget_fraction": "0.05",
            "strategy": "rare_aware",
            "recall_at_budget_overall": "0.4",
        },
    ]

    result = budget_trend(rows)

    row = next(item for item in result if item["budget_fraction"] == "0.05")
    assert row["delta_rare_aware_minus_random"] == pytest.approx(0.3)
