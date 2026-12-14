"""Тесты вспомогательных функций scripts/analyze_paired_models.py."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from analyze_paired_models import (  # noqa: E402
    bootstrap_mean_ci,
    holm,
    paired_deltas,
    per_seed_means,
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
