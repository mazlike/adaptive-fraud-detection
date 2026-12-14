"""Тесты метрик drift-эксперимента."""

from __future__ import annotations

import numpy as np

from afd.metrics import (
    detection_delay,
    false_alarm_count,
    labels_spent_series,
    pr_auc,
    recall_at_budget,
    recovery_time,
    recovery_time_from_drop,
    retrigger_count,
    rolling_pr_auc,
)


def test_pr_auc_is_nan_for_single_class() -> None:
    assert np.isnan(pr_auc(np.zeros(10, dtype=int), np.linspace(0, 1, 10)))


def test_rolling_pr_auc_uses_trailing_window() -> None:
    y = np.array([0, 0, 1, 0, 1, 1, 0, 1])
    score = np.linspace(0.1, 0.9, 8)

    rolling = rolling_pr_auc(y, score, window=2, min_samples=2)

    assert np.isnan(rolling[0])
    assert not np.isnan(rolling[-1])
    assert len(rolling) == len(y)


def test_recall_at_budget_counts_labeled_fraud() -> None:
    y = np.array([0, 0, 1, 0, 1])
    score = np.array([0.1, 0.2, 0.9, 0.9, 0.3])

    assert recall_at_budget(y, score, 3) == 1.0
    assert recall_at_budget(y, score, 2) == 0.5
    assert recall_at_budget(y, score, np.array([False, False, True, False, False])) == 0.5


def test_recovery_time_counts_post_drift_batches() -> None:
    series = [1.0, 1.0, 1.0, 0.2, 0.5, 0.98]

    assert recovery_time(series, drift_batch=3, level=0.95) == 2
    assert recovery_time(series, drift_batch=3, level=1.5) is None


def test_detection_delay_takes_first_alarm_after_drift() -> None:
    assert detection_delay([4, 5, 9], [5, 8]) == [0.0, 1.0]
    assert detection_delay([4], [5]) == [None]


def test_detection_delay_counts_alarm_within_tolerance_as_detection() -> None:
    assert detection_delay([9], [10], tolerance=1) == [0.0]
    assert detection_delay([8], [10], tolerance=1) == [None]


def test_recovery_from_drop_needs_registered_degradation() -> None:
    series = [1.0, 1.0, 1.0, 0.2, 0.5, 0.98, 1.0]

    assert recovery_time_from_drop(series, drift_batch=3, level=0.95) == (2, True)
    assert recovery_time_from_drop([1.0, 1.0, 1.0, 1.0], drift_batch=2) == (None, False)
    assert recovery_time_from_drop([1.0, 1.0, 0.1, 0.2], drift_batch=2) == (None, True)


def test_recovery_from_drop_ignores_single_spike_in_reference() -> None:
    series = [0.1, 0.1, 5.0, 0.1, 0.1, 0.1, 0.01, 0.01]

    time, degraded = recovery_time_from_drop(series, drift_batch=6, pre_window=4)

    assert degraded is True
    assert time is None


def test_false_alarm_count_excludes_post_drift_retriggers() -> None:
    assert false_alarm_count([2, 10, 12, 20], [10], tolerance=0) == 1
    assert false_alarm_count([10, 20, 30], [10], tolerance=1) == 0
    assert false_alarm_count([4, 5], [], tolerance=0) == 2


def test_retrigger_count_counts_repeated_alarms_after_drift() -> None:
    assert retrigger_count([10, 12, 20], [10], tolerance=0) == 2
    assert retrigger_count([10, 11, 12], [10], tolerance=1) == 1
    assert retrigger_count([10, 20], [10, 20], tolerance=0) == 0


def test_labels_spent_series_is_cumulative() -> None:
    decisions = [
        {"batch_index": 0, "labels_spent": 5},
        {"batch_index": 1, "labels_spent": 3},
    ]

    assert labels_spent_series(decisions, [0, 1, 2]) == [5, 8, 8]
