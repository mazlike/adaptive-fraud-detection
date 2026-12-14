"""Метрики потоковой оценки.

Основная метрика — PR-AUC (average precision), поскольку fraud prevalence равна
0.1-2%:
- accuracy малоинформативна: predict-all-legitimate даёт около 99%;
- ROC-AUC слишком оптимистична при severe imbalance;
- PR-AUC чувствительна к precision и recall положительного класса.

Rolling-window PR-AUC отслеживает degradation и recovery вокруг drift points.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve


def pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Площадь под Precision-Recall curve (average precision).

    Returns float('nan') if ``y_true`` contains a single class.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if y_true.size == 0 or len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def rolling_pr_auc(
    y_true: np.ndarray,
    y_score: np.ndarray,
    window: int,
    min_samples: int = 10,
) -> np.ndarray:
    """Rolling-window PR-AUC, одно значение на batch.

    For batch ``i`` the window covers batches ``max(0, i-window+1)..i``.
    Returns NaN where the window has fewer than ``min_samples`` or a single class.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n = y_true.shape[0]
    out = np.full(n, np.nan, dtype=float)
    for i in range(n):
        start = max(0, i - window + 1)
        yw = y_true[start : i + 1]
        sw = y_score[start : i + 1]
        if yw.size >= min_samples and len(np.unique(yw)) >= 2:
            out[i] = pr_auc(yw, sw)
    return out


def f1_at_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
) -> float:
    """F1 score при фиксированном decision threshold на P(fraud)."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if y_true.size == 0:
        return float("nan")
    y_pred = (y_score >= threshold).astype(np.int64)
    if len(np.unique(y_true)) < 2 or len(np.unique(y_pred)) < 2:
        return float("nan")
    return float(f1_score(y_true, y_pred, zero_division=0))


def best_f1_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    default: float = 0.5,
) -> float:
    """Выбирает threshold с максимальным F1 на прошлом validation window."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if y_true.size == 0 or len(np.unique(y_true)) < 2:
        return float(default)
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    if thresholds.size == 0:
        return float(default)
    f1 = 2.0 * precision[:-1] * recall[:-1] / np.maximum(
        precision[:-1] + recall[:-1], np.finfo(float).eps
    )
    return float(np.clip(thresholds[int(np.nanargmax(f1))], 0.0, 1.0))


def recall_at_budget(
    y_true: np.ndarray,
    y_score: np.ndarray,
    labels_spent: int | np.ndarray,
) -> float:
    """Recall, достижимый при фиксированном labeling budget.

    ``labels_spent`` is either an int (top-``labels_spent`` samples by score are
    labeled) or a boolean mask of labeled samples. Recall is the share of all
    fraud instances whose labels were acquired within the budget:

        recall = TP_labeled / total_fraud_in_batch.

    Returns 0.0 when there is no fraud in the batch.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    total_fraud = int((y_true == 1).sum())
    if total_fraud == 0:
        return 0.0
    if isinstance(labels_spent, int):
        n = min(max(labels_spent, 0), y_true.size)
        top = np.argsort(-y_score, kind="mergesort")[:n]
        labeled = np.zeros(y_true.size, dtype=bool)
        labeled[top] = True
    else:
        labeled = np.asarray(labels_spent, dtype=bool)
    tp_labeled = int(((y_true == 1) & labeled).sum())
    return tp_labeled / total_fraud


def recovery_time(
    pr_auc_series: list[float] | np.ndarray,
    drift_batch: int,
    level: float = 0.95,
) -> int | None:
    """Число batches до возврата PR-AUC к ``level`` pre-drift значения.

    The pre-drift reference is the mean PR-AUC over batches before ``drift_batch``.
    Returns the number of post-drift batches until the first batch where
    ``pr_auc >= level * pre_drift``, or None if never recovered.

    Отсчёт идёт от батча дрейфа, поэтому на сглаженной кривой порог может быть
    выполнен ещё до появления провала. Для потока v2 используется
    ``recovery_time_from_drop``.
    """
    series = np.asarray(pr_auc_series, dtype=float)
    pre = series[:drift_batch]
    pre = pre[~np.isnan(pre)]
    if pre.size == 0:
        return None
    reference = float(np.mean(pre))
    target = level * reference
    post = series[drift_batch:]
    for i, v in enumerate(post):
        if not np.isnan(v) and v >= target:
            return i
    return None


def recovery_time_from_drop(
    pr_auc_series: list[float] | np.ndarray,
    drift_batch: int,
    *,
    level: float = 0.95,
    pre_window: int = 8,
) -> tuple[int | None, bool]:
    """Recovery после зарегистрированного провала.

    Reference — медиана последних ``pre_window`` преддрейфовых значений:
    среднее по шумной batch-кривой сдвигается выбросами. Провал фиксируется
    первым post-drift batch ниже ``level * reference``, время считается от
    него: ``0`` означает восстановление к следующему батчу после провала, а не
    отсутствие провала. Возвращает ``(recovery, degraded)``; при
    ``degraded=False`` провала не было и recovery не определён.
    """
    series = np.asarray(pr_auc_series, dtype=float)
    pre = series[:drift_batch]
    pre = pre[~np.isnan(pre)]
    if pre.size == 0:
        return None, False
    reference = float(np.median(pre[-pre_window:]))
    if reference <= 0:
        return None, False
    target = level * reference
    post = series[drift_batch:]
    drop_index: int | None = None
    for index, value in enumerate(post):
        if not np.isnan(value) and value < target:
            drop_index = index
            break
    if drop_index is None:
        return None, False
    for offset, value in enumerate(post[drop_index:], start=1):
        if not np.isnan(value) and value >= target:
            return offset - 1, True
    return None, True


def detection_delay(
    detected_batches: list[int],
    ground_truth: list[int],
    tolerance: int = 0,
) -> list[float | None]:
    """Detection delay для каждой ground-truth drift point.

    Тревога в пределах ``tolerance`` до точки дрейфа тоже считается детекцией
    (delay 0): иначе она одновременно попадает в false-alarm tolerance и не
    попадает в detection. Returns None if no alarm follows.
    """
    delays: list[float | None] = []
    alarms = sorted(detected_batches)
    for gt in ground_truth:
        delay: float | None = None
        for a in alarms:
            if a >= gt - tolerance:
                delay = float(max(0, a - gt))
                break
        delays.append(delay)
    return delays


def false_alarm_count(
    alarms: list[int],
    ground_truth: list[int],
    tolerance: int = 0,
) -> int:
    """Число тревог до первого drift point вне tolerance.

    Повторные срабатывания после дрейфа ложными не считаются: для них есть
    ``retrigger_count``. Если точек дрейфа нет (реальные данные), ложными
    считаются все тревоги.
    """
    if not ground_truth:
        return len(alarms)
    first = min(ground_truth)
    return sum(1 for alarm in alarms if alarm < first - tolerance)


def retrigger_count(
    alarms: list[int],
    ground_truth: list[int],
    tolerance: int = 0,
) -> int:
    """Повторные тревоги после дрейфа, не совпавшие с drift point."""
    if not ground_truth:
        return 0
    first = min(ground_truth)
    return sum(
        1
        for alarm in alarms
        if alarm > first + tolerance
        and not any(abs(alarm - gt) <= tolerance for gt in ground_truth)
    )


def labels_spent_series(
    decisions: list[dict],
    batch_indices: list[int],
) -> list[int]:
    """Cumulative labels spent на batch из labeling decisions."""
    spent_by_batch: dict[int, int] = {}
    for d in decisions:
        spent_by_batch[d["batch_index"]] = d.get("labels_spent", 0)
    cumulative = 0
    out: list[int] = []
    for bi in batch_indices:
        cumulative += spent_by_batch.get(bi, 0)
        out.append(cumulative)
    return out
