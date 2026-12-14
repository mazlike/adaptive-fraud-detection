"""Prequential (test-then-train) simulator потока.

КРИТИЧЕСКИЙ invariant: evaluation использует TRUE labels всех samples batch,
а обновление parameters — только labels, acquired в рамках labeling budget.
Future information не попадает в features, thresholds или weights.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from afd.active_learning import LabelingBudget, select_samples
from afd.detector import DriftRetrainer
from afd.metrics import f1_at_threshold, pr_auc, recall_at_budget


@dataclass
class BatchResult:
    """Метрики, записанные для одного mini-batch."""

    batch_index: int
    n_samples: int
    n_fraud: int
    labels_acquired: int
    labels_cumulative: int
    y_true: np.ndarray = field(repr=False)
    y_score: np.ndarray = field(repr=False)
    labeled_mask: np.ndarray = field(repr=False)
    pr_auc: float = float("nan")
    f1: float = float("nan")
    recall: float = float("nan")


@dataclass(frozen=True)
class BatchContext:
    """Read-only inputs и predictions одного batch потока."""

    batch_index: int
    start: int
    X: object
    y: np.ndarray
    y_score: np.ndarray
    labeled_mask: np.ndarray
    labels_acquired: int


@dataclass
class StreamState:
    """Mutable lifecycle state, общий для batch phases."""

    labels_spent_total: int = 0
    warmup_labels_total: int = 0
    results: list[BatchResult] = field(default_factory=list)
    drift_alarms: list = field(default_factory=list)
    retrain_batches: list[int] = field(default_factory=list)


LabelSelector = Callable[
    [np.ndarray, int, dict],
    np.ndarray,
]


class StreamSimulator:
    """Обрабатывает поток mini-batches: predict -> metrics -> update.

    Parameters
    ----------
    model:
        Object with ``fit``/``predict_proba`` and optionally ``partial_fit``.
    batch_size:
        Samples per mini-batch.
    warmup_batches:
        Batches used for initial training (all labels available). They are
        recorded for traceability but excluded from evaluation metrics.
    budget_fraction:
        Max fraction of each batch sent for labeling.
    total_budget:
        Optional hard cap on total labels across the whole stream.
    select_labels:
        Callable ``(probabilities, n_to_select, context) -> indices`` selecting
        which samples to label within a batch.
    strategy_context:
        Extra config passed to the label selector (strategy name, shares, etc.).
    seed:
        RNG seed for tie-breaking / random strategy.
    adaptation_enabled:
        Whether acquired post-warm-up labels may update the model. Set to
        ``False`` for the static no-adaptation baseline.
    update_window_samples:
        When set, every post-warm-up update refits on the most recent N
        acquired labels instead of the current batch only.
    """

    def __init__(
        self,
        model: object,
        batch_size: int,
        warmup_batches: int,
        budget_fraction: float,
        total_budget: int | None = None,
        select_labels: LabelSelector | None = None,
        strategy_context: dict | None = None,
        seed: int = 42,
        adaptation_enabled: bool = True,
        drift_retrainer: DriftRetrainer | None = None,
        update_window_samples: int | None = None,
    ) -> None:
        self.model = model
        self.batch_size = batch_size
        self.warmup_batches = warmup_batches
        self.budget_fraction = budget_fraction
        self.total_budget = total_budget
        self.select_labels = select_labels
        self.strategy_context = strategy_context or {}
        self.seed = seed
        self.adaptation_enabled = adaptation_enabled
        self.drift_retrainer = drift_retrainer
        self.update_window_samples = update_window_samples
        self.drift_alarms = []
        self.retrain_batches: list[int] = []
        self.rng = np.random.default_rng(seed)
        self.labels_spent_total = 0
        self.warmup_labels_total = 0
        self.results: list[BatchResult] = []
        self._budget = None

    # ------------------------------------------------------------------ #
    # Учёт labeling budget
    # ------------------------------------------------------------------ #
    def _ensure_budget(self) -> LabelingBudget:
        if self._budget is None:
            self._budget = LabelingBudget(self.budget_fraction, self.total_budget)
        return self._budget

    def labels_allowed(self, n_in_batch: int) -> int:
        """Максимум labels для batch без превышения total cap."""
        return self._ensure_budget().allowance(n_in_batch)

    def _default_select_labels(
        self,
        probabilities: np.ndarray,
        n_to_select: int,
        context: dict,
    ) -> np.ndarray:
        """Default active-learning selector из ``strategy_context``."""
        strategy = context.get("strategy", "uncertainty")
        rare = context.get("rare_aware", {})
        fraud_score_share = float(rare.get("fraud_score_share", context.get("fraud_score_share", 0.5)))
        exploration_share = float(rare.get("exploration_share", context.get("exploration_share", 0.5)))
        uncertainty_measure = context.get("uncertainty_measure", "margin")
        return select_samples(
            scores=probabilities,
            probabilities=probabilities,
            n_to_select=n_to_select,
            strategy=strategy,
            fraud_score_share=fraud_score_share,
            exploration_share=exploration_share,
            uncertainty_measure=uncertainty_measure,
            rng=self.rng,
        )

    # ------------------------------------------------------------------ #
    # Основной цикл
    # ------------------------------------------------------------------ #
    def run(self, X: pd.DataFrame, y: pd.Series) -> list[BatchResult]:
        """Выполняет prequential evaluation всего потока.

        For each batch after warmup:
          1. predict P(fraud) for all samples,
          2. record metrics on TRUE labels of all samples,
          3. select labels within budget,
          4. update model on labeled samples only.
        """
        X_arr = X
        y_arr = np.asarray(y).astype(np.int64).reshape(-1)
        n = y_arr.shape[0]
        n_batches = int(np.ceil(n / self.batch_size))

        state = StreamState()
        self.results = state.results
        self.labels_spent_total = state.labels_spent_total
        self.warmup_labels_total = state.warmup_labels_total
        self._budget = None
        self.drift_alarms = state.drift_alarms
        self.retrain_batches = state.retrain_batches

        warmup_X_parts: list[np.ndarray] = []
        warmup_y_parts: list[np.ndarray] = []
        labeled_X_parts: list[np.ndarray] = []
        labeled_y_parts: list[np.ndarray] = []

        for bi in range(n_batches):
            start = bi * self.batch_size
            end = min(start + self.batch_size, n)
            Xb = X_arr.iloc[start:end] if isinstance(X_arr, pd.DataFrame) else X_arr[start:end]
            yb = y_arr[start:end]

            if bi < self.warmup_batches:
                context = self._process_warmup_batch(bi, start, Xb, yb, warmup_X_parts, warmup_y_parts, state)
            else:
                context = self._process_evaluation_batch(bi, start, Xb, yb, state, labeled_X_parts, labeled_y_parts)

            if bi < self.warmup_batches:
                # Warm-up labels инициализируют model, но не входят в evaluation.
                pr = float("nan")
                f1 = float("nan")
                rec = float("nan")
            else:
                pr = pr_auc(context.y, context.y_score)
                f1 = f1_at_threshold(
                    context.y,
                    context.y_score,
                    threshold=self.strategy_context.get("f1_threshold", 0.5),
                )
                rec = recall_at_budget(context.y, context.y_score, context.labeled_mask)

            self.results.append(
                BatchResult(
                    batch_index=bi,
                    n_samples=int(context.y.shape[0]),
                    n_fraud=int((context.y == 1).sum()),
                    labels_acquired=context.labels_acquired,
                    labels_cumulative=int(state.labels_spent_total),
                    y_true=context.y,
                    y_score=context.y_score,
                    labeled_mask=context.labeled_mask,
                    pr_auc=pr,
                    f1=f1,
                    recall=rec,
                )
            )

        return self.results

    def _process_warmup_batch(
        self,
        batch_index: int,
        start: int,
        Xb: object,
        yb: np.ndarray,
        warmup_X_parts: list[np.ndarray],
        warmup_y_parts: list[np.ndarray],
        state: StreamState,
    ) -> BatchContext:
        X_arr = Xb if isinstance(Xb, np.ndarray) else Xb.to_numpy(dtype=float)
        warmup_X_parts.append(X_arr)
        warmup_y_parts.append(yb)
        self.model.fit(np.concatenate(warmup_X_parts), np.concatenate(warmup_y_parts))
        y_score = self.model.predict_proba(Xb)
        labeled_mask = np.ones(yb.shape[0], dtype=bool)
        labels_acquired = int(yb.shape[0])
        state.warmup_labels_total += labels_acquired
        self.warmup_labels_total = state.warmup_labels_total
        return BatchContext(batch_index, start, Xb, yb, np.asarray(y_score), labeled_mask, labels_acquired)

    def _process_evaluation_batch(
        self,
        batch_index: int,
        start: int,
        Xb: object,
        yb: np.ndarray,
        state: StreamState,
        labeled_X_parts: list[np.ndarray],
        labeled_y_parts: list[np.ndarray],
    ) -> BatchContext:
        y_score = np.asarray(self.model.predict_proba(Xb))
        labeled_mask = np.zeros(yb.shape[0], dtype=bool)
        idx = self._acquire_labels(y_score, yb.shape[0], labeled_mask, state)
        self._update_detector(batch_index, start, yb, y_score, idx, state)
        retrain = self._should_retrain(batch_index, state)
        self._update_model(Xb, yb, idx, retrain, labeled_X_parts, labeled_y_parts)
        return BatchContext(batch_index, start, Xb, yb, y_score, labeled_mask, int(idx.size))

    def _acquire_labels(
        self,
        y_score: np.ndarray,
        n_samples: int,
        labeled_mask: np.ndarray,
        state: StreamState,
    ) -> np.ndarray:
        n_allowed = self.labels_allowed(n_samples)
        if n_allowed <= 0:
            return np.array([], dtype=int)
        ctx = dict(self.strategy_context)
        selector = self.select_labels or self._default_select_labels
        idx = np.asarray(selector(y_score, n_allowed, ctx), dtype=int)
        idx = np.unique(idx[(idx >= 0) & (idx < n_samples)])
        labeled_mask[idx] = True
        state.labels_spent_total += int(idx.size)
        self.labels_spent_total = state.labels_spent_total
        self._ensure_budget().spend(int(idx.size))
        return idx

    def _update_detector(
        self,
        batch_index: int,
        start: int,
        yb: np.ndarray,
        y_score: np.ndarray,
        idx: np.ndarray,
        state: StreamState,
    ) -> None:
        if self.drift_retrainer is None:
            return
        detector = self.drift_retrainer.detector
        if batch_index >= self.drift_retrainer.warmup_batches:
            detector.arm()
        if detector.input_signal == "score":
            values = enumerate(y_score)
        else:
            threshold = float(self.strategy_context.get("f1_threshold", 0.5))
            values = ((offset, float(int((y_score[offset] >= threshold) != yb[offset]))) for offset in idx)
        for offset, value in values:
            detector.update(float(value), batch_index, start + int(offset))
        state.drift_alarms[:] = detector.alarms
        self.drift_alarms = state.drift_alarms

    def _should_retrain(self, batch_index: int, state: StreamState) -> bool:
        if self.drift_retrainer is None:
            return False
        retrain = self.drift_retrainer.should_retrain(batch_index)
        state.retrain_batches[:] = self.drift_retrainer.retrain_batches
        self.retrain_batches = state.retrain_batches
        return retrain

    def _update_model(
        self,
        Xb: object,
        yb: np.ndarray,
        idx: np.ndarray,
        retrain: bool,
        labeled_X_parts: list[np.ndarray],
        labeled_y_parts: list[np.ndarray],
    ) -> None:
        if idx.size == 0:
            return
        Xl = Xb.iloc[idx] if isinstance(Xb, pd.DataFrame) else Xb[idx]
        yl = yb[idx]
        Xl_arr = Xl.to_numpy(dtype=float) if isinstance(Xl, pd.DataFrame) else np.asarray(Xl)
        labeled_X_parts.append(Xl_arr)
        labeled_y_parts.append(yl)
        if not self.adaptation_enabled:
            return
        if retrain:
            X_recent = np.concatenate(labeled_X_parts)[-self.drift_retrainer.retrain_window :]
            y_recent = np.concatenate(labeled_y_parts)[-self.drift_retrainer.retrain_window :]
            self.model.partial_fit(X_recent, y_recent)
        elif self.update_window_samples is not None:
            X_recent = np.concatenate(labeled_X_parts)[-self.update_window_samples :]
            y_recent = np.concatenate(labeled_y_parts)[-self.update_window_samples :]
            if hasattr(self.model, "partial_fit"):
                self.model.partial_fit(X_recent, y_recent)
            else:
                self.model.fit(X_recent, y_recent)
        elif hasattr(self.model, "partial_fit"):
            self.model.partial_fit(Xl, yl)
        else:
            self.model.fit(Xl, yl)

    # ------------------------------------------------------------------ #
    # Вспомогательные методы
    # ------------------------------------------------------------------ #
    def results_frame(self) -> pd.DataFrame:
        """Возвращает recorded metrics как DataFrame, одну строку на batch."""
        rows = []
        for r in self.results:
            rows.append(
                {
                    "batch_index": r.batch_index,
                    "n_samples": r.n_samples,
                    "n_fraud": r.n_fraud,
                    "labels_acquired": r.labels_acquired,
                    "labels_cumulative": r.labels_cumulative,
                    "pr_auc": r.pr_auc,
                    "f1": r.f1,
                    "recall": r.recall,
                }
            )
        return pd.DataFrame(rows)

    def overall_metrics(self) -> dict[str, float]:
        """Агрегирует metrics по всем evaluated batches."""
        if not self.results:
            return {}
        evaluated = self.results[self.warmup_batches :]
        if not evaluated:
            return {}
        y_true = np.concatenate([r.y_true for r in evaluated])
        y_score = np.concatenate([r.y_score for r in evaluated])
        labeled = np.concatenate([r.labeled_mask for r in evaluated])
        return {
            "pr_auc_overall": pr_auc(y_true, y_score),
            "f1_overall": f1_at_threshold(
                y_true,
                y_score,
                threshold=float(self.strategy_context.get("f1_threshold", 0.5)),
            ),
            "recall_at_budget_overall": recall_at_budget(y_true, y_score, labeled),
            "labels_spent_total": float(self.labels_spent_total),
            "n_batches_evaluated": float(len(evaluated)),
        }
