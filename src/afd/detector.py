"""Drift detection с ADWIN и Page-Hinkley (river) и retraining по сигналу drift.

- Детектор получает per-sample signal: model error (0/1) или model score.
- При alarm модель переобучается на последних `retrain_window` samples.
- Параметры: retrain window, warm-up batches до активации и cooldown batches
  после alarm.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from river.drift import ADWIN, PageHinkley


@dataclass
class Alarm:
    """Alarm drift, выданный detector."""

    batch_index: int
    sample_index: int
    signal_value: float


class ADWINDetector:
    """Тонкий wrapper над river.drift.ADWIN.

    Получает per-sample error или score и выдаёт alarm при изменении среднего
    значения signal.
    """

    def __init__(
        self,
        delta: float = 0.002,
        clock: int = 32,
        input_signal: Literal["error", "score"] = "error",
    ) -> None:
        self.delta = delta
        self.clock = clock
        self.input_signal = input_signal
        self._adwin = ADWIN(delta=delta, clock=clock)
        self.alarms: list[Alarm] = []
        self.armed = False
        self._last_alarm_batch: int | None = None

    def arm(self) -> None:
        """Разрешает alarms после warm-up detector."""
        self.armed = True

    def update(self, value: float, batch_index: int, sample_index: int) -> bool:
        """Передаёт один sample и возвращает True при alarm."""
        if self.input_signal == "error" and value not in (0.0, 1.0):
            raise ValueError("error signal values must be exactly 0.0 or 1.0")
        self._adwin.update(float(value))
        if not self.armed or not self._adwin.drift_detected:
            return False
        if self._last_alarm_batch == batch_index:
            return False
        self._last_alarm_batch = batch_index
        self.alarms.append(
            Alarm(
                batch_index=batch_index,
                sample_index=sample_index,
                signal_value=float(value),
            )
        )
        return True


class PageHinkleyDetector:
    """Тонкий wrapper над river.drift.PageHinkley.

    Page-Hinkley накапливает отклонение signal от среднего и выдаёт alarm при
    превышении threshold. Поддерживает error и score signal.
    """

    def __init__(
        self,
        min_instances: int = 30,
        delta: float = 0.005,
        threshold: float = 50.0,
        alpha: float = 0.9999,
        mode: Literal["up", "down", "both"] = "both",
        input_signal: Literal["error", "score"] = "error",
    ) -> None:
        self.min_instances = min_instances
        self.delta = delta
        self.threshold = threshold
        self.alpha = alpha
        self.mode = mode
        self.input_signal = input_signal
        self._detector = PageHinkley(
            min_instances=min_instances,
            delta=delta,
            threshold=threshold,
            alpha=alpha,
            mode=mode,
        )
        self.alarms: list[Alarm] = []
        self.armed = False
        self._last_alarm_batch: int | None = None

    def arm(self) -> None:
        """Разрешает alarms после warm-up detector."""
        self.armed = True

    def update(self, value: float, batch_index: int, sample_index: int) -> bool:
        """Передаёт один sample и возвращает True при alarm."""
        if self.input_signal == "error" and value not in (0.0, 1.0):
            raise ValueError("error signal values must be exactly 0.0 or 1.0")
        self._detector.update(float(value))
        if not self.armed or not self._detector.drift_detected:
            return False
        if self._last_alarm_batch == batch_index:
            return False
        self._last_alarm_batch = batch_index
        self.alarms.append(
            Alarm(
                batch_index=batch_index,
                sample_index=sample_index,
                signal_value=float(value),
            )
        )
        return True


DriftDetector = ADWINDetector | PageHinkleyDetector


def build_detector(config: dict[str, Any]) -> DriftDetector:
    """Создаёт детектор по секции ``detector`` из конфига."""
    kind = str(config.get("type", "adwin"))
    input_signal = str(config.get("input_signal", "error"))
    if kind == "adwin":
        return ADWINDetector(
            delta=float(config.get("delta", 0.002)),
            clock=int(config.get("clock", 32)),
            input_signal=input_signal,
        )
    if kind in {"page_hinkley", "page-hinkley", "ph"}:
        page_hinkley = dict(config.get("page_hinkley", {}))
        return PageHinkleyDetector(
            min_instances=int(page_hinkley.get("min_instances", config.get("min_instances", 30))),
            delta=float(page_hinkley.get("delta", config.get("delta", 0.005))),
            threshold=float(page_hinkley.get("threshold", config.get("threshold", 50.0))),
            alpha=float(page_hinkley.get("alpha", config.get("alpha", 0.9999))),
            mode=str(page_hinkley.get("mode", config.get("mode", "both"))),
            input_signal=str(page_hinkley.get("input_signal", input_signal)),
        )
    raise ValueError(f"Unsupported detector type: {kind!r}")


class DriftRetrainer:
    """Управляет drift-triggered retraining с warm-up и cooldown."""

    def __init__(
        self,
        detector: DriftDetector,
        retrain_window: int = 5_000,
        cooldown_batches: int = 5,
        warmup_batches: int = 10,
    ) -> None:
        self.detector = detector
        self.retrain_window = retrain_window
        self.cooldown_batches = cooldown_batches
        self.warmup_batches = warmup_batches
        self._cooldown_counter = 0
        self.retrain_batches: list[int] = []

    def should_retrain(self, batch_index: int) -> bool:
        """True, если retrain разрешён после warm-up и вне cooldown."""
        if batch_index < self.warmup_batches:
            return False
        self.detector.arm()
        if self._cooldown_counter > 0:
            self._cooldown_counter -= 1
            return False
        if not self.detector.alarms:
            return False
        latest = self.detector.alarms[-1]
        if latest.batch_index != batch_index:
            return False
        self.retrain_batches.append(batch_index)
        self._cooldown_counter = self.cooldown_batches
        return True
