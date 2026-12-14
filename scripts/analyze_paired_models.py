"""Парное сравнение моделей и стратегий по seed с Holm-коррекцией.

Скрипт воспроизводит таблицы раздела 16 отчёта:
- HistGBDT против Logistic по совпадающим drift/budget/strategy/variant/seed;
- варианты адаптации (`al_only`, `recent_only`, `adwin_al`, `ph_al`)
  против baseline и `al_only`, плюс абляция окна;
- uncertainty против random (H3) и rare_aware против uncertainty (H4)
  внутри adwin_al по бюджетам;
- phase-aligned падение baseline, detector/recovery и рост H5 по бюджетам;
- контроль prevalence: дрейф доли fraud против постоянной доли;
- тест тренда H5 (Page's L) и recovery с цензурированием (Kaplan-Meier).

Все сравнения парные по seed. Для средних разниц считаются bootstrap
95% confidence intervals, p-value — two-sided Wilcoxon signed-rank.
Holm-коррекция применяется внутри заранее зафиксированных семейств тестов:
семейство задаётся сравнением (гипотезой), а не размером таблицы.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import norm, rankdata, wilcoxon

METRICS = ("pr_auc_overall", "recall_at_budget_overall")
DRIFTS = ("sudden", "gradual")
BUDGETS = ("0.01", "0.05", "0.1")
VARIANTS = ("baseline", "adwin", "al_only", "recent_only", "adwin_al", "ph_al")
H2_PAIRS = (
    ("al_only", "baseline"),
    ("adwin_al", "baseline"),
    ("ph_al", "baseline"),
    ("adwin_al", "al_only"),
    ("ph_al", "al_only"),
)
ABLATION_PAIRS = (
    ("recent_only", "al_only"),
    ("adwin_al", "recent_only"),
    ("ph_al", "recent_only"),
)
RECOVERY_VARIANTS = ("al_only", "recent_only", "adwin_al", "ph_al")
RECOVERY_HORIZON_BATCHES = 12


def load_metrics(path: Path) -> list[dict[str, str]]:
    """Читает sweep_metrics.csv и оставляет успешные запуски."""
    with (path / "sweep_metrics.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return [row for row in rows if row.get("status", "success") == "success"]


def per_seed_means(
    rows: list[dict[str, str]],
    metric: str,
    *,
    drift_type: str,
    variant: str,
    budget_fraction: str | None = None,
    strategy: str | None = None,
) -> dict[str, float]:
    """Среднее метрики на seed после усреднения настроек внутри seed."""
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row["drift_type"] != drift_type or row["variant"] != variant:
            continue
        if budget_fraction is not None and row["budget_fraction"] != budget_fraction:
            continue
        if strategy is not None and row["strategy"] != strategy:
            continue
        grouped[row["seed"]].append(float(row[metric]))
    return {seed: float(np.mean(values)) for seed, values in grouped.items()}


def paired_deltas(left: dict[str, float], right: dict[str, float]) -> tuple[list[str], np.ndarray]:
    """Разницы left - right по общим seeds."""
    seeds = sorted(set(left) & set(right))
    return seeds, np.array([left[seed] - right[seed] for seed in seeds], dtype=float)


def bootstrap_mean_ci(values: np.ndarray, *, n_resamples: int, rng: np.random.Generator) -> tuple[float, float]:
    """Percentile bootstrap 95% CI для среднего."""
    if values.size == 0:
        return float("nan"), float("nan")
    samples = rng.choice(values, size=(n_resamples, values.size), replace=True)
    low, high = np.quantile(samples.mean(axis=1), [0.025, 0.975])
    return float(low), float(high)


def wilcoxon_p(values: np.ndarray) -> tuple[float, float]:
    """Возвращает (statistic, p-value); все нулевые разницы дают p=1."""
    if values.size < 2 or np.all(values == 0):
        return 0.0, 1.0
    result = wilcoxon(values, zero_method="wilcox")
    return float(result.statistic), float(result.pvalue)


def holm(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni без предположений о зависимостях тестов."""
    count = len(p_values)
    order = sorted(range(count), key=lambda index: p_values[index])
    adjusted = [1.0] * count
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (count - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def build_row(
    *,
    comparison: str,
    metric: str,
    drift_type: str,
    variant: str,
    budget_fraction: str,
    left_name: str,
    right_name: str,
    seeds: list[str],
    deltas: np.ndarray,
    rng: np.random.Generator,
    n_resamples: int,
) -> dict[str, object]:
    low, high = bootstrap_mean_ci(deltas, n_resamples=n_resamples, rng=rng)
    statistic, p_value = wilcoxon_p(deltas)
    return {
        "comparison": comparison,
        "metric": metric,
        "drift_type": drift_type,
        "variant": variant,
        "budget_fraction": budget_fraction,
        "left": left_name,
        "right": right_name,
        "n_seeds": len(seeds),
        "mean_delta": float(deltas.mean()),
        "sd_delta": float(deltas.std(ddof=1)) if deltas.size > 1 else 0.0,
        "bootstrap_ci_low": low,
        "bootstrap_ci_high": high,
        "wilcoxon_statistic": statistic,
        "p_value": p_value,
    }


def add_holm_by(rows: list[dict[str, object]], key) -> None:
    """Дописывает Holm-коррекцию внутри семейств, заданных ``key``."""
    groups: dict[object, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    for block in groups.values():
        adjusted = holm([float(row["p_value"]) for row in block])
        for row, value in zip(block, adjusted):
            row["p_holm"] = value


def write_csv(path: Path, rows: list[dict[str, object]], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def model_comparison(
    logistic: list[dict[str, str]],
    histgbdt: list[dict[str, str]],
    rng: np.random.Generator,
    n_resamples: int,
    *,
    budgets: tuple[str, ...] = ("all",),
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for metric in METRICS:
        for drift_type in DRIFTS:
            for variant in VARIANTS:
                for budget in budgets:
                    left = per_seed_means(
                        histgbdt,
                        metric,
                        drift_type=drift_type,
                        variant=variant,
                        budget_fraction=None if budget == "all" else budget,
                    )
                    right = per_seed_means(
                        logistic,
                        metric,
                        drift_type=drift_type,
                        variant=variant,
                        budget_fraction=None if budget == "all" else budget,
                    )
                    seeds, deltas = paired_deltas(left, right)
                    if not seeds:
                        continue
                    rows.append(
                        build_row(
                            comparison="histgbdt_vs_logistic",
                            metric=metric,
                            drift_type=drift_type,
                            variant=variant,
                            budget_fraction=budget,
                            left_name="histgbdt",
                            right_name="logistic",
                            seeds=seeds,
                            deltas=deltas,
                            rng=rng,
                            n_resamples=n_resamples,
                        )
                    )
    add_holm_by(rows, key=lambda row: (row["comparison"], row["budget_fraction"]))
    for row in rows:
        row["mean_delta_histgbdt_minus_logistic"] = row["mean_delta"]
    return rows


def adaptation_comparison(
    histgbdt: list[dict[str, str]],
    rng: np.random.Generator,
    n_resamples: int,
    *,
    by_budget: bool = False,
    suffix: str = "",
) -> list[dict[str, object]]:
    """H2: варианты адаптации против baseline и против AL без детектора.

    Сравнение с `al_only` — это контроль с тем же бюджетом меток: только оно
    показывает, добавляет ли детектор что-то к активному обучению.

    ``by_budget`` считает семейства отдельно по бюджетам. При бюджете 1% окно
    300 больше всех доступных меток (180 на потоке 20 000 строк), поэтому
    модели `al_only`, `recent_only`, `adwin_al` и `ph_al` совпадают по
    построению, и их контрасты не должны разбавлять основное семейство.
    ``suffix`` отличает семейство постдрейфовой фазы от семейства по всему
    потоку, чтобы Holm считался внутри них раздельно.
    """
    rows: list[dict[str, object]] = []
    families = (
        ("H2", H2_PAIRS),
        ("window_ablation", ABLATION_PAIRS),
    )
    budgets: tuple[str | None, ...] = BUDGETS if by_budget else (None,)
    for comparison, pairs in families:
        for budget in budgets:
            for metric in METRICS:
                for drift_type in DRIFTS:
                    for left_name, right_name in pairs:
                        left = per_seed_means(
                            histgbdt,
                            metric,
                            drift_type=drift_type,
                            variant=left_name,
                            budget_fraction=budget,
                        )
                        right = per_seed_means(
                            histgbdt,
                            metric,
                            drift_type=drift_type,
                            variant=right_name,
                            budget_fraction=budget,
                        )
                        seeds, deltas = paired_deltas(left, right)
                        if not seeds:
                            continue
                        rows.append(
                            build_row(
                                comparison=f"{comparison}{suffix}",
                                metric=metric,
                                drift_type=drift_type,
                                variant=left_name,
                                budget_fraction=budget or "all",
                                left_name=left_name,
                                right_name=right_name,
                                seeds=seeds,
                                deltas=deltas,
                                rng=rng,
                                n_resamples=n_resamples,
                            )
                        )
    add_holm_by(rows, key=lambda row: (row["comparison"], row["budget_fraction"]))
    return rows


def strategy_comparison(
    histgbdt: list[dict[str, str]],
    rng: np.random.Generator,
    n_resamples: int,
    *,
    suffix: str = "",
) -> list[dict[str, object]]:
    """H3 и H4 внутри adwin_al: по два семейства из 12 тестов."""
    rows: list[dict[str, object]] = []
    families = (
        ("H3", "uncertainty", "random"),
        ("H4", "rare_aware", "uncertainty"),
    )
    for family, left_name, right_name in families:
        for metric in METRICS:
            for drift_type in DRIFTS:
                for budget in BUDGETS:
                    left = per_seed_means(
                        histgbdt,
                        metric,
                        drift_type=drift_type,
                        variant="adwin_al",
                        budget_fraction=budget,
                        strategy=left_name,
                    )
                    right = per_seed_means(
                        histgbdt,
                        metric,
                        drift_type=drift_type,
                        variant="adwin_al",
                        budget_fraction=budget,
                        strategy=right_name,
                    )
                    seeds, deltas = paired_deltas(left, right)
                    if not seeds:
                        continue
                    rows.append(
                        build_row(
                            comparison=f"{family}{suffix}",
                            metric=metric,
                            drift_type=drift_type,
                            variant="adwin_al",
                            budget_fraction=budget,
                            left_name=left_name,
                            right_name=right_name,
                            seeds=seeds,
                            deltas=deltas,
                            rng=rng,
                            n_resamples=n_resamples,
                        )
                    )
    add_holm_by(rows, key=lambda row: row["comparison"])
    return rows


def load_batch_metrics(path: Path) -> list[dict[str, str]]:
    """Читает batch-level sweep_metrics для phase и detector таблиц."""
    with (path / "sweep_batch_metrics.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _parse_raw(value: str) -> list[object]:
    """Разбирает список из CSV: JSON (bool, null) и repr старого формата."""
    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(value)
        except (TypeError, ValueError, SyntaxError):
            continue
        return parsed if isinstance(parsed, list) else []
    return []


def _parse_list(value: str) -> list[float | None]:
    return [None if item is None else float(item) for item in _parse_raw(value)]


def _mean_metric(rows: list[dict[str, str]], column: str) -> float:
    values = []
    for row in rows:
        try:
            value = float(row[column])
        except (KeyError, TypeError, ValueError):
            continue
        if not np.isnan(value):
            values.append(value)
    return float(np.mean(values)) if values else float("nan")


def _finite(value: float | None) -> bool:
    return value is not None and not np.isnan(value)


def _sd(values: list[float]) -> float:
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def post_phase_metrics(
    batch_rows: list[dict[str, str]],
    *,
    drift_batch: int,
    drift_width_batches: int,
) -> list[dict[str, str]]:
    """Средние метрики постдрейфовой фазы в формате sweep_metrics.

    Постдрейфовая фаза начинается с батча дрейфа для sudden и после перехода
    gradual. Batch-строки baseline пишутся один раз из-за дедупликации запусков,
    поэтому его средние реплицируются на все ячейки бюджета и стратегии:
    от бюджета метрика baseline не зависит.
    """
    post_start = {
        "sudden": drift_batch,
        "gradual": drift_batch + drift_width_batches,
    }
    cells = {
        (row["drift_type"], row["budget_fraction"], row["strategy"])
        for row in batch_rows
    }
    grouped: dict[tuple[str, str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in batch_rows:
        drift = row.get("drift_type")
        if drift not in post_start:
            continue
        if int(row["batch_index"]) < post_start[drift]:
            continue
        key = (drift, row["variant"], row["seed"], row["budget_fraction"], row["strategy"])
        grouped[key].append(row)

    result: list[dict[str, str]] = []
    for (drift, variant, seed, budget, strategy), rows in grouped.items():
        cell = [(budget, strategy)]
        if variant == "baseline":
            cell = sorted(
                (cell_budget, cell_strategy)
                for cell_drift, cell_budget, cell_strategy in cells
                if cell_drift == drift
            )
        for cell_budget, cell_strategy in cell:
            result.append(
                {
                    "drift_type": drift,
                    "variant": variant,
                    "seed": seed,
                    "budget_fraction": cell_budget,
                    "strategy": cell_strategy,
                    "status": "success",
                    "pr_auc_overall": _mean_metric(rows, "pr_auc"),
                    "recall_at_budget_overall": _mean_metric(rows, "recall"),
                }
            )
    return result


def phase_aligned_baseline(
    batch_rows: list[dict[str, str]],
    rng: np.random.Generator,
    n_resamples: int,
    *,
    drift_batch: int = 12,
    drift_width_batches: int = 3,
) -> list[dict[str, object]]:
    """Сравнивает установившиеся pre/post-drift фазы baseline.

    Pre-drift — batches < ``drift_batch``. Post-drift начинается с
    ``drift_batch`` для sudden и с ``drift_batch + drift_width_batches`` для
    gradual, после окончания интерполяции. Значения по умолчанию (12 и 3)
    воспроизводят поток 12 000 строк; для 20 000 строк — 20 и 4.
    """
    post_cutoff = {
        "sudden": drift_batch,
        "gradual": drift_batch + drift_width_batches,
    }
    grouped: dict[tuple[str, str], dict[str, object]] = defaultdict(
        lambda: {
            "pre_scores": [],
            "post_scores": [],
            "pre_fraud": 0,
            "pre_samples": 0,
            "post_fraud": 0,
            "post_samples": 0,
        }
    )
    for row in batch_rows:
        if row.get("variant") != "baseline":
            continue
        drift = row["drift_type"]
        if drift not in post_cutoff:
            continue
        batch_index = int(row["batch_index"])
        bucket = grouped[(drift, row["seed"])]
        score = float(row["pr_auc"]) if row["pr_auc"] else float("nan")
        samples = int(row["n_samples"])
        fraud = int(row["n_fraud"])
        if batch_index < drift_batch:
            bucket["pre_scores"].append(score)
            bucket["pre_samples"] += samples
            bucket["pre_fraud"] += fraud
        if batch_index >= post_cutoff[drift]:
            bucket["post_scores"].append(score)
            bucket["post_samples"] += samples
            bucket["post_fraud"] += fraud

    drops: dict[str, dict[str, float]] = {}
    rows: list[dict[str, object]] = []
    for drift in DRIFTS:
        seeds = sorted(seed for (item_drift, seed) in grouped if item_drift == drift)
        pre_means: list[float] = []
        post_means: list[float] = []
        fraud_pre: list[float] = []
        fraud_post: list[float] = []
        drift_drops: dict[str, float] = {}
        for seed in seeds:
            bucket = grouped[(drift, seed)]
            pre_values = [value for value in bucket["pre_scores"] if _finite(value)]
            post_values = [value for value in bucket["post_scores"] if _finite(value)]
            if not pre_values or not post_values:
                continue
            pre_mean = float(np.mean(pre_values))
            post_mean = float(np.mean(post_values))
            pre_means.append(pre_mean)
            post_means.append(post_mean)
            drift_drops[seed] = pre_mean - post_mean
            fraud_pre.append(100.0 * bucket["pre_fraud"] / bucket["pre_samples"])
            fraud_post.append(100.0 * bucket["post_fraud"] / bucket["post_samples"])
        drops[drift] = drift_drops
        if not pre_means:
            continue
        rows.append(
            {
                "comparison": "baseline_phase",
                "drift_type": drift,
                "n_seeds": len(pre_means),
                "pre_pr_auc_mean": float(np.mean(pre_means)),
                "pre_pr_auc_sd": _sd(pre_means),
                "post_pr_auc_mean": float(np.mean(post_means)),
                "post_pr_auc_sd": _sd(post_means),
                "drop_mean": float(np.mean([pre - post for pre, post in zip(pre_means, post_means)])),
                "drop_sd": _sd([pre - post for pre, post in zip(pre_means, post_means)]),
                "fraud_rate_pre_pct": float(np.mean(fraud_pre)),
                "fraud_rate_post_pct": float(np.mean(fraud_post)),
            }
        )

    seeds = sorted(set(drops.get("sudden", {})) & set(drops.get("gradual", {})))
    if not seeds:
        return rows
    deltas = np.array([drops["sudden"][seed] - drops["gradual"][seed] for seed in seeds], dtype=float)
    low, high = bootstrap_mean_ci(deltas, n_resamples=n_resamples, rng=rng)
    statistic, p_value = wilcoxon_p(deltas)
    rows.append(
        {
            "comparison": "sudden_minus_gradual",
            "drift_type": "sudden_minus_gradual",
            "n_seeds": len(seeds),
            "drop_mean": float(deltas.mean()),
            "drop_sd": _sd([float(value) for value in deltas]),
            "bootstrap_ci_low": low,
            "bootstrap_ci_high": high,
            "wilcoxon_statistic": statistic,
            "p_value": p_value,
        }
    )
    return rows


def km_median(time_values: list[float | None], *, horizon: float) -> float | None:
    """Медиана времени восстановления по Kaplan-Meier с цензурированием.

    ``None`` и значения больше ``horizon`` считаются цензурированными на
    ``horizon``: run не восстановился до конца наблюдения. Возвращает момент,
    где выживаемость (доля не восстановившихся) опускается до 0.5, или ``None``,
    если медиана не достигается.
    """
    observations: list[tuple[float, bool]] = []
    for value in time_values:
        if value is None or value > horizon:
            observations.append((float(horizon), False))
        else:
            observations.append((float(value), True))
    if not observations:
        return None
    observations.sort()
    survival = 1.0
    at_risk = len(observations)
    for index in range(len(observations)):
        moment = observations[index][0]
        if index and observations[index - 1][0] == moment:
            continue
        group = [event for time, event in observations[index:] if time == moment]
        deaths = sum(group)
        if deaths and at_risk:
            survival *= 1.0 - deaths / at_risk
        if survival <= 0.5:
            return moment
        at_risk -= len(group)
    return None


def detector_recovery(
    rows: list[dict[str, str]],
    model: str,
    *,
    horizon_batches: int = RECOVERY_HORIZON_BATCHES,
    by_budget: bool = False,
) -> list[dict[str, object]]:
    """Сводка detector и recovery по вариантам адаптации одного семейства.

    Строка на вариант × дрейф × бюджет; бюджет ``all`` — пул по бюджетам.
    ``recovery_rate`` — доля восстановившихся среди runs с зарегистрированным
    провалом (колонка ``recovery_degraded``). Для CSV прежнего дизайна без этой
    колонки сохраняется старая семантика: доля runs с непустым recovery, а
    ``degraded_rate`` равна NaN. KM-медиана считается только по runs с
    провалом, остальные цензурируются на ``horizon_batches``.
    """
    has_flag = any("recovery_degraded" in row for row in rows)
    budgets = sorted({row.get("budget_fraction", "all") for row in rows} - {"all"})
    if not by_budget:
        budgets = []
    result: list[dict[str, object]] = []
    for drift in DRIFTS:
        for variant in RECOVERY_VARIANTS:
            for budget in ("all", *budgets):
                subset = [
                    row
                    for row in rows
                    if row["variant"] == variant
                    and row["drift_type"] == drift
                    and (budget == "all" or row.get("budget_fraction", "all") == budget)
                ]
                if not subset:
                    continue
                times: list[float | None] = []
                degraded_flags: list[bool] = []
                delays: list[float] = []
                false_alarms: list[float] = []
                retriggers: list[float] = []
                for row in subset:
                    recovery_values = [value for value in _parse_list(row["recovery_time_batches"]) if value is not None]
                    first_recovery = recovery_values[0] if recovery_values else None
                    flags = [bool(item) for item in _parse_raw(row.get("recovery_degraded", ""))]
                    degraded = flags[0] if flags else first_recovery is not None
                    times.append(first_recovery)
                    degraded_flags.append(degraded)
                    delay_values = [value for value in _parse_list(row["detection_delay_batches"]) if value is not None]
                    if delay_values:
                        delays.append(delay_values[0])
                    false_alarms.append(float(row["false_alarm_count"]))
                    try:
                        retriggers.append(float(row.get("retrigger_count", "nan")))
                    except (TypeError, ValueError):
                        retriggers.append(float("nan"))

                recovered = sum(1 for value in times if value is not None)
                degraded_runs = sum(degraded_flags) if has_flag else len(subset)
                km_times = [
                    value
                    for value, degraded in zip(times, degraded_flags)
                    if degraded or not has_flag
                ]
                result.append(
                    {
                        "model": model,
                        "drift_type": drift,
                        "variant": variant,
                        "budget_fraction": budget,
                        "n_runs": len(subset),
                        "degraded_runs": degraded_runs,
                        "degraded_rate": degraded_runs / len(subset) if has_flag else float("nan"),
                        "recovery_runs": recovered,
                        "recovery_rate": recovered / degraded_runs if degraded_runs else float("nan"),
                        "recovery_median_batches": km_median(km_times, horizon=horizon_batches),
                        "recovery_mean_batches": float(np.mean([value for value in times if value is not None]))
                        if recovered
                        else float("nan"),
                        "detection_runs": len(delays),
                        "detection_delay_mean_batches": float(np.mean(delays)) if delays else float("nan"),
                        "false_alarm_mean": float(np.mean(false_alarms)),
                        "retrigger_mean": float(np.mean([value for value in retriggers if not np.isnan(value)]))
                        if any(not np.isnan(value) for value in retriggers)
                        else float("nan"),
                    }
                )
    return result


def budget_trend(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    """Рост преимущества rare_aware над random по recall с бюджетом (H5)."""
    result: list[dict[str, object]] = []
    for drift in DRIFTS:
        for budget in BUDGETS:
            means: dict[str, float] = {}
            for strategy in ("random", "rare_aware"):
                values = [
                    float(row["recall_at_budget_overall"])
                    for row in rows
                    if row["variant"] == "adwin_al"
                    and row["drift_type"] == drift
                    and row["budget_fraction"] == budget
                    and row["strategy"] == strategy
                ]
                if not values:
                    break
                means[strategy] = float(np.mean(values))
            if "random" not in means or "rare_aware" not in means:
                continue
            result.append(
                {
                    "drift_type": drift,
                    "budget_fraction": budget,
                    "random_recall_mean": means["random"],
                    "rare_aware_recall_mean": means["rare_aware"],
                    "delta_rare_aware_minus_random": means["rare_aware"] - means["random"],
                }
            )
    return result


def page_l_test(matrix: np.ndarray) -> tuple[float, float, float]:
    """Page's L для упорядоченной альтернативы в блочном дизайне.

    ``matrix`` — seeds × budgets, большее значение означает более сильное
    преимущество при большом бюджете. Нулевая гипотеза — отсутствие тренда,
    альтернатива односторонняя: значения растут с бюджетом. Возвращает
    ``(L, z, p)`` с нормальным приближением; внутри seed значения ранжируются,
    поэтому шкала метрики не важна.
    """
    values = np.asarray(matrix, dtype=float)
    if values.ndim != 2:
        raise ValueError("matrix must be two-dimensional (seeds x budgets)")
    n_seeds, n_budgets = values.shape
    if n_seeds < 2 or n_budgets < 3:
        raise ValueError("Page's L requires at least 2 seeds and 3 ordered budgets")
    ranks = np.vstack([rankdata(row) for row in values])
    column_ranks = ranks.sum(axis=0)
    statistic = float(sum((index + 1) * column_ranks[index] for index in range(n_budgets)))
    expected = n_seeds * n_budgets * (n_budgets + 1) ** 2 / 4
    variance = n_seeds * n_budgets**2 * (n_budgets + 1) ** 2 * (n_budgets - 1) / 144
    if variance <= 0:
        return statistic, 0.0, 1.0
    z_score = (statistic - expected) / float(np.sqrt(variance))
    return statistic, float(z_score), float(norm.sf(z_score))


def budget_trend_test(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    """Page's L для H5: сжимается ли преимущество rare_aware по recall с бюджетом.

    H5 предсказывает сокращение преимущества, поэтому ``p_value`` — односторонний
    p для убывания, а ``p_growing`` — для роста. ``page_z`` положителен, когда
    преимущество растёт с бюджетом, то есть против H5.
    """
    result: list[dict[str, object]] = []
    for drift in DRIFTS:
        per_budget: dict[str, dict[str, float]] = {}
        for budget in BUDGETS:
            means = {
                strategy: per_seed_means(
                    rows,
                    "recall_at_budget_overall",
                    drift_type=drift,
                    variant="adwin_al",
                    budget_fraction=budget,
                    strategy=strategy,
                )
                for strategy in ("random", "rare_aware")
            }
            seeds = sorted(set(means["random"]) & set(means["rare_aware"]))
            if seeds:
                per_budget[budget] = {seed: means["rare_aware"][seed] - means["random"][seed] for seed in seeds}
        if len(per_budget) < 3:
            continue
        seeds = sorted(set.intersection(*(set(values) for values in per_budget.values())))
        if len(seeds) < 2:
            continue
        matrix = np.array(
            [[per_budget[budget][seed] for budget in BUDGETS] for seed in seeds],
            dtype=float,
        )
        statistic, z_score, p_growing = page_l_test(matrix)
        result.append(
            {
                "comparison": "H5_trend",
                "drift_type": drift,
                "metric": "recall_at_budget_overall",
                "n_seeds": len(seeds),
                "mean_delta_by_budget": "|".join(
                    f"{float(matrix[:, index].mean()):.4f}" for index in range(len(BUDGETS))
                ),
                "page_l": statistic,
                "page_z": z_score,
                "p_growing": p_growing,
                "p_value": 1.0 - p_growing,
            }
        )
    add_holm_by(result, key=lambda row: row["comparison"])
    return result


def prevalence_comparison(
    drift_rows: list[dict[str, str]],
    constant_rows: list[dict[str, str]],
    rng: np.random.Generator,
    n_resamples: int,
) -> list[dict[str, object]]:
    """Сравнивает дрейф доли fraud с контролем при постоянной доле.

    Пары строятся по (drift, budget, variant, seed); стратегии усредняются
    внутри seed. Бюджеты берутся те, что есть в контроле, поэтому контроль
    может покрывать один бюджет. Нужен, чтобы отделить concept drift от
    изменения prevalence при проверке H1 и H2.
    """
    budgets = sorted({row["budget_fraction"] for row in constant_rows})
    rows: list[dict[str, object]] = []
    for metric in METRICS:
        for variant in VARIANTS:
            for drift in DRIFTS:
                for budget in budgets:
                    left = per_seed_means(
                        drift_rows,
                        metric,
                        drift_type=drift,
                        variant=variant,
                        budget_fraction=budget,
                    )
                    right = per_seed_means(
                        constant_rows,
                        metric,
                        drift_type=drift,
                        variant=variant,
                        budget_fraction=budget,
                    )
                    seeds, deltas = paired_deltas(left, right)
                    if not seeds:
                        continue
                    rows.append(
                        build_row(
                            comparison="prevalence_drift_minus_constant",
                            metric=metric,
                            drift_type=drift,
                            variant=variant,
                            budget_fraction=budget,
                            left_name="prevalence_drift",
                            right_name="prevalence_constant",
                            seeds=seeds,
                            deltas=deltas,
                            rng=rng,
                            n_resamples=n_resamples,
                        )
                    )
    add_holm_by(rows, key=lambda row: row["comparison"])
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Paired model and strategy analysis")
    parser.add_argument(
        "--logistic",
        type=Path,
        default=Path("results/practice_report_10seed"),
        help="каталог с Logistic sweep_metrics.csv",
    )
    parser.add_argument(
        "--histgbdt",
        type=Path,
        default=Path("results/practice_report_10seed_histgbdt"),
        help="каталог с HistGBDT sweep_metrics.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/practice_report_10seed_histgbdt"),
        help="каталог для CSV с результатами анализа",
    )
    parser.add_argument("--n-resamples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--prevalence-control",
        type=Path,
        default=Path("results/v2_prevalence_control"),
        help="каталог контроля с dataset.prevalence=constant (тот же budget, что в матрице)",
    )
    parser.add_argument(
        "--recovery-horizon",
        type=int,
        default=RECOVERY_HORIZON_BATCHES,
        help="число батчей после дрейфа, на котором цензурируется recovery",
    )
    parser.add_argument(
        "--drift-batch",
        type=int,
        default=12,
        help="индекс батча, где начинается дрейф (12 для 12 000 строк, 20 для 20 000)",
    )
    parser.add_argument(
        "--drift-width-batches",
        type=int,
        default=3,
        help="длина перехода gradual в батчах (3 для width 1200, 4 для width 2000)",
    )
    parser.add_argument(
        "--post-phase",
        action="store_true",
        help="добавить семейства H2-H4 по постдрейфовой фазе (суффикс _post)",
    )
    parser.add_argument(
        "--comparisons-by-budget",
        action="store_true",
        help="добавить модельные сравнения и detector/recovery по бюджетам",
    )
    parser.add_argument(
        "--adaptation-by-budget",
        action="store_true",
        help="считать H2 и абляцию окна отдельно по бюджетам (v2: 1% нулевой по построению)",
    )
    parser.add_argument(
        "--strategy-extension",
        type=Path,
        default=None,
        help="каталог с добором seeds для H3/H4 (только strategy_holm)",
    )
    args = parser.parse_args()

    logistic = load_metrics(args.logistic)
    histgbdt = load_metrics(args.histgbdt)
    if not logistic or not histgbdt:
        raise ValueError("Empty sweep_metrics.csv in one of the input directories")

    rng = np.random.default_rng(args.seed)
    model_rows = model_comparison(logistic, histgbdt, rng, args.n_resamples)
    if args.comparisons_by_budget:
        model_rows += model_comparison(
            logistic,
            histgbdt,
            np.random.default_rng(args.seed + 101),
            args.n_resamples,
            budgets=BUDGETS,
        )
    adaptation_rows = adaptation_comparison(
        histgbdt, rng, args.n_resamples, by_budget=args.adaptation_by_budget
    )
    strategy_source = histgbdt
    if args.strategy_extension and (args.strategy_extension / "sweep_metrics.csv").exists():
        strategy_source = histgbdt + load_metrics(args.strategy_extension)
    strategy_rows = strategy_comparison(strategy_source, rng, args.n_resamples)
    if args.post_phase:
        post_rng = np.random.default_rng(args.seed + 202)
        post_rows = post_phase_metrics(
            load_batch_metrics(args.histgbdt),
            drift_batch=args.drift_batch,
            drift_width_batches=args.drift_width_batches,
        )
        adaptation_rows += adaptation_comparison(
            post_rows,
            post_rng,
            args.n_resamples,
            by_budget=args.adaptation_by_budget,
            suffix="_post",
        )
        strategy_post_source = post_rows
        extension_batches = (
            args.strategy_extension / "sweep_batch_metrics.csv"
            if args.strategy_extension
            else None
        )
        if extension_batches is not None and extension_batches.exists():
            strategy_post_source = post_rows + post_phase_metrics(
                load_batch_metrics(args.strategy_extension),
                drift_batch=args.drift_batch,
                drift_width_batches=args.drift_width_batches,
            )
        strategy_rows += strategy_comparison(
            strategy_post_source, post_rng, args.n_resamples, suffix="_post"
        )
    phase_rows = phase_aligned_baseline(
        load_batch_metrics(args.histgbdt),
        rng,
        args.n_resamples,
        drift_batch=args.drift_batch,
        drift_width_batches=args.drift_width_batches,
    )
    detector_rows = detector_recovery(
        logistic,
        "logistic",
        horizon_batches=args.recovery_horizon,
        by_budget=args.comparisons_by_budget,
    ) + detector_recovery(
        histgbdt,
        "histgbdt",
        horizon_batches=args.recovery_horizon,
        by_budget=args.comparisons_by_budget,
    )
    trend_rows = budget_trend(histgbdt)
    trend_test_rows = budget_trend_test(histgbdt)
    trend_test_logistic_rows = budget_trend_test(logistic)
    prevalence_rows: list[dict[str, object]] = []
    phase_prevalence_rows: list[dict[str, object]] = []
    if (args.prevalence_control / "sweep_metrics.csv").exists():
        control_cfg = yaml.safe_load((args.prevalence_control / "sweep_config.yaml").read_text(encoding="utf-8"))
        if str(control_cfg["model"]["type"]) != "hist_gbdt":
            raise ValueError("Prevalence control must use the same model type as --histgbdt (hist_gbdt)")
        control = load_metrics(args.prevalence_control)
        prevalence_rows = prevalence_comparison(histgbdt, control, rng, args.n_resamples)
        control_batches = args.prevalence_control / "sweep_batch_metrics.csv"
        if control_batches.exists():
            phase_prevalence_rows = phase_aligned_baseline(
                load_batch_metrics(args.prevalence_control),
                rng,
                args.n_resamples,
                drift_batch=args.drift_batch,
                drift_width_batches=args.drift_width_batches,
            )

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(
        args.output / "model_comparison_paired.csv",
        model_rows,
        [
            "metric",
            "drift_type",
            "variant",
            "budget_fraction",
            "n_seeds",
            "mean_delta_histgbdt_minus_logistic",
            "sd_delta",
            "bootstrap_ci_low",
            "bootstrap_ci_high",
            "wilcoxon_statistic",
            "p_value",
            "p_holm",
        ],
    )
    write_csv(
        args.output / "adaptation_holm.csv",
        adaptation_rows,
        [
            "comparison",
            "metric",
            "drift_type",
            "budget_fraction",
            "variant",
            "left",
            "right",
            "n_seeds",
            "mean_delta",
            "sd_delta",
            "bootstrap_ci_low",
            "bootstrap_ci_high",
            "wilcoxon_statistic",
            "p_value",
            "p_holm",
        ],
    )
    write_csv(
        args.output / "strategy_holm.csv",
        strategy_rows,
        [
            "comparison",
            "metric",
            "drift_type",
            "budget_fraction",
            "left",
            "right",
            "n_seeds",
            "mean_delta",
            "sd_delta",
            "bootstrap_ci_low",
            "bootstrap_ci_high",
            "wilcoxon_statistic",
            "p_value",
            "p_holm",
        ],
    )
    write_csv(
        args.output / "baseline_phase_aligned.csv",
        phase_rows,
        [
            "comparison",
            "drift_type",
            "n_seeds",
            "pre_pr_auc_mean",
            "pre_pr_auc_sd",
            "post_pr_auc_mean",
            "post_pr_auc_sd",
            "drop_mean",
            "drop_sd",
            "fraud_rate_pre_pct",
            "fraud_rate_post_pct",
            "bootstrap_ci_low",
            "bootstrap_ci_high",
            "wilcoxon_statistic",
            "p_value",
        ],
    )
    write_csv(
        args.output / "detector_recovery.csv",
        detector_rows,
        [
            "model",
            "drift_type",
            "variant",
            "budget_fraction",
            "n_runs",
            "degraded_runs",
            "degraded_rate",
            "recovery_runs",
            "recovery_rate",
            "recovery_median_batches",
            "recovery_mean_batches",
            "detection_runs",
            "detection_delay_mean_batches",
            "false_alarm_mean",
            "retrigger_mean",
        ],
    )
    write_csv(
        args.output / "budget_trend.csv",
        trend_rows,
        [
            "drift_type",
            "budget_fraction",
            "random_recall_mean",
            "rare_aware_recall_mean",
            "delta_rare_aware_minus_random",
        ],
    )
    write_csv(
        args.output / "budget_trend_test_histgbdt.csv",
        trend_test_rows,
        [
            "drift_type",
            "metric",
            "n_seeds",
            "mean_delta_by_budget",
            "page_l",
            "page_z",
            "p_growing",
            "p_value",
            "p_holm",
        ],
    )
    write_csv(
        args.output / "budget_trend_test_logistic.csv",
        trend_test_logistic_rows,
        [
            "drift_type",
            "metric",
            "n_seeds",
            "mean_delta_by_budget",
            "page_l",
            "page_z",
            "p_growing",
            "p_value",
            "p_holm",
        ],
    )
    if prevalence_rows:
        write_csv(
            args.output / "prevalence_comparison.csv",
            prevalence_rows,
            [
                "comparison",
                "metric",
                "drift_type",
                "variant",
                "budget_fraction",
                "n_seeds",
                "mean_delta",
                "sd_delta",
                "bootstrap_ci_low",
                "bootstrap_ci_high",
                "wilcoxon_statistic",
                "p_value",
                "p_holm",
            ],
        )
    if phase_prevalence_rows:
        write_csv(
            args.output / "baseline_phase_aligned_prevalence_constant.csv",
            phase_prevalence_rows,
            [
                "comparison",
                "drift_type",
                "n_seeds",
                "pre_pr_auc_mean",
                "pre_pr_auc_sd",
                "post_pr_auc_mean",
                "post_pr_auc_sd",
                "drop_mean",
                "drop_sd",
                "fraud_rate_pre_pct",
                "fraud_rate_post_pct",
                "bootstrap_ci_low",
                "bootstrap_ci_high",
                "wilcoxon_statistic",
                "p_value",
            ],
        )
    print(f"saved analysis to {args.output}")
    if not prevalence_rows:
        print(f"prevalence control not found in {args.prevalence_control}; skipped")
    if args.strategy_extension and not (args.strategy_extension / "sweep_metrics.csv").exists():
        print(f"strategy extension not found in {args.strategy_extension}; skipped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
