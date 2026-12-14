"""Парное сравнение моделей и стратегий по seed с Holm-коррекцией.

Скрипт воспроизводит таблицы раздела 16 отчёта:
- HistGBDT против Logistic по совпадающим drift/budget/strategy/variant/seed;
- adwin_al против baseline для HistGBDT;
- uncertainty против random (H3) и rare_aware против uncertainty (H4)
  внутри adwin_al по бюджетам;
- phase-aligned падение baseline, detector/recovery и рост H5 по бюджетам.

Все сравнения парные по seed. Для средних разниц считаются bootstrap
95% confidence intervals, p-value — two-sided Wilcoxon signed-rank.
Holm-коррекция применяется внутри каждого семейства тестов.
"""

from __future__ import annotations

import argparse
import ast
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

METRICS = ("pr_auc_overall", "recall_at_budget_overall")
DRIFTS = ("sudden", "gradual")
BUDGETS = ("0.01", "0.05", "0.1")
VARIANTS = ("baseline", "adwin", "adwin_al")
MODEL_COMPARISON_TESTS = 12
ADAPTATION_COMPARISON_TESTS = 4
STRATEGY_COMPARISON_TESTS = 12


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


def add_holm(rows: list[dict[str, object]], family_size: int) -> None:
    """Дописывает Holm-коррекцию внутри семейства тестов."""
    if family_size <= 0 or len(rows) % family_size:
        raise ValueError(f"rows ({len(rows)}) must split evenly into families of {family_size}")
    for start in range(0, len(rows), family_size):
        block = rows[start : start + family_size]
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
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for metric in METRICS:
        for drift_type in DRIFTS:
            for variant in VARIANTS:
                left = per_seed_means(histgbdt, metric, drift_type=drift_type, variant=variant)
                right = per_seed_means(logistic, metric, drift_type=drift_type, variant=variant)
                seeds, deltas = paired_deltas(left, right)
                rows.append(
                    build_row(
                        comparison="histgbdt_vs_logistic",
                        metric=metric,
                        drift_type=drift_type,
                        variant=variant,
                        budget_fraction="all",
                        left_name="histgbdt",
                        right_name="logistic",
                        seeds=seeds,
                        deltas=deltas,
                        rng=rng,
                        n_resamples=n_resamples,
                    )
                )
    add_holm(rows, family_size=MODEL_COMPARISON_TESTS)
    for row in rows:
        row["mean_delta_histgbdt_minus_logistic"] = row["mean_delta"]
        row["p_holm_12_tests"] = row["p_holm"]
    return rows


def adaptation_comparison(
    histgbdt: list[dict[str, str]],
    rng: np.random.Generator,
    n_resamples: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for metric in METRICS:
        for drift_type in DRIFTS:
            left = per_seed_means(histgbdt, metric, drift_type=drift_type, variant="adwin_al")
            right = per_seed_means(histgbdt, metric, drift_type=drift_type, variant="baseline")
            seeds, deltas = paired_deltas(left, right)
            rows.append(
                build_row(
                    comparison="adwin_al_vs_baseline",
                    metric=metric,
                    drift_type=drift_type,
                    variant="adwin_al",
                    budget_fraction="all",
                    left_name="adwin_al",
                    right_name="baseline",
                    seeds=seeds,
                    deltas=deltas,
                    rng=rng,
                    n_resamples=n_resamples,
                )
            )
    add_holm(rows, family_size=ADAPTATION_COMPARISON_TESTS)
    return rows


def strategy_comparison(
    histgbdt: list[dict[str, str]],
    rng: np.random.Generator,
    n_resamples: int,
) -> list[dict[str, object]]:
    """H3 и H4 внутри adwin_al: по два семейства из 12 тестов."""
    rows: list[dict[str, object]] = []
    families = (
        ("H3", "uncertainty", "random"),
        ("H4", "rare_aware", "uncertainty"),
    )
    for family, left_name, right_name in families:
        block: list[dict[str, object]] = []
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
                    row = build_row(
                        comparison=family,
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
                    block.append(row)
        add_holm(block, family_size=STRATEGY_COMPARISON_TESTS)
        rows.extend(block)
    return rows


def load_batch_metrics(path: Path) -> list[dict[str, str]]:
    """Читает batch-level sweep_metrics для phase и detector таблиц."""
    with (path / "sweep_batch_metrics.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _parse_list(value: str) -> list[float | None]:
    try:
        parsed = ast.literal_eval(value)
    except (SyntaxError, ValueError):
        return []
    if not isinstance(parsed, list):
        return []
    return [None if item is None else float(item) for item in parsed]


def _finite(value: float | None) -> bool:
    return value is not None and not np.isnan(value)


def _sd(values: list[float]) -> float:
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def phase_aligned_baseline(
    batch_rows: list[dict[str, str]],
    rng: np.random.Generator,
    n_resamples: int,
) -> list[dict[str, object]]:
    """Сравнивает установившиеся pre/post-drift фазы baseline.

    Pre-drift — batches < 12. Post-drift начинается с batch 12 для sudden
    и с batch 15 для gradual, после окончания интерполяции.
    """
    post_cutoff = {"sudden": 12, "gradual": 15}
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
        if batch_index < 12:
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


def detector_recovery(rows: list[dict[str, str]], model: str) -> list[dict[str, object]]:
    """Сводка detector и recovery по adwin_al для одного семейства моделей."""
    result: list[dict[str, object]] = []
    for drift in DRIFTS:
        subset = [row for row in rows if row["variant"] == "adwin_al" and row["drift_type"] == drift]
        recovery: list[float] = []
        delays: list[float] = []
        false_alarms: list[float] = []
        detected = 0
        for row in subset:
            recovery_values = [value for value in _parse_list(row["recovery_time_batches"]) if value is not None]
            if recovery_values:
                recovery.append(recovery_values[0])
            delay_values = [value for value in _parse_list(row["detection_delay_batches"]) if value is not None]
            if delay_values:
                detected += 1
                delays.append(delay_values[0])
            false_alarms.append(float(row["false_alarm_count"]))
        if not subset:
            continue
        result.append(
            {
                "model": model,
                "drift_type": drift,
                "n_runs": len(subset),
                "recovery_runs": len(recovery),
                "recovery_mean_batches": float(np.mean(recovery)) if recovery else float("nan"),
                "detection_runs": detected,
                "detection_delay_mean_batches": float(np.mean(delays)) if delays else float("nan"),
                "false_alarm_mean": float(np.mean(false_alarms)),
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
    args = parser.parse_args()

    logistic = load_metrics(args.logistic)
    histgbdt = load_metrics(args.histgbdt)
    if not logistic or not histgbdt:
        raise ValueError("Empty sweep_metrics.csv in one of the input directories")

    rng = np.random.default_rng(args.seed)
    model_rows = model_comparison(logistic, histgbdt, rng, args.n_resamples)
    adaptation_rows = adaptation_comparison(histgbdt, rng, args.n_resamples)
    strategy_rows = strategy_comparison(histgbdt, rng, args.n_resamples)
    phase_rows = phase_aligned_baseline(load_batch_metrics(args.histgbdt), rng, args.n_resamples)
    detector_rows = detector_recovery(logistic, "logistic") + detector_recovery(histgbdt, "histgbdt")
    trend_rows = budget_trend(histgbdt)

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(
        args.output / "model_comparison_paired.csv",
        model_rows,
        [
            "metric",
            "drift_type",
            "variant",
            "n_seeds",
            "mean_delta_histgbdt_minus_logistic",
            "sd_delta",
            "bootstrap_ci_low",
            "bootstrap_ci_high",
            "wilcoxon_statistic",
            "p_value",
            "p_holm_12_tests",
        ],
    )
    write_csv(
        args.output / "adaptation_holm.csv",
        adaptation_rows,
        [
            "comparison",
            "metric",
            "drift_type",
            "variant",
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
            "n_runs",
            "recovery_runs",
            "recovery_mean_batches",
            "detection_runs",
            "detection_delay_mean_batches",
            "false_alarm_mean",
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
    print(f"saved analysis to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
