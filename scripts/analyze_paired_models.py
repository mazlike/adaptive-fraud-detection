"""Парное сравнение моделей и стратегий по seed с Holm-коррекцией.

Скрипт воспроизводит таблицы раздела 16 отчёта:
- HistGBDT против Logistic по совпадающим drift/budget/strategy/variant/seed;
- adwin_al против baseline для HistGBDT;
- uncertainty против random (H3) и rare_aware против uncertainty (H4)
  внутри adwin_al по бюджетам.

Все сравнения парные по seed. Для средних разниц считаются bootstrap
95% confidence intervals, p-value — two-sided Wilcoxon signed-rank.
Holm-коррекция применяется внутри каждого семейства тестов.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

METRICS = ("pr_auc_overall", "recall_at_budget_overall")
DRIFTS = ("sudden", "gradual")
BUDGETS = ("0.01", "0.05", "0.1")
VARIANTS = ("baseline", "adwin", "adwin_al")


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
    add_holm(rows, family_size=len(rows))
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
    add_holm(rows, family_size=len(rows))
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
        add_holm(block, family_size=len(block))
        rows.extend(block)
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
    args = parser.parse_args()

    logistic = load_metrics(args.logistic)
    histgbdt = load_metrics(args.histgbdt)
    if not logistic or not histgbdt:
        raise ValueError("Empty sweep_metrics.csv in one of the input directories")

    rng = np.random.default_rng(args.seed)
    model_rows = model_comparison(logistic, histgbdt, rng, args.n_resamples)
    adaptation_rows = adaptation_comparison(histgbdt, rng, args.n_resamples)
    strategy_rows = strategy_comparison(histgbdt, rng, args.n_resamples)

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
    print(f"saved analysis to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
