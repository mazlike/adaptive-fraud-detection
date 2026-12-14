"""Тесты вспомогательных функций scripts/analyze_paired_models.py."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from analyze_paired_models import (  # noqa: E402
    adaptation_comparison,
    bootstrap_mean_ci,
    budget_trend,
    budget_trend_test,
    detector_recovery,
    holm,
    km_median,
    page_l_test,
    paired_deltas,
    per_seed_means,
    phase_aligned_baseline,
    post_phase_metrics,
    prevalence_comparison,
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


def test_phase_aligned_baseline_accepts_longer_stream() -> None:
    rows = [
        {
            "variant": "baseline",
            "drift_type": "gradual",
            "seed": "1",
            "batch_index": str(batch),
            "n_samples": "10",
            "n_fraud": "1",
            "pr_auc": "0.5" if batch < 20 else ("0.3" if batch < 24 else "0.1"),
        }
        for batch in range(40)
    ]

    result = phase_aligned_baseline(
        rows,
        np.random.default_rng(0),
        10,
        drift_batch=20,
        drift_width_batches=4,
    )
    gradual = result[0]

    assert gradual["pre_pr_auc_mean"] == pytest.approx(0.5)
    assert gradual["post_pr_auc_mean"] == pytest.approx(0.1)


def test_adaptation_comparison_separates_window_ablation() -> None:
    rows = []
    for variant, base in (("al_only", 0.02), ("recent_only", 0.03), ("adwin_al", 0.04)):
        for seed in ("1", "2"):
            rows.append(
                {
                    "drift_type": "sudden",
                    "variant": variant,
                    "budget_fraction": "0.05",
                    "strategy": "rare_aware",
                    "seed": seed,
                    "pr_auc_overall": str(base + 0.001 * int(seed)),
                    "recall_at_budget_overall": "0.1",
                }
            )
    for seed in ("1", "2"):
        rows.append(
            {
                "drift_type": "sudden",
                "variant": "baseline",
                "budget_fraction": "0.05",
                "strategy": "rare_aware",
                "seed": seed,
                "pr_auc_overall": "0.01",
                "recall_at_budget_overall": "0.0",
            }
        )

    result = adaptation_comparison(rows, np.random.default_rng(0), 10)

    comparisons = {row["comparison"] for row in result}
    assert comparisons == {"H2", "window_ablation"}
    pairs = {(row["left"], row["right"]) for row in result}
    assert ("recent_only", "al_only") in pairs
    assert ("adwin_al", "recent_only") in pairs


def test_adaptation_comparison_per_budget_keeps_zero_cells_separate() -> None:
    rows = []
    for budget, window_gain in (("0.01", 0.0), ("0.1", 0.02)):
        for variant in ("al_only", "recent_only"):
            for seed in ("1", "2", "3"):
                rows.append(
                    {
                        "drift_type": "sudden",
                        "variant": variant,
                        "budget_fraction": budget,
                        "strategy": "random",
                        "seed": seed,
                        "pr_auc_overall": str(
                            0.05
                            + 0.001 * int(seed)
                            + (window_gain if variant == "recent_only" else 0.0)
                        ),
                        "recall_at_budget_overall": "0.1",
                    }
                )

    pooled = adaptation_comparison(rows, np.random.default_rng(0), 10)
    per_budget = adaptation_comparison(rows, np.random.default_rng(0), 10, by_budget=True)

    zero_cell = [
        row
        for row in per_budget
        if row["comparison"] == "window_ablation"
        and row["budget_fraction"] == "0.01"
        and row["metric"] == "pr_auc_overall"
    ]
    effect_cell = [
        row
        for row in per_budget
        if row["comparison"] == "window_ablation"
        and row["budget_fraction"] == "0.1"
        and row["metric"] == "pr_auc_overall"
    ]

    assert zero_cell[0]["mean_delta"] == pytest.approx(0.0)
    assert effect_cell[0]["mean_delta"] == pytest.approx(0.02)
    assert {row["budget_fraction"] for row in per_budget} == {"0.01", "0.1"}
    assert {row["budget_fraction"] for row in pooled} == {"all"}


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

    result = detector_recovery(rows, "test", horizon_batches=12)[0]

    assert result["variant"] == "adwin_al"
    assert result["n_runs"] == 2
    assert result["recovery_runs"] == 1
    assert result["recovery_rate"] == pytest.approx(0.5)
    assert result["recovery_median_batches"] == pytest.approx(2.0)
    assert result["recovery_mean_batches"] == pytest.approx(2.0)
    assert result["detection_runs"] == 1
    assert result["false_alarm_mean"] == pytest.approx(2.0)


def test_detector_recovery_conditions_rate_on_degraded_runs() -> None:
    rows = [
        {
            "variant": "al_only",
            "drift_type": "sudden",
            "budget_fraction": "0.1",
            "recovery_time_batches": "[2]",
            "recovery_degraded": "[true]",
            "detection_delay_batches": "[1]",
            "false_alarm_count": "0",
            "retrigger_count": "1",
        },
        {
            "variant": "al_only",
            "drift_type": "sudden",
            "budget_fraction": "0.1",
            "recovery_time_batches": "[null]",
            "recovery_degraded": "[false]",
            "detection_delay_batches": "[null]",
            "false_alarm_count": "2",
            "retrigger_count": "0",
        },
    ]

    pooled = detector_recovery(rows, "test", horizon_batches=12)[0]

    assert pooled["budget_fraction"] == "all"
    assert pooled["n_runs"] == 2
    assert pooled["degraded_runs"] == 1
    assert pooled["degraded_rate"] == pytest.approx(0.5)
    assert pooled["recovery_rate"] == pytest.approx(1.0)
    assert pooled["false_alarm_mean"] == pytest.approx(1.0)
    assert pooled["retrigger_mean"] == pytest.approx(0.5)


def test_post_phase_metrics_replicates_baseline_cells() -> None:
    batch_rows = []
    for variant, budget, strategy in (
        ("baseline", "0.01", "random"),
        ("al_only", "0.05", "rare_aware"),
        ("al_only", "0.1", "random"),
    ):
        for batch in range(6):
            batch_rows.append(
                {
                    "drift_type": "sudden",
                    "variant": variant,
                    "seed": "1",
                    "budget_fraction": budget,
                    "strategy": strategy,
                    "batch_index": str(batch),
                    "pr_auc": "0.5" if batch < 3 else "0.1",
                    "recall": "0.4" if batch < 3 else "0.2",
                }
            )

    rows = post_phase_metrics(batch_rows, drift_batch=3, drift_width_batches=2)
    baseline = [row for row in rows if row["variant"] == "baseline"]
    al_only = [row for row in rows if row["variant"] == "al_only"]

    assert {(row["budget_fraction"], row["strategy"]) for row in baseline} == {
        ("0.01", "random"),
        ("0.05", "rare_aware"),
        ("0.1", "random"),
    }
    assert all(row["pr_auc_overall"] == pytest.approx(0.1) for row in baseline)
    assert len(al_only) == 2


def test_km_median_censors_unrecovered_runs() -> None:
    assert km_median([1.0, 2.0, None, None], horizon=5) == pytest.approx(2.0)
    assert km_median([None, None, None], horizon=5) is None
    assert km_median([6.0, 7.0, None], horizon=5) is None


def test_page_l_test_detects_growing_trend() -> None:
    growing = np.array([[0.0, 0.5, 1.0], [0.1, 0.4, 0.9], [0.2, 0.6, 1.1]])

    statistic, z_score, p_value = page_l_test(growing)
    falling = page_l_test(-growing)

    assert z_score > 0
    assert p_value < 0.05
    assert falling[2] > 0.5
    assert statistic > 0


def test_page_l_test_requires_ordered_budgets() -> None:
    with pytest.raises(ValueError):
        page_l_test(np.array([[1.0, 2.0], [2.0, 3.0]]))


def test_budget_trend_test_tests_h5_shrinkage() -> None:
    rows = []
    for seed, scale in (("1", 1.0), ("2", 2.0)):
        for budget, delta in (("0.01", 0.3), ("0.05", 0.2), ("0.1", 0.1)):
            for strategy, recall in (("random", 0.0), ("rare_aware", delta * scale)):
                rows.append(
                    {
                        "variant": "adwin_al",
                        "drift_type": "sudden",
                        "budget_fraction": budget,
                        "strategy": strategy,
                        "seed": seed,
                        "recall_at_budget_overall": str(recall),
                    }
                )

    result = budget_trend_test(rows)

    assert len(result) == 1
    assert result[0]["n_seeds"] == 2
    assert result[0]["page_z"] < 0
    assert result[0]["p_value"] < 0.05
    assert result[0]["p_growing"] > 0.95


def test_prevalence_comparison_pairs_matching_cells() -> None:
    drift_rows = []
    constant_rows = []
    for seed in ("1", "2"):
        for variant in ("baseline", "al_only"):
            drift_rows.append(
                {
                    "drift_type": "sudden",
                    "budget_fraction": "0.05",
                    "strategy": "random",
                    "variant": variant,
                    "seed": seed,
                    "pr_auc_overall": "0.04",
                    "recall_at_budget_overall": "0.1",
                }
            )
            constant_rows.append(
                {
                    "drift_type": "sudden",
                    "budget_fraction": "0.05",
                    "strategy": "random",
                    "variant": variant,
                    "seed": seed,
                    "pr_auc_overall": "0.05",
                    "recall_at_budget_overall": "0.1",
                }
            )

    rows = prevalence_comparison(drift_rows, constant_rows, np.random.default_rng(0), 10)

    assert {row["variant"] for row in rows} == {"baseline", "al_only"}
    assert all(row["mean_delta"] == pytest.approx(-0.01) for row in rows if row["metric"] == "pr_auc_overall")
    assert all(row["p_holm"] == pytest.approx(1.0) for row in rows)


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
