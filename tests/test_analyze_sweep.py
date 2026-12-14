"""Тесты вспомогательных функций scripts/analyze_sweep.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from analyze_sweep import _strategy_pairs  # noqa: E402


def test_strategy_pairs_skips_absent_strategies() -> None:
    baf = pd.DataFrame({"strategy": ["random", "rare_aware", "random"]})

    assert _strategy_pairs(baf) == [("rare_aware", "random")]


def test_strategy_pairs_keeps_all_three_when_present() -> None:
    full = pd.DataFrame({"strategy": ["random", "uncertainty", "rare_aware"]})

    assert _strategy_pairs(full) == [
        ("uncertainty", "random"),
        ("rare_aware", "uncertainty"),
        ("rare_aware", "random"),
    ]
