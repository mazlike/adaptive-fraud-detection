"""Интерфейсные тесты causal chronological feature preparation."""

from __future__ import annotations

import pandas as pd
import pytest

from afd.features import ChronologicalFeatureAdapter


def test_transform_requires_fit() -> None:
    adapter = ChronologicalFeatureAdapter(time_column="time")
    with pytest.raises(RuntimeError, match="fitted before transform"):
        adapter.transform(pd.DataFrame({"time": [0], "value": [1.0]}))


def test_entity_state_crosses_batch_boundary_without_leakage() -> None:
    adapter = ChronologicalFeatureAdapter(
        time_column="time",
        include_categorical=False,
        behavioral_entities=["card"],
    )
    warmup = pd.DataFrame(
        {"time": [0], "card": ["a"], "TransactionAmt": [10.0]}
    )
    first = pd.DataFrame(
        {"time": [1], "card": ["a"], "TransactionAmt": [20.0]}, index=[1]
    )
    second = pd.DataFrame(
        {"time": [2], "card": ["a"], "TransactionAmt": [30.0]}, index=[2]
    )

    adapter.fit_transform(warmup)
    first_features = adapter.transform(first)
    second_features = adapter.transform(second)

    assert first_features.loc[1, "card_prior_count"] == 1.0
    assert first_features.loc[1, "card_prior_amount_mean"] == 10.0
    assert second_features.loc[2, "card_prior_count"] == 2.0
    assert second_features.loc[2, "card_prior_amount_mean"] == 15.0


def test_schema_is_frozen_and_future_category_is_unknown() -> None:
    adapter = ChronologicalFeatureAdapter(time_column="time")
    warmup = pd.DataFrame({"time": [0], "category": ["known"]})
    future = pd.DataFrame({"time": [1], "category": ["new"]}, index=[1])

    adapter.fit_transform(warmup)
    transformed = adapter.transform(future)

    assert list(transformed.columns) == [
        "category_known",
        "category___unknown__",
    ]
    assert transformed.loc[1, "category___unknown__"] == 1.0
