from __future__ import annotations

import pytest

from afd.baseline import BaselineModel


@pytest.mark.parametrize(
    ("model_type", "dependency", "model_kwargs"),
    [
        ("logistic", None, {"max_iter": 20}),
        ("sgd", None, {"max_iter": 20}),
        ("hist_gbdt", None, {"max_iter": 10, "max_leaf_nodes": 5}),
        ("xgboost", "xgboost", {}),
    ],
)
def test_model_families_fit_and_predict_probabilities(
    model_type: str,
    dependency: str | None,
    model_kwargs: dict[str, int],
) -> None:
    if dependency is not None:
        pytest.importorskip(dependency)

    model = BaselineModel(
        model_type=model_type,
        class_weight="none",
        n_estimators=5,
        max_depth=2,
        **model_kwargs,
    )
    X = [[-2.0], [-1.0], [1.0], [2.0], [-1.5], [1.5]]
    y = [0, 0, 1, 1, 0, 1]

    model.fit(X, y)
    probabilities = model.predict_proba(X)

    assert len(probabilities) == len(y)
    assert all(0.0 <= float(value) <= 1.0 for value in probabilities)


def test_hist_gbdt_uses_configured_estimators_and_learning_rate() -> None:
    model = BaselineModel(model_type="hist_gbdt", n_estimators=7, learning_rate=0.03)
    model.fit([[0.0], [1.0], [2.0], [3.0]], [0, 0, 1, 1])

    assert model._model.max_iter == 7
    assert model._model.learning_rate == pytest.approx(0.03)


def test_lightgbm_public_prediction_before_fit() -> None:
    pytest.importorskip("lightgbm")

    model = BaselineModel(model_type="lightgbm")

    assert model.predict_proba([[0.0]]).tolist() == [0.0]


@pytest.mark.parametrize(
    ("model_type", "dependency"),
    [
        ("lightgbm", "lightgbm"),
        ("logistic", None),
        ("sgd", None),
        ("hist_gbdt", None),
        ("xgboost", "xgboost"),
    ],
)
def test_model_families_reject_unsupported_parameters(
    model_type: str,
    dependency: str | None,
) -> None:
    if dependency is not None:
        pytest.importorskip(dependency)

    with pytest.raises(ValueError, match=model_type):
        BaselineModel(model_type=model_type, unsupported_family_parameter=True)
