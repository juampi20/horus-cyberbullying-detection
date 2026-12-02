"""Unit tests for the consensus rule in app/services/consensus.py."""

from __future__ import annotations

import pytest

from app.services.consensus import (
    build_consensus,
    classify_consensus,
    compute_weighted_consensus,
    f1_weights,
)

METRICS = {
    "Random Forest": {"f1": 0.70, "f1_oof": 0.90},
    "Logistic Regression": {"f1": 0.90, "f1_oof": 0.80},
    "Multinomial Naive Bayes": {"f1": 0.80, "f1_oof": 0.70},
}


def _vote(model: str, category: str) -> dict[str, str]:
    return {"model": model, "category": category}


@pytest.mark.parametrize(
    ("results", "weights"),
    [
        pytest.param([], {"m0": 0.5}, id="no-results"),
        pytest.param(
            [_vote("known", "Bullying"), _vote("unknown", "Not Bullying")],
            {},
            id="all-weights-missing",
        ),
    ],
)
def test_weighted_consensus_degenerate_inputs(
    results: list[dict[str, str]], weights: dict[str, float]
) -> None:
    score, majority, pct = compute_weighted_consensus(results, weights)
    assert score == 0.0
    assert majority == "Not Bullying"
    assert pct == 0.0


def test_f1_weights_mejor_modelo_pesa_amplificacion_veces_el_peor() -> None:
    scores = {"peor": 0.78, "medio": 0.80, "mejor": 0.83}
    weights = f1_weights(scores, amplification=4.0)
    assert weights["peor"] == 1.0
    assert weights["mejor"] == 4.0
    assert 1.0 < weights["medio"] < 4.0


@pytest.mark.parametrize(
    ("share", "margin", "expected"),
    [
        (0.4499, 0.05, "Not Bullying"),
        (0.45, 0.05, "Uncertain"),
        (0.5, 0.05, "Uncertain"),
        (0.55, 0.05, "Uncertain"),
        (0.5501, 0.05, "Bullying"),
        (0.39, 0.1, "Not Bullying"),
        (0.4, 0.1, "Uncertain"),
        (0.61, 0.1, "Bullying"),
    ],
)
def test_classify_consensus_band(share: float, margin: float, expected: str) -> None:
    assert classify_consensus(share, margin=margin) == expected


@pytest.mark.parametrize(
    ("votes", "expected_weights", "expected_verdict"),
    [
        pytest.param(
            [
                _vote(m, "Bullying")
                for m in ("random_forest", "logistic_regression", "multinomial_naive_bayes")
            ],
            {"random_forest": 5.0, "logistic_regression": 3.0, "multinomial_naive_bayes": 1.0},
            "Bullying",
            id="weights-from-f1-oof-not-test-f1",
        ),
        pytest.param(
            [_vote("logistic_regression", "Bullying")],
            {"logistic_regression": 3.0},
            "Bullying",
            id="scale-over-all-models-with-metrics",
        ),
        pytest.param(
            [_vote("random_forest", "Not Bullying"), _vote("xgboost", "Bullying")],
            {"random_forest": 5.0},
            "Not Bullying",
            id="models-without-metrics-do-not-vote",
        ),
    ],
)
def test_build_consensus_weights(
    votes: list[dict[str, str]], expected_weights: dict[str, float], expected_verdict: str
) -> None:
    consensus = build_consensus(votes, METRICS)
    assert consensus["weights"] == pytest.approx(expected_weights)
    assert consensus["verdict"] == expected_verdict


def test_build_consensus_maps_display_names_to_model_keys() -> None:
    votes = [
        _vote("random_forest", "Bullying"),
        _vote("logistic_regression", "Not Bullying"),
        _vote("multinomial_naive_bayes", "Not Bullying"),
    ]
    consensus = build_consensus(votes, METRICS)
    assert consensus["weighted_share"] == pytest.approx(5.0 / 9.0)
    assert consensus["verdict"] == "Bullying"
    assert round(consensus["agreement_pct"], 2) == 66.67


def test_build_consensus_returns_uncertain_inside_band() -> None:
    votes = [_vote("random_forest", "Bullying"), _vote("logistic_regression", "Not Bullying")]
    metrics = {name: {"f1": 0.8, "f1_oof": 0.8} for name in METRICS}
    consensus = build_consensus(votes, metrics)
    assert consensus["weighted_share"] == 0.5
    assert consensus["verdict"] == "Uncertain"
    assert consensus["margin"] == 0.05
