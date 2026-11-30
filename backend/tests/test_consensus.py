"""Unit tests for the consensus rule in app/services/consensus.py."""

from __future__ import annotations

import pytest

from app.services.consensus import (
    build_consensus,
    classify_consensus,
    compute_consensus,
    compute_weighted_consensus,
    f1_weights,
)

# ---------------------------------------------------------------------------
# compute_consensus
# ---------------------------------------------------------------------------


def test_compute_consensus_all_bullying() -> None:
    results = [{"model": f"m{i}", "category": "Bullying"} for i in range(7)]
    votes, majority, pct = compute_consensus(results)
    assert votes == 7
    assert majority == "Bullying"
    assert pct == 100.0


def test_compute_consensus_all_not_bullying() -> None:
    results = [{"model": f"m{i}", "category": "Not Bullying"} for i in range(7)]
    votes, majority, pct = compute_consensus(results)
    assert votes == 0
    assert majority == "Not Bullying"
    assert pct == 100.0


def test_compute_consensus_split() -> None:
    results = [{"model": "m0", "category": "Bullying"}] * 4 + [
        {"model": f"m{i}", "category": "Not Bullying"} for i in range(1, 4)
    ]
    votes, majority, pct = compute_consensus(results)
    assert votes == 4
    assert majority == "Bullying"
    assert abs(pct - 57.14) < 0.1


def test_compute_consensus_empty() -> None:
    votes, majority, pct = compute_consensus([])
    assert votes == 0
    assert majority == "Not Bullying"
    assert pct == 0.0


def test_compute_consensus_exact_half_tie_resolves_bullying() -> None:
    results = [{"model": f"m{i}", "category": "Bullying"} for i in range(3)] + [
        {"model": f"n{i}", "category": "Not Bullying"} for i in range(3)
    ]
    votes, majority, pct = compute_consensus(results)
    assert votes == 3
    assert majority == "Bullying"
    assert pct == 50.0


# ---------------------------------------------------------------------------
# compute_weighted_consensus
# ---------------------------------------------------------------------------


def test_weighted_consensus_all_bullying() -> None:
    results = [{"model": f"m{i}", "category": "Bullying"} for i in range(7)]
    weights = {f"m{i}": 0.5 + i * 0.05 for i in range(7)}
    score, majority, pct = compute_weighted_consensus(results, weights)
    assert score == 1.0
    assert majority == "Bullying"
    assert pct == 100.0


def test_weighted_consensus_all_not_bullying() -> None:
    results = [{"model": f"m{i}", "category": "Not Bullying"} for i in range(7)]
    weights = {f"m{i}": 0.5 + i * 0.05 for i in range(7)}
    score, majority, pct = compute_weighted_consensus(results, weights)
    assert score == 0.0
    assert majority == "Not Bullying"
    assert pct == 100.0


def test_weighted_consensus_high_f1_bullying_dominates() -> None:
    results = [{"model": "random_forest", "category": "Bullying"}] + [
        {"model": f"low{i}", "category": "Not Bullying"} for i in range(6)
    ]
    weights = {"random_forest": 0.832}
    weights.update({f"low{i}": 0.10 for i in range(6)})
    score, majority, pct = compute_weighted_consensus(results, weights)
    assert 0.0 < score < 1.0
    assert majority == "Bullying"
    assert abs(pct - 600 / 7) < 0.1


def test_weighted_consensus_high_f1_not_bullying_dominates() -> None:
    results = [{"model": "random_forest", "category": "Not Bullying"}] + [
        {"model": f"low{i}", "category": "Bullying"} for i in range(6)
    ]
    weights = {"random_forest": 0.832}
    weights.update({f"low{i}": 0.10 for i in range(6)})
    score, majority, pct = compute_weighted_consensus(results, weights)
    assert 0.0 < score < 1.0
    assert majority == "Not Bullying"
    assert abs(pct - 600 / 7) < 0.1


def test_weighted_consensus_missing_weight_uses_zero() -> None:
    results = [
        {"model": "known", "category": "Bullying"},
        {"model": "unknown", "category": "Not Bullying"},
    ]
    weights = {"known": 0.8}
    score, majority, pct = compute_weighted_consensus(results, weights)
    assert score == 1.0
    assert majority == "Bullying"
    assert pct == 50.0


def test_weighted_consensus_empty() -> None:
    score, majority, pct = compute_weighted_consensus([], {"m0": 0.5})
    assert score == 0.0
    assert majority == "Not Bullying"
    assert pct == 0.0


def test_weighted_consensus_all_weights_missing_returns_not_bullying() -> None:
    results = [
        {"model": "known", "category": "Bullying"},
        {"model": "unknown", "category": "Not Bullying"},
    ]
    score, majority, pct = compute_weighted_consensus(results, {})
    assert score == 0.0
    assert majority == "Not Bullying"
    assert pct == 0.0


# ---------------------------------------------------------------------------
# f1_weights
# ---------------------------------------------------------------------------


def test_f1_weights_mejor_modelo_pesa_amplificacion_veces_el_peor() -> None:
    scores = {"peor": 0.78, "medio": 0.80, "mejor": 0.83}
    weights = f1_weights(scores, amplification=4.0)
    assert weights["peor"] == 1.0
    assert weights["mejor"] == 4.0
    assert 1.0 < weights["medio"] < 4.0


def test_f1_weights_conserva_orden_monotono() -> None:
    scores = {"a": 0.78, "b": 0.80, "c": 0.83, "d": 0.79}
    weights = f1_weights(scores)
    ordered_names = sorted(weights, key=weights.get, reverse=True)
    assert ordered_names == ["c", "b", "d", "a"]


def test_f1_weights_f1s_identicos_pesan_igual() -> None:
    scores = {"a": 0.81, "b": 0.81, "c": 0.81}
    weights = f1_weights(scores, amplification=5.0)
    assert weights == {"a": 1.0, "b": 1.0, "c": 1.0}


def test_f1_weights_vacio_devuelve_vacio() -> None:
    assert f1_weights({}) == {}


# ---------------------------------------------------------------------------
# classify_consensus
# ---------------------------------------------------------------------------


def test_classify_consensus_clear_bullying() -> None:
    assert classify_consensus(0.6) == "Bullying"


def test_classify_consensus_clear_not_bullying() -> None:
    assert classify_consensus(0.4) == "Not Bullying"


def test_classify_consensus_near_boundary_high() -> None:
    assert classify_consensus(0.52) == "Uncertain"


def test_classify_consensus_near_boundary_low() -> None:
    assert classify_consensus(0.48) == "Uncertain"


def test_classify_consensus_exact_decision_boundary() -> None:
    assert classify_consensus(0.5) == "Uncertain"


def test_classify_consensus_upper_boundary() -> None:
    assert classify_consensus(0.55) == "Uncertain"


def test_classify_consensus_lower_boundary() -> None:
    assert classify_consensus(0.45) == "Uncertain"


def test_classify_consensus_just_outside_band() -> None:
    assert classify_consensus(0.5501) == "Bullying"
    assert classify_consensus(0.4499) == "Not Bullying"


def test_classify_consensus_custom_margin() -> None:
    assert classify_consensus(0.53, margin=0.1) == "Uncertain"
    assert classify_consensus(0.61, margin=0.1) == "Bullying"
    assert classify_consensus(0.39, margin=0.1) == "Not Bullying"
    assert classify_consensus(0.4, margin=0.1) == "Uncertain"


METRICS = {
    "Random Forest": {"f1": 0.70, "f1_oof": 0.90},
    "Logistic Regression": {"f1": 0.90, "f1_oof": 0.80},
    "Multinomial Naive Bayes": {"f1": 0.80, "f1_oof": 0.70},
}


def _vote(model: str, category: str) -> dict[str, str]:
    return {"model": model, "category": category}


def test_build_consensus_weights_come_from_f1_oof_not_test_f1() -> None:
    models = ("random_forest", "logistic_regression", "multinomial_naive_bayes")
    consensus = build_consensus([_vote(m, "Bullying") for m in models], METRICS)
    assert consensus["weights"] == pytest.approx(
        {"random_forest": 5.0, "logistic_regression": 3.0, "multinomial_naive_bayes": 1.0}
    )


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


def test_build_consensus_scales_weights_over_all_models_with_metrics() -> None:
    consensus = build_consensus([_vote("logistic_regression", "Bullying")], METRICS)
    assert consensus["weights"] == pytest.approx({"logistic_regression": 3.0})


def test_build_consensus_ignores_models_without_metrics() -> None:
    votes = [_vote("random_forest", "Not Bullying"), _vote("xgboost", "Bullying")]
    consensus = build_consensus(votes, METRICS)
    assert "xgboost" not in consensus["weights"]
    assert consensus["verdict"] == "Not Bullying"
