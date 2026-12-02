import time
from pathlib import Path

import pytest

from app.services.metrics import metrics_service
from app.services.translation import TranslationProvider, TranslationService

PREDICT_URL = "/api/v1/classification/predict"
COMPARE_URL = "/api/v1/classification/compare"
INFO_URL = "/api/v1/classification/info"


class SlowTranslator:
    def __init__(self, source="auto", target="en"):
        pass

    def translate(self, text):
        time.sleep(0.5)
        return "translated text"


class FailingTranslator:
    def __init__(self, source="auto", target="en"):
        pass

    def translate(self, text):
        raise RuntimeError("boom")


class StubTranslator:
    def __init__(self, source="auto", target="en"):
        pass

    def translate(self, text):
        return "translated text"


def _fail_xgboost(monkeypatch):
    from app.api.models import model_manager

    original_predict = model_manager.predict

    def flaky_predict(text, model_name):
        if model_name == "xgboost":
            raise RuntimeError("boom")
        return original_predict(text, model_name)

    monkeypatch.setattr(model_manager, "predict", flaky_predict)


@pytest.mark.parametrize("url", ["/healthcheck", "/api/v1/classification/healthcheck"])
def test_healthcheck_reports_healthy(client, url):
    resp = client.get(url)
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert data["models_loaded"] == 7
    assert data["missing_models"] is None


@pytest.mark.parametrize(
    ("prediction", "proba", "category", "confidence"),
    [
        (1, [[0.15, 0.85]], "Bullying", 0.85),
        (0, [[0.9, 0.1]], "Not Bullying", 0.1),
    ],
)
def test_predict_maps_model_output(client, monkeypatch, prediction, proba, category, confidence):
    from app.api.models import model_manager

    model = model_manager._models["xgboost"]["model"]
    monkeypatch.setattr(model, "predict", lambda X: [prediction])
    monkeypatch.setattr(model, "predict_proba", lambda X: proba)

    resp = client.post(PREDICT_URL, json={"model": "xgboost", "text": "you are worthless"})
    assert resp.status_code == 200
    data = resp.json()
    assert set(data.keys()) == {
        "category",
        "confidence",
        "inference_time_ms",
        "model_version",
        "text_analyzed",
        "used_fallback",
        "translation_provider",
    }
    assert data["category"] == category
    # La confianza es P(clase 1), no la probabilidad de la clase elegida.
    assert data["confidence"] == confidence
    assert data["inference_time_ms"] >= 0
    assert len(data["model_version"]) == 8
    assert len(data["text_analyzed"]) > 0
    assert data["used_fallback"] is False
    assert data["translation_provider"] == "google"


@pytest.mark.parametrize(
    ("url", "payload", "status"),
    [
        pytest.param(PREDICT_URL, {"model": "xgboost", "text": "a" * 501}, 422, id="predict-501"),
        pytest.param(PREDICT_URL, {"model": "xgboost", "text": "a" * 500}, 200, id="predict-500"),
        pytest.param(PREDICT_URL, {"model": "xgboost", "text": ""}, 422, id="predict-empty"),
        pytest.param(PREDICT_URL, {"model": "xgboost", "text": "   "}, 422, id="predict-blank"),
        pytest.param(
            PREDICT_URL, {"model": "does_not_exist", "text": "hello"}, 422, id="unknown-model"
        ),
        pytest.param(COMPARE_URL, {"text": "a" * 501}, 422, id="compare-501"),
        pytest.param(COMPARE_URL, {"text": ""}, 422, id="compare-empty"),
    ],
)
def test_input_validation_boundary(client, url, payload, status):
    assert client.post(url, json=payload).status_code == status


def test_predict_missing_model_503(client_without_xgboost):
    resp = client_without_xgboost.post(PREDICT_URL, json={"model": "xgboost", "text": "hello"})
    assert resp.status_code == 503


@pytest.mark.parametrize(
    ("url", "payload", "translator", "timeout", "detail"),
    [
        pytest.param(
            PREDICT_URL,
            {"model": "xgboost", "text": "hello"},
            SlowTranslator,
            0.1,
            "timeout",
            id="predict-timeout",
        ),
        pytest.param(
            COMPARE_URL,
            {"text": "hello"},
            FailingTranslator,
            10.0,
            "unavailable",
            id="compare-error",
        ),
    ],
)
def test_translation_failure_returns_503(
    client, monkeypatch, url, payload, translator, timeout, detail
):
    monkeypatch.setattr(
        "app.services.translation.translation_service",
        TranslationService(
            translator_providers=[TranslationProvider(name="google", factory=lambda: translator())],
            timeout=timeout,
        ),
    )

    resp = client.post(url, json=payload)
    assert resp.status_code == 503
    assert detail in resp.json()["detail"].lower()


def test_compare_returns_seven_votes_and_consensus(client):
    resp = client.post(COMPARE_URL, json={"text": "you are worthless"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["failed_models"] == []
    assert len(body["text_analyzed"]) > 0
    assert body["translation_provider"] == "google"
    results = body["results"]
    expected_models = {
        "gradient_boosting",
        "logistic_regression",
        "multinomial_naive_bayes",
        "neural_network",
        "random_forest",
        "support_vector_machine_(linear_kernel)",
        "xgboost",
    }
    for result in results:
        assert set(result.keys()) == {
            "model",
            "category",
            "confidence",
            "inference_time_ms",
            "model_version",
        }
    assert {result["model"] for result in results} == expected_models

    consensus = body["consensus"]
    assert consensus["verdict"] == "Bullying"
    assert consensus["weighted_share"] == 1.0
    assert consensus["agreement_pct"] == 100.0
    assert consensus["margin"] == 0.05
    assert consensus["weight_source"] == "f1_oof"
    assert set(consensus["weights"]) == expected_models


def test_compare_used_fallback_true(client, monkeypatch):
    monkeypatch.setattr(
        "app.services.translation.translation_service",
        TranslationService(
            translator_providers=[
                TranslationProvider(name="deepl", factory=lambda: FailingTranslator()),
                TranslationProvider(name="google", factory=lambda: StubTranslator()),
            ],
            timeout=10.0,
        ),
    )

    resp = client.post(COMPARE_URL, json={"text": "you are worthless"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["used_fallback"] is True
    assert body["translation_provider"] == "google"
    assert len(body["text_analyzed"]) > 0


def test_compare_survives_model_failure(client, monkeypatch):
    _fail_xgboost(monkeypatch)
    resp = client.post(COMPARE_URL, json={"text": "you are worthless"})
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["results"]) == 6
    assert body["failed_models"] == ["xgboost"]
    assert "xgboost" not in body["consensus"]["weights"]
    assert len(body["consensus"]["weights"]) == 6


def test_info_reports_metrics_with_f1_oof(client):
    resp = client.get(INFO_URL)
    assert resp.status_code == 200
    body = resp.json()
    assert "XGBoost" in body
    for metric in ("precision", "recall", "f1", "accuracy"):
        assert metric in body["XGBoost"]
    assert 0 < body["Random Forest"]["f1_oof"] <= 1


def test_info_missing_csv_500(client, monkeypatch):
    monkeypatch.setattr(metrics_service, "_metrics_path", Path("/nonexistent/models_results.csv"))
    resp = client.get(INFO_URL)
    assert resp.status_code == 500


def test_compare_without_metrics_returns_results_and_null_consensus(client, monkeypatch):
    monkeypatch.setattr(metrics_service, "_metrics_path", Path("/nonexistent/models_results.csv"))
    resp = client.post(COMPARE_URL, json={"text": "you are worthless"})
    assert resp.status_code == 200
    assert len(resp.json()["results"]) == 7
    assert resp.json()["consensus"] is None
