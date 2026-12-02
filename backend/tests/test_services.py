"""Tests unitarios de la capa de servicios (app/services).

Se testea cada servicio de forma aislada, con el I/O mockeado (traductor fake y
CSV de tmp_path).
"""

import asyncio
from pathlib import Path

import pytest

from app.core.config import settings
from app.services.metrics import MetricsFileError, MetricsService
from app.services.translation import (
    TranslationProvider,
    TranslationService,
    TranslatorFactory,
    _deepl_factory,
)

VALID_CSV = (
    "Model,Precision,Recall,F1,Accuracy,F1_OOF\n"
    "XGBoost,0.908856183836819,0.7129835932752684,0.7990919409761634,0.7812384130515387,0.874\n"
)


class StubTranslator:
    def __init__(self, source="auto", target="en"):
        pass

    def translate(self, text: str) -> str:
        return f"translated {text}"


class FailingTranslator:
    def __init__(self, source="auto", target="en"):
        pass

    def translate(self, text: str) -> str:
        raise RuntimeError("boom")


def _factory_of(translator_cls: type) -> TranslatorFactory:
    return lambda: translator_cls()


def _factory_returning(text: str) -> TranslatorFactory:
    class FixedResponseTranslator:
        def __init__(self, source="auto", target="en"):
            pass

        def translate(self, inner_text: str) -> str:
            return text

    return _factory_of(FixedResponseTranslator)


@pytest.mark.parametrize(
    "first_factory",
    [
        pytest.param(_factory_of(FailingTranslator), id="exception"),
        # Bloqueo silencioso de Google: HTTP 200 con HTML de error
        pytest.param(
            _factory_returning(
                "Error 500 (Server Error)!!1500.That's an error."
                "There was an error. Please try again later."
            ),
            id="google-error-html",
        ),
        # MyMemory agotado: HTTP 200 con warning de limite diario
        pytest.param(
            _factory_returning(
                "MYMEMORY WARNING: YOU USED ALL AVAILABLE FREE TRANSLATIONS FOR TODAY."
                " Visit https://mymemory.translated.net/doc/usagelimits.php"
            ),
            id="mymemory-quota-warning",
        ),
        pytest.param(_factory_returning("Sorry..."), id="sorry"),
        pytest.param(_factory_returning("captcha verification required"), id="captcha"),
        pytest.param(_factory_returning("You reached the daily limit"), id="daily-limit"),
        pytest.param(_factory_returning("usage limit exceeded"), id="usage-limit"),
        pytest.param(_factory_returning("NO MATCH"), id="no-match"),
    ],
)
def test_translation_falls_back_to_next_provider(first_factory: TranslatorFactory) -> None:
    service = TranslationService(
        translator_providers=[
            TranslationProvider(name="primary", factory=first_factory),
            TranslationProvider(name="backup", factory=_factory_of(StubTranslator)),
        ],
        timeout=1.0,
    )
    result = asyncio.run(service.translate("hello"))
    assert result.text == "translated hello"
    assert result.used_fallback is True
    assert result.provider == "backup"


def test_deepl_provider_posts_to_official_api(monkeypatch) -> None:
    monkeypatch.setattr(settings, "DEEPL_API_KEY", "test-key")
    captured: dict = {}

    class FakeResponse:
        status_code = 200

        def json(self) -> dict:
            return {"translations": [{"text": "translated text"}]}

    def fake_post(url, headers, json, timeout):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        return FakeResponse()

    monkeypatch.setattr("app.services.translation.requests.post", fake_post)

    translator = _deepl_factory()
    assert translator.translate("hola") == "translated text"
    assert captured["url"] == "https://api-free.deepl.com/v2/translate"
    assert captured["headers"]["Authorization"] == "DeepL-Auth-Key test-key"


def test_metrics_service_ok(tmp_path) -> None:
    path = tmp_path / "metrics.csv"
    path.write_text(VALID_CSV)
    service = MetricsService(metrics_path=path)
    assert service.get_metrics()["XGBoost"] == {
        "precision": 0.908856183836819,
        "f1": 0.7990919409761634,
        "recall": 0.7129835932752684,
        "accuracy": 0.7812384130515387,
        "f1_oof": 0.874,
    }


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(None, id="file-not-found"),
        pytest.param(
            "Model,Precision,Recall,F1,Accuracy\nXGBoost,0.9,0.7,0.8,0.78\n",
            id="missing-f1-oof-column",
        ),
        pytest.param(
            "Model,Precision,Recall,F1,Accuracy\nXGBoost,not_a_number,0.7,0.8,0.9\n",
            id="non-numeric-value",
        ),
    ],
)
def test_metrics_service_invalid_file_raises(tmp_path, content: str | None) -> None:
    path = Path("/nonexistent/metrics.csv")
    if content is not None:
        path = tmp_path / "metrics.csv"
        path.write_text(content)
    with pytest.raises(MetricsFileError):
        MetricsService(metrics_path=path).get_metrics()
