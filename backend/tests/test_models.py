import pytest

from app.api.models import ModelManager
from app.core.constants import SUPPORTED_MODELS


def test_load_models_skips_corrupt_model(fake_models_dir, monkeypatch):
    def fake_load(path):
        if path.stem == "xgboost":
            raise ValueError("corrupt pickle")
        return object()

    monkeypatch.setattr("app.api.models.joblib.load", fake_load)

    manager = ModelManager()
    manager.load_models()

    assert manager.loaded_names == set(SUPPORTED_MODELS) - {"xgboost"}
    status = manager.health_status()
    assert status["status"] == "degraded"
    assert "xgboost" in status["missing_models"]


@pytest.mark.parametrize(
    "fake_models_dir, expected, expected_loaded, expected_missing",
    [
        pytest.param(list(SUPPORTED_MODELS), "healthy", len(SUPPORTED_MODELS), None, id="all"),
        pytest.param(
            list(SUPPORTED_MODELS[:-1]),
            "degraded",
            len(SUPPORTED_MODELS) - 1,
            [SUPPORTED_MODELS[-1]],
            id="one-missing",
        ),
        pytest.param([], "unhealthy", 0, list(SUPPORTED_MODELS), id="none"),
    ],
    indirect=["fake_models_dir"],
)
def test_health_status(fake_models_dir, fake_joblib, expected, expected_loaded, expected_missing):
    m = ModelManager()
    m.load_models()
    status = m.health_status()
    assert status["status"] == expected
    assert status["models_loaded"] == expected_loaded
    assert status["missing_models"] == expected_missing
