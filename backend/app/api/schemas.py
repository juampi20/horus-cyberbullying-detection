from typing import Literal, get_args

from pydantic import BaseModel, Field, field_validator

from app.core.constants import SUPPORTED_MODELS

# mypy exige valores explicitos en Literal[...]; la lista se mantiene en sync con
# core.constants.SUPPORTED_MODELS y se valida en runtime con el assert de abajo.
MODEL_NAME = Literal[
    "gradient_boosting",
    "logistic_regression",
    "multinomial_naive_bayes",
    "neural_network",
    "random_forest",
    "support_vector_machine_(linear_kernel)",
    "xgboost",
]

assert set(get_args(MODEL_NAME)) == set(SUPPORTED_MODELS)  # noqa: S101


class Input(BaseModel):
    model: MODEL_NAME
    text: str = Field(..., max_length=500)

    @field_validator("text")
    @classmethod
    def text_not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be empty")
        return value


class ClassResponse(BaseModel):
    category: str
    confidence: float
    inference_time_ms: float
    model_version: str
    text_analyzed: str
    used_fallback: bool
    translation_provider: str


class CompareItem(BaseModel):
    text: str = Field(..., max_length=500)

    @field_validator("text")
    @classmethod
    def text_not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be empty")
        return value


class CompareResult(BaseModel):
    model: str
    category: str
    confidence: float
    inference_time_ms: float
    model_version: str


class ConsensusResult(BaseModel):
    verdict: Literal["Bullying", "Not Bullying", "Uncertain"]
    weighted_share: float = Field(..., ge=0, le=1)
    agreement_pct: float = Field(..., ge=0, le=100)
    margin: float
    weights: dict[str, float]
    weight_source: Literal["f1_oof"]


class CompareResponse(BaseModel):
    results: list[CompareResult]
    failed_models: list[str] = Field(default_factory=list)
    text_analyzed: str
    used_fallback: bool
    translation_provider: str
    # None si el archivo de metricas falta: los votos por modelo se devuelven igual.
    consensus: ConsensusResult | None = None


class HealthResponse(BaseModel):
    status: str
    models_loaded: int
    missing_models: list[str] | None = None
