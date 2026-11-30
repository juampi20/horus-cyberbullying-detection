"""V-02: latencia p50/p95 por endpoint del backend, en proceso y sin red.

La traduccion se reemplaza por una identidad para medir solo normalizacion e inferencia.
En produccion cada request suma la latencia del proveedor de traduccion.
Uso (desde backend/, con las dependencias del backend):
  python ../scripts/measure_latency.py
"""

from __future__ import annotations

import platform
import sys
import time

import numpy as np
import pandas as pd
from common import PROCESSED_PATH, ROOT, SEED, TEST_SIZE, deduplicate, write_json
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(ROOT / "backend"))
from starlette.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from app.services.translation import TranslationResult, get_translation_service  # noqa: E402

N_REQUESTS = 200
WARMUP = 10
PREFIX = "/api/v1/classification"
PREDICT_MODELS = ["random_forest", "logistic_regression", "neural_network"]


class IdentityTranslator:
    async def translate(self, text: str) -> TranslationResult:
        return TranslationResult(text=text, used_fallback=False, provider="identity")


def sample_texts() -> list[str]:
    clean, _ = deduplicate(pd.read_csv(PROCESSED_PATH))
    _, test = train_test_split(
        clean, test_size=TEST_SIZE, random_state=SEED, stratify=clean["label"]
    )
    texts = test["text"].sample(N_REQUESTS, random_state=SEED).astype(str)
    return [t[:500] for t in texts if t.strip()]


def measure(client: TestClient, method: str, path: str, bodies: list[dict | None]) -> dict:
    for body in bodies[:WARMUP]:
        client.request(method, path, json=body)
    times, statuses = [], []
    for body in bodies:
        started = time.perf_counter()
        response = client.request(method, path, json=body)
        times.append((time.perf_counter() - started) * 1000)
        statuses.append(response.status_code)
    return {
        "requests": len(times),
        "status_codes": {str(s): statuses.count(s) for s in sorted(set(statuses))},
        "p50_ms": round(float(np.percentile(times, 50)), 2),
        "p95_ms": round(float(np.percentile(times, 95)), 2),
        "max_ms": round(float(np.max(times)), 2),
    }


def main() -> None:
    texts = sample_texts()
    app.dependency_overrides[get_translation_service] = IdentityTranslator
    results: dict = {}
    with TestClient(app) as client:
        no_body: list[dict | None] = [None] * len(texts)
        results["GET /healthcheck"] = measure(client, "GET", f"{PREFIX}/healthcheck", no_body)
        results["GET /info"] = measure(client, "GET", f"{PREFIX}/info", no_body)
        for model in PREDICT_MODELS:
            bodies: list[dict | None] = [{"model": model, "text": t} for t in texts]
            results[f"POST /predict ({model})"] = measure(
                client, "POST", f"{PREFIX}/predict", bodies
            )
        results["POST /compare (7 modelos)"] = measure(
            client, "POST", f"{PREFIX}/compare", [{"text": t} for t in texts]
        )
    path = write_json(
        "measure_latency.json",
        {
            "scope": "TestClient en proceso, traduccion reemplazada por identidad",
            "texts": f"{len(texts)} textos del conjunto de prueba de a02 (semilla {SEED})",
            "warmup_requests": WARMUP,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": sys.version.split()[0],
            "endpoints": results,
        },
    )
    print(f"Escrito {path}")


if __name__ == "__main__":
    main()
