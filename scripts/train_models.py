"""A-02 y A-08: particion sin fuga, CV de 5 pliegues y reentrenamiento de los 7 modelos.

Pasos
1. Mide la fuga de la particion original (train_test_split 80/20, random_state=1, sin grupos).
2. Deduplica por texto normalizado (etiqueta mayoritaria, empates descartados).
3. Particion 80/20 estratificada sobre textos unicos y verificacion de interseccion vacia.
4. Predicciones out-of-fold (5 pliegues) en entrenamiento, ajuste final, prueba y latencia.
5. Reemplaza los .pkl del backend y models_results.csv (agrega F1_OOF).

Cada modelo se cachea en reports/models/ para poder retomar si el proceso se corta.
Uso: python scripts/train_models.py
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from common import (
    MODELS_DIR,
    N_FOLDS,
    OUT_DIR,
    PROCESSED_PATH,
    SEED,
    TEST_SIZE,
    build_models,
    deduplicate,
    model_path,
    write_json,
)
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

LATENCY_SAMPLE = 200
CACHE_DIR = OUT_DIR / "models"


def text_id(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8"), usedforsecurity=False).hexdigest()[:16]


def pipeline_for(model) -> Pipeline:
    return Pipeline([("tfidf", TfidfVectorizer()), ("classify", model)])


def metrics(y_true, y_pred) -> dict:
    return {
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred),
        "Accuracy": accuracy_score(y_true, y_pred),
    }


def original_split_leakage(df: pd.DataFrame) -> dict:
    """Cuantifica cuanto del conjunto de prueba original ya estaba en entrenamiento."""
    x_train, x_test, y_train, y_test = train_test_split(
        df["text_preprocessed"],
        df["label"],
        test_size=TEST_SIZE,
        random_state=1,
        stratify=df["label"],
    )
    train_labels = pd.DataFrame({"t": x_train, "y": y_train}).groupby("t")["y"].agg(set)
    in_train = x_test.isin(train_labels.index)
    label_seen = [
        y in train_labels[t] for t, y, seen in zip(x_test, y_test, in_train, strict=True) if seen
    ]
    return {
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "test_rows_with_text_in_train": int(in_train.sum()),
        "test_rows_with_text_in_train_pct": round(float(in_train.mean()) * 100, 2),
        "of_those_same_label_in_train": int(sum(label_seen)),
        "unique_test_texts_in_train": int(x_test[in_train].nunique()),
    }


def run_model(name, model, x_train, y_train, x_test, y_test, folds) -> dict:
    cache = CACHE_DIR / f"{model_path(name).stem}.json"
    if cache.exists() and model_path(name).exists():
        print(f"[cache] {name}")
        return json.loads(cache.read_text(encoding="utf-8"))

    print(f"[train] {name}")
    oof_model = clone(model)
    if name.startswith("Support Vector"):
        # predict() de SVC usa decision_function: probability no cambia las etiquetas OOF.
        oof_model.set_params(probability=False)
    started = time.perf_counter()
    oof_pred = cross_val_predict(
        pipeline_for(oof_model), x_train, y_train, cv=folds, n_jobs=N_FOLDS
    )
    oof_seconds = time.perf_counter() - started
    fold_f1 = [f1_score(y_train.iloc[te], oof_pred[te]) for _, te in folds.split(x_train, y_train)]

    pipeline = pipeline_for(clone(model))
    started = time.perf_counter()
    pipeline.fit(x_train, y_train)
    fit_seconds = time.perf_counter() - started

    started = time.perf_counter()
    test_pred = pipeline.predict(x_test)
    batch_seconds = time.perf_counter() - started
    test_proba = pipeline.predict_proba(x_test)[:, 1]

    sample = x_test.sample(LATENCY_SAMPLE, random_state=SEED).tolist()
    latencies = []
    for text in sample:
        started = time.perf_counter()
        pipeline.predict_proba([text])
        latencies.append((time.perf_counter() - started) * 1000)

    joblib.dump(pipeline, model_path(name))
    result = {
        "Model": name,
        **metrics(y_test, test_pred),
        "F1_OOF": f1_score(y_train, oof_pred),
        "F1_OOF_fold_mean": float(np.mean(fold_f1)),
        "F1_OOF_fold_std": float(np.std(fold_f1)),
        "confusion_matrix_test": confusion_matrix(y_test, test_pred).tolist(),
        "hyperparameters": {k: repr(v) for k, v in model.get_params().items()},
        "tfidf_vocabulary_size": len(pipeline.named_steps["tfidf"].vocabulary_),
        "oof_seconds": round(oof_seconds, 1),
        "fit_seconds": round(fit_seconds, 1),
        "test_batch_seconds": round(batch_seconds, 3),
        "latency_ms_p50": round(float(np.percentile(latencies, 50)), 3),
        "latency_ms_p95": round(float(np.percentile(latencies, 95)), 3),
        "oof_pred": oof_pred.tolist(),
        "test_pred": test_pred.tolist(),
        "test_proba": test_proba.round(6).tolist(),
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(result), encoding="utf-8")
    return result


def main() -> None:
    df = pd.read_csv(PROCESSED_PATH)
    leakage = original_split_leakage(df)
    clean, dedup_stats = deduplicate(df)

    train, test = train_test_split(
        clean, test_size=TEST_SIZE, random_state=SEED, stratify=clean["label"]
    )
    overlap = set(train["text_preprocessed"]) & set(test["text_preprocessed"])
    if overlap:
        raise SystemExit(f"{len(overlap)} textos normalizados en ambos conjuntos")

    baseline_path = OUT_DIR / "baseline_models_results.csv"
    if not baseline_path.exists():
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        pd.read_csv(MODELS_DIR / "models_results.csv").to_csv(baseline_path, index=False)

    x_train, y_train = train["text_preprocessed"], train["label"]
    x_test, y_test = test["text_preprocessed"], test["label"]
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    results = [
        run_model(name, model, x_train, y_train, x_test, y_test, folds)
        for name, model in build_models().items()
    ]

    columns = ["Model", "Precision", "Recall", "F1", "Accuracy", "F1_OOF"]
    pd.DataFrame([{c: r[c] for c in columns} for r in results]).to_csv(
        MODELS_DIR / "models_results.csv", index=False
    )

    pd.DataFrame(
        {"text_id": test["text_preprocessed"].map(text_id), "label": y_test.to_numpy()}
        | {r["Model"]: r["test_pred"] for r in results}
        | {f"{r['Model']} proba": r["test_proba"] for r in results}
    ).to_csv(OUT_DIR / "test_predictions.csv", index=False)
    pd.DataFrame(
        {"text_id": train["text_preprocessed"].map(text_id), "label": y_train.to_numpy()}
        | {r["Model"]: r["oof_pred"] for r in results}
    ).to_csv(OUT_DIR / "oof_predictions.csv", index=False)

    skip = {"oof_pred", "test_pred", "test_proba"}
    path = write_json(
        "train_models.json",
        {
            "seed": SEED,
            "original_split_leakage": leakage,
            "deduplication": dedup_stats,
            "new_split": {
                "train_rows": len(train),
                "test_rows": len(test),
                "train_labels": {str(k): int(v) for k, v in y_train.value_counts().items()},
                "test_labels": {str(k): int(v) for k, v in y_test.value_counts().items()},
                "normalized_text_overlap": len(overlap),
            },
            "models": [{k: v for k, v in r.items() if k not in skip} for r in results],
            "environment": {
                "python": sys.version.split()[0],
                "scikit_learn": sklearn.__version__,
                "xgboost": xgboost.__version__,
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "platform": platform.platform(),
                "processor": platform.processor(),
                "cpu_count": os.cpu_count(),
            },
        },
    )
    print(f"Escrito {path}")


if __name__ == "__main__":
    main()
