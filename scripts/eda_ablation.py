"""A-05: relectura del analisis exploratorio y ablacion de longitud y negacion.

Parte 1 reproduce las cifras del notebook 01_explore sobre el CSV completo.
Parte 2 recalcula las descripciones solo sobre el entrenamiento sin fuga (a02),
agrega una medida de solapamiento ponderada por frecuencia, la mediana y el maximo
de longitud, el log-odds y los terminos de identidad, y mide con modelos
cuanto aportan la longitud y la marca de negacion.

Uso: python scripts/eda_ablation.py
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pandas as pd
from common import N_FOLDS, PROCESSED_PATH, SEED, TEST_SIZE, deduplicate, write_json
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

IDF_TERMS = ["bully", "school", "fuck", "nazis", "naziism"]
COLLOQUIAL_TERMS = ["hate", "damn", "suck", "think", "know", "good"]
LENGTH_COLS = ["n_words", "n_chars"]
# Parametros de las celdas 13, 22 y 23 del notebook 01_explore.
TOP_WORDS = 20
LOG_ODDS_ALPHA = 0.5
LOG_ODDS_TOP = 15
IDENTITY_TERMS = ["muslim", "gay", "girl", "woman", "lesbian", "trans", "jew", "immigrant"]


def add_lengths(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["n_words"] = out["text_preprocessed"].str.split().map(len)
    out["n_chars"] = out["text_preprocessed"].str.len()
    return out


def describe(df: pd.DataFrame) -> dict:
    """Las mismas descripciones que el notebook 01_explore."""
    counters: dict[int, Counter[str]] = {c: Counter() for c in (0, 1)}
    for text, label in zip(df["text_preprocessed"], df["label"], strict=True):
        counters[label].update(text.split())
    vocab_0, vocab_1 = set(counters[0]), set(counters[1])
    shared = vocab_0 & vocab_1

    # Solapamiento ponderado: Jaccard sobre las distribuciones de frecuencia de cada clase.
    total = {c: sum(counters[c].values()) for c in (0, 1)}
    weighted_min = weighted_max = 0.0
    for term in vocab_0 | vocab_1:
        p0 = counters[0][term] / total[0]
        p1 = counters[1][term] / total[1]
        weighted_min += min(p0, p1)
        weighted_max += max(p0, p1)

    has_negation = (
        df["text_preprocessed"]
        .str.split()
        .map(lambda tokens: any(t.startswith("not_") for t in tokens))
    )
    return {
        "rows": len(df),
        "mean_words_by_class": df.groupby("label")["n_words"].mean().round(2).to_dict(),
        "pearson_label_n_words": round(float(df["label"].corr(df["n_words"])), 4),
        "pearson_label_n_chars": round(float(df["label"].corr(df["n_chars"])), 4),
        "vocabulary": {
            "class_0_terms": len(vocab_0),
            "class_1_terms": len(vocab_1),
            "union_terms": len(vocab_0 | vocab_1),
            "shared_terms": len(shared),
            "exclusive_terms": len(vocab_0 ^ vocab_1),
            "jaccard_types": round(len(shared) / len(vocab_0 | vocab_1), 4),
            "exclusive_share_of_types": round(len(vocab_0 ^ vocab_1) / len(vocab_0 | vocab_1), 4),
            "token_mass_in_shared_terms": {
                str(c): round(sum(counters[c][t] for t in shared) / total[c], 4) for c in (0, 1)
            },
            "weighted_jaccard_frequency": round(weighted_min / weighted_max, 4),
        },
        "negation_doc_pct_by_class": (has_negation.groupby(df["label"]).mean() * 100)
        .round(2)
        .to_dict(),
        "colloquial_terms_doc_pct_by_class": {
            term: {
                str(c): round(
                    float(
                        df.loc[df["label"] == c, "text_preprocessed"]
                        .str.split()
                        .map(lambda tokens, t=term: t in tokens)
                        .mean()
                        * 100
                    ),
                    2,
                )
                for c in (0, 1)
            }
            for term in COLLOQUIAL_TERMS
        },
    }


def describe_terms_and_length(df: pd.DataFrame) -> dict:
    """Mediana y maximo de longitud, palabras frecuentes, log-odds y terminos de identidad
    calculados como en el notebook 01_explore."""
    counters: dict[int, Counter[str]] = {c: Counter() for c in (0, 1)}
    for text, label in zip(df["text_preprocessed"], df["label"], strict=True):
        counters[label].update(text.split())
    total = {c: sum(counters[c].values()) for c in (0, 1)}

    def smoothed(c: int, term: str) -> float:
        # Mismo suavizado que el notebook, denominador incluido.
        return (counters[c][term] + LOG_ODDS_ALPHA) / (total[c] + LOG_ODDS_ALPHA)

    vocabulary = set(counters[0]) | set(counters[1])
    log_odds = {t: math.log(smoothed(1, t) / smoothed(0, t)) for t in vocabulary}
    # El desempate alfabetico fija el orden entre corridas, el notebook dependia del hash del set.
    ranked = sorted(log_odds, key=lambda t: (-log_odds[t], t))
    ranked_0 = sorted(log_odds, key=lambda t: (log_odds[t], t))

    def rows(terms: list[str]) -> list[dict]:
        return [
            {
                "token": t,
                "freq_class_0": counters[0][t],
                "freq_class_1": counters[1][t],
                "log_odds": round(log_odds[t], 3),
            }
            for t in terms
        ]

    identity = {}
    for term in IDENTITY_TERMS:
        mask = df["text_preprocessed"].str.contains(rf"\b{term}\b", regex=True)
        n_total = int(mask.sum())
        if n_total == 0:
            continue
        n_bullying = int((df.loc[mask, "label"] == 1).sum())
        identity[term] = {
            "texts_with_term": n_total,
            "texts_bullying": n_bullying,
            "pct_bullying": round(n_bullying / n_total * 100, 1),
        }

    words = df.groupby("label")["n_words"]
    return {
        "rows": len(df),
        "median_words_by_class": {str(k): float(v) for k, v in words.median().items()},
        "max_words_by_class": {str(k): int(v) for k, v in words.max().items()},
        "top_words_by_class": {
            str(c): [{"word": w, "count": n} for w, n in counters[c].most_common(TOP_WORDS)]
            for c in (0, 1)
        },
        "log_odds": {
            "alpha": LOG_ODDS_ALPHA,
            "formula": "ln(p1/p0), pc = (frec_c + alpha) / (total_tokens_c + alpha)",
            "top_class_1": rows(ranked[:LOG_ODDS_TOP]),
            "top_class_0": rows(ranked_0[:LOG_ODDS_TOP]),
        },
        "identity_terms": identity,
    }


def idf_reading(train_text: pd.Series) -> dict:
    """IDF de scikit-learn (smooth_idf) y la fraccion de documentos que implica."""
    vectorizer = TfidfVectorizer().fit(train_text)
    n_docs = len(train_text)
    doc_freq = (vectorizer.transform(train_text) > 0).sum(axis=0).A1
    rows = {}
    for term in IDF_TERMS:
        index = vectorizer.vocabulary_.get(term)
        if index is None:
            continue
        idf = float(vectorizer.idf_[index])
        rows[term] = {
            "idf": round(idf, 2),
            "doc_pct_from_idf": round(((1 + n_docs) / math.exp(idf - 1) - 1) / n_docs * 100, 2),
            "doc_pct_observed": round(doc_freq[index] / n_docs * 100, 2),
        }
    return {"train_docs": n_docs, "terms": rows}


def strip_negation(text: str) -> str:
    return " ".join(t.removeprefix("not_") for t in text.split())


def ablation_pipelines() -> dict[str, Pipeline]:
    def clf() -> LogisticRegression:
        return LogisticRegression(max_iter=1000, random_state=SEED)

    return {
        "length_only": Pipeline(
            [
                ("cols", ColumnTransformer([("len", StandardScaler(), LENGTH_COLS)])),
                ("classify", clf()),
            ]
        ),
        "tfidf": Pipeline(
            [
                ("cols", ColumnTransformer([("tfidf", TfidfVectorizer(), "text_preprocessed")])),
                ("classify", clf()),
            ]
        ),
        "tfidf_without_negation_mark": Pipeline(
            [
                ("cols", ColumnTransformer([("tfidf", TfidfVectorizer(), "text_no_negation")])),
                ("classify", clf()),
            ]
        ),
        "tfidf_plus_length": Pipeline(
            [
                (
                    "cols",
                    ColumnTransformer(
                        [
                            ("tfidf", TfidfVectorizer(), "text_preprocessed"),
                            ("len", StandardScaler(), LENGTH_COLS),
                        ]
                    ),
                ),
                ("classify", clf()),
            ]
        ),
    }


def ablation(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    y_train, y_test = train["label"], test["label"]
    positive_share = float(y_train.mean())
    results: dict = {
        "classifier": "LogisticRegression(max_iter=1000), mismo esquema que el modelo de la tesis",
        "majority_baseline": {
            "predicts": "1 para todos los textos",
            "f1_oof": round(f1_score(y_train, np.ones(len(y_train), dtype=int)), 4),
            "f1_test": round(f1_score(y_test, np.ones(len(y_test), dtype=int)), 4),
            "roc_auc_test": 0.5,
            "balanced_accuracy_test": 0.5,
            "train_positive_share": round(positive_share, 4),
        },
    }
    test_pred_tfidf = np.zeros(len(test), dtype=int)
    for name, pipeline in ablation_pipelines().items():
        print(f"[ablation] {name}")
        oof_proba = cross_val_predict(
            pipeline, train, y_train, cv=folds, n_jobs=N_FOLDS, method="predict_proba"
        )[:, 1]
        oof = (oof_proba > 0.5).astype(int)
        fold_f1 = [f1_score(y_train.iloc[te], oof[te]) for _, te in folds.split(train, y_train)]
        test_proba = pipeline.fit(train, y_train).predict_proba(test)[:, 1]
        test_pred = (test_proba > 0.5).astype(int)
        if name == "tfidf":
            test_pred_tfidf = test_pred
        results[name] = {
            "f1_oof": round(f1_score(y_train, oof), 4),
            "f1_oof_fold_std": round(float(np.std(fold_f1)), 4),
            "f1_test": round(f1_score(y_test, test_pred), 4),
            "roc_auc_oof": round(roc_auc_score(y_train, oof_proba), 4),
            "roc_auc_test": round(roc_auc_score(y_test, test_proba), 4),
            "balanced_accuracy_test": round(balanced_accuracy_score(y_test, test_pred), 4),
        }

    quartile = pd.qcut(test["n_words"], 4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop")
    by_quartile = {}
    for q in quartile.cat.categories:
        mask = (quartile == q).to_numpy()
        by_quartile[str(q)] = {
            "words_range": [int(test["n_words"][mask].min()), int(test["n_words"][mask].max())],
            "rows": int(mask.sum()),
            "positive_share": round(float(y_test[mask].mean()), 4),
            "f1_tfidf": round(f1_score(y_test[mask], test_pred_tfidf[mask]), 4),
        }
    results["tfidf_test_f1_by_length_quartile"] = by_quartile
    return results


def load_split() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """CSV completo, entrenamiento y prueba con la misma particion que train_models.py."""
    df = add_lengths(pd.read_csv(PROCESSED_PATH))
    clean, _ = deduplicate(df)
    clean = add_lengths(clean)
    train, test = train_test_split(
        clean, test_size=TEST_SIZE, random_state=SEED, stratify=clean["label"]
    )
    return df, train, test


def main() -> None:
    df, train, test = load_split()
    train = train.assign(text_no_negation=train["text_preprocessed"].map(strip_negation))
    test = test.assign(text_no_negation=test["text_preprocessed"].map(strip_negation))

    path = write_json(
        "eda_ablation.json",
        {
            "reproduction_full_csv": describe(df),
            "corrected_train_only": describe(train),
            "idf_train_only": idf_reading(train["text_preprocessed"]),
            "ablation": ablation(train, test),
            "corrected_train_only_terms_and_length": describe_terms_and_length(train),
        },
    )
    print(f"Escrito {path}")


if __name__ == "__main__":
    main()
