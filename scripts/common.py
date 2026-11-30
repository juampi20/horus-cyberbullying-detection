"""Rutas, carga de datos y modelos compartidos por los scripts de auditoria de la tesis."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "cyberbullying.csv"
PROCESSED_PATH = ROOT / "data" / "processed" / "cyberbullying_preprocessed.csv"
MODELS_DIR = ROOT / "backend" / "app" / "api" / "models"
OUT_DIR = ROOT / "reports"

SEED = 42  # semilla unica para particion, CV y modelos
TEST_SIZE = 0.2
N_FOLDS = 5


def model_path(name: str) -> Path:
    """Mismo esquema de nombres que usa el backend para cargar los .pkl."""
    return MODELS_DIR / f"{name.lower().replace(' ', '_')}.pkl"


def build_models() -> dict:
    """Los 7 clasificadores del notebook 03_train, con la semilla unificada."""
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC
    from xgboost import XGBClassifier

    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Support Vector Machine (Linear Kernel)": SVC(
            kernel="linear", probability=True, random_state=SEED
        ),
        "Random Forest": RandomForestClassifier(random_state=SEED, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
        "XGBoost": XGBClassifier(n_jobs=-1, random_state=SEED, eval_metric="logloss"),
        "Neural Network": MLPClassifier(
            hidden_layer_sizes=(150, 100, 50),
            activation="relu",
            solver="adam",
            max_iter=300,
            random_state=SEED,
            early_stopping=True,
        ),
    }


def deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Una fila por texto normalizado con etiqueta mayoritaria. Descarta los grupos empatados."""
    groups = df.groupby("text_preprocessed")["label"]
    votes = groups.agg(["size", "sum"])
    votes["positive_share"] = votes["sum"] / votes["size"]
    tied = votes["positive_share"] == 0.5
    contradictory = (votes["sum"] > 0) & (votes["sum"] < votes["size"])
    kept = votes[~tied]
    first_text = df.drop_duplicates("text_preprocessed").set_index("text_preprocessed")["text"]
    clean = pd.DataFrame(
        {
            "text": first_text.loc[kept.index].to_numpy(),
            "label": (kept["positive_share"] > 0.5).astype(int).to_numpy(),
            "text_preprocessed": kept.index.to_numpy(),
            "group_size": kept["size"].to_numpy(),
        }
    )
    stats = {
        "rows_in": len(df),
        "unique_texts": len(votes),
        "repeated_groups": int((votes["size"] > 1).sum()),
        "rows_in_repeated_groups": int(votes.loc[votes["size"] > 1, "size"].sum()),
        "contradictory_groups": int(contradictory.sum()),
        "rows_in_contradictory_groups": int(votes.loc[contradictory, "size"].sum()),
        "tied_groups_dropped": int(tied.sum()),
        "rows_in_tied_groups": int(votes.loc[tied, "size"].sum()),
        "contradictory_resolved_by_majority": int((contradictory & ~tied).sum()),
        "rows_out": len(clean),
        "label_distribution_out": {
            str(k): int(v) for k, v in clean["label"].value_counts().items()
        },
    }
    return clean, stats


def write_json(name: str, data: dict) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
