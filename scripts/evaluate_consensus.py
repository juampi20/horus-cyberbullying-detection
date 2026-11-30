"""A-03, A-04 y A-06: consenso ponderado sin fuga y su evaluacion en el conjunto de prueba.

Requiere haber corrido train_models.py. Reutiliza la regla de consenso del backend.
Uso: python scripts/evaluate_consensus.py
"""

from __future__ import annotations

import importlib.util
import sys

import numpy as np
import pandas as pd
from common import MODELS_DIR, OUT_DIR, ROOT, SEED, write_json
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# Se carga por ruta para no importar app.services, que arrastra FastAPI y spaCy.
sys.path.insert(0, str(ROOT / "backend"))
_spec = importlib.util.spec_from_file_location(
    "backend_consensus", ROOT / "backend" / "app" / "services" / "consensus.py"
)
if _spec is None or _spec.loader is None:
    raise SystemExit("No se encontro backend/app/services/consensus.py")
_consensus = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_consensus)
classify_consensus = _consensus.classify_consensus
f1_weights = _consensus.f1_weights
UNCERTAINTY_MARGIN = _consensus.UNCERTAINTY_MARGIN
WEIGHT_AMPLIFICATION = _consensus.WEIGHT_AMPLIFICATION

AMPLIFICATIONS = [1.0, 2.0, 3.0, 5.0, 8.0, 10.0]
MARGINS = [0.0, 0.025, 0.05, 0.1, 0.15, 0.2]
BEST_SINGLE = "Random Forest"
BATCH_PER_CLASS = 150


def scores(y_true, y_pred) -> dict:
    return {
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def weighted_share(votes: pd.DataFrame, weights: dict[str, float]) -> np.ndarray:
    """Proporcion ponderada de votos a favor de ciberacoso, por fila."""
    w = np.array([weights[m] for m in votes.columns])
    return votes.to_numpy() @ w / w.sum()


def evaluate_consensus(labels, share, margin) -> tuple[dict, np.ndarray]:
    verdicts = np.array([classify_consensus(s, margin) for s in share])
    covered = verdicts != "Uncertain"
    pred = (verdicts[covered] == "Bullying").astype(int)
    return {
        "coverage_pct": round(covered.mean() * 100, 2),
        "uncertain_pct": round((~covered).mean() * 100, 2),
        "covered_rows": int(covered.sum()),
        **(scores(labels[covered], pred) if covered.any() else {}),
    }, covered


def sensitivity(labels, votes, f1_by_model) -> list[dict]:
    rows = []
    for amp in AMPLIFICATIONS:
        share = weighted_share(votes, f1_weights(f1_by_model, amplification=amp))
        for margin in MARGINS:
            result, _ = evaluate_consensus(labels, share, margin)
            result.pop("confusion_matrix", None)
            rows.append({"amplification": amp, "margin": margin, **result})
    return rows


def main() -> None:
    results = pd.read_csv(MODELS_DIR / "models_results.csv").set_index("Model")
    models = list(results.index)
    test = pd.read_csv(OUT_DIR / "test_predictions.csv")
    oof = pd.read_csv(OUT_DIR / "oof_predictions.csv")
    y_test, y_oof = test["label"].to_numpy(), oof["label"].to_numpy()

    oof_f1 = results["F1_OOF"].to_dict()
    test_f1 = results["F1"].to_dict()
    weights = f1_weights(oof_f1, amplification=WEIGHT_AMPLIFICATION)
    share = weighted_share(test[models], weights)
    consensus, covered = evaluate_consensus(y_test, share, UNCERTAINTY_MARGIN)

    majority = (test[models].sum(axis=1) > len(models) / 2).astype(int).to_numpy()
    best = test[BEST_SINGLE].to_numpy()

    # A-06: lote balanceado tomado solo del conjunto de prueba.
    rng = np.random.default_rng(SEED)
    batch_idx = np.concatenate(
        [rng.choice(np.flatnonzero(y_test == c), BATCH_PER_CLASS, replace=False) for c in (1, 0)]
    )
    batch = test.iloc[batch_idx]
    batch_rows = []
    for m in models:
        pred = batch[m].to_numpy()
        is_bully = batch["label"].to_numpy() == 1
        batch_rows.append(
            {
                "model": m,
                "bullying_detected_pct": round((pred[is_bully] == 1).mean() * 100, 1),
                "not_bullying_correct_pct": round((pred[~is_bully] == 0).mean() * 100, 1),
                "accuracy_pct": round((pred == batch["label"].to_numpy()).mean() * 100, 1),
            }
        )
    batch[["text_id", "label"]].to_csv(OUT_DIR / "test_sample_ids.csv", index=False)

    path = write_json(
        "evaluate_consensus.json",
        {
            "weights_source": "F1 out-of-fold en entrenamiento (5 pliegues)",
            "amplification": WEIGHT_AMPLIFICATION,
            "margin": UNCERTAINTY_MARGIN,
            "weights_oof": {m: round(w, 4) for m, w in weights.items()},
            "weights_leaky_test_f1": {
                m: round(w, 4) for m, w in f1_weights(test_f1, WEIGHT_AMPLIFICATION).items()
            },
            "test_rows": len(test),
            "weighted_consensus": consensus,
            "best_single_full_test": {"model": BEST_SINGLE, **scores(y_test, best)},
            "best_single_on_consensus_covered": scores(y_test[covered], best[covered]),
            "majority_vote_full_test": scores(y_test, majority),
            "majority_vote_on_consensus_covered": scores(y_test[covered], majority[covered]),
            "sensitivity_test": sensitivity(y_test, test[models], oof_f1),
            "sensitivity_oof_train": sensitivity(y_oof, oof[models], oof_f1),
            "a06_test_sample": {"per_class": BATCH_PER_CLASS, "seed": SEED, "models": batch_rows},
        },
    )
    print(f"Escrito {path}")


if __name__ == "__main__":
    main()
