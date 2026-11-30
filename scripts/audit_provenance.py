"""A-01: huella del dataset crudo y conciliacion con el CSV normalizado.

Uso: python scripts/audit_provenance.py
"""

from __future__ import annotations

import hashlib
from collections import Counter

import pandas as pd
from common import PROCESSED_PATH, RAW_PATH, deduplicate, write_json


def main() -> None:
    raw_bytes = RAW_PATH.read_bytes()
    raw = pd.read_csv(RAW_PATH)
    processed = pd.read_csv(PROCESSED_PATH)

    # Filas del crudo que no llegaron al CSV normalizado (multiconjunto de texto + etiqueta).
    # El reescritor de CSV altera saltos de linea, por eso se comparan espacios colapsados.
    def squash(text: object) -> str:
        return " ".join(str(text).split())

    raw_pairs = Counter(
        (squash(t), lbl) for t, lbl in zip(raw.iloc[:, 0], raw.iloc[:, 1], strict=True)
    )
    kept_pairs = Counter(
        (squash(t), lbl) for t, lbl in zip(processed["text"], processed["label"], strict=True)
    )
    missing = raw_pairs - kept_pairs
    unexpected = kept_pairs - raw_pairs
    missing_labels = Counter(label for (_, label), n in missing.items() for _ in range(n))

    _, dedup_stats = deduplicate(processed)

    report = {
        "raw": {
            "file": RAW_PATH.name,
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "size_bytes": len(raw_bytes),
            "rows": len(raw),
            "columns": list(raw.columns),
            "label_distribution": {
                str(k): int(v) for k, v in raw.iloc[:, 1].value_counts().items()
            },
            "exact_duplicate_rows": int(raw.duplicated(keep=False).sum()),
            "rows_with_repeated_text": int(raw.iloc[:, 0].duplicated(keep=False).sum()),
        },
        "processed": {
            "file": PROCESSED_PATH.name,
            "sha256": hashlib.sha256(PROCESSED_PATH.read_bytes()).hexdigest(),
            "rows": len(processed),
            "label_distribution": {
                str(k): int(v) for k, v in processed["label"].value_counts().items()
            },
            "empty_text_preprocessed": int(processed["text_preprocessed"].isna().sum()),
        },
        "raw_to_processed": {
            "rows_dropped": sum(missing.values()),
            "rows_dropped_by_label": {str(k): v for k, v in missing_labels.items()},
            "rows_not_in_raw": sum(unexpected.values()),
            "drop_rule": "00_normalize descarta las filas cuyo text_preprocessed queda vacio",
        },
        "duplicates_after_normalize": dedup_stats,
    }
    path = write_json("audit_provenance.json", report)
    print(f"Escrito {path}")
    print(report["raw"]["sha256"], report["raw_to_processed"])


if __name__ == "__main__":
    main()
