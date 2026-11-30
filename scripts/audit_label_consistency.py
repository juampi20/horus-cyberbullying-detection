"""P-01: compara la etiqueta binaria del CSV crudo con la etiqueta original de su fuente.

Cada fila se atribuye a una sola fuente, en el orden Larxel, Zaidi, Waseem.
Una fila es consistente si su etiqueta coincide con alguna etiqueta binarizada
de su texto en la fuente.
Uso: python audit_label_consistency.py <larxel.csv> <zaidi.csv> <waseem.csv>
  larxel.csv  andrewmvd/cyberbullying-classification, cyberbullying_tweets.csv
  zaidi.csv   syedabbasraza/suspicious-communication-on-social-platforms
  waseem.csv  gbiamgaurav/cyberbullying-detection, twitter_parsed_dataset.csv
"""

from __future__ import annotations

import sys

import pandas as pd
from common import RAW_PATH, write_json


def squash(text: object) -> str:
    return " ".join(str(text).split())


SOURCES = [
    ("Larxel", "tweet_text", "cyberbullying_type", lambda v: 0 if v == "not_cyberbullying" else 1),
    ("Zaidi", "comments", "tagging", int),
    ("Waseem", "Text", "Annotation", lambda v: 0 if v == "none" else 1),
]

raw = pd.read_csv(RAW_PATH)
raw["key"] = raw["tweet_text"].map(squash)
assigned = pd.Series(False, index=raw.index)
report: dict[str, dict[str, int]] = {}

for (name, text_col, label_col, binarize), path in zip(SOURCES, sys.argv[1:4], strict=True):
    src = pd.read_csv(path).dropna(subset=[text_col, label_col])
    src["key"] = src[text_col].map(squash)
    src["bin"] = src[label_col].map(binarize)
    labels = src.groupby("key")["bin"].agg(set)
    hit = raw["key"].isin(labels.index) & ~assigned
    rows = raw[hit]
    consistent = sum(
        lab in labels[k] for k, lab in zip(rows["key"], rows["cyberbullying_type"], strict=True)
    )
    report[name] = {
        "rows": len(rows),
        "consistent": consistent,
        "inconsistent": len(rows) - consistent,
        # Textos que la propia fuente publica con las dos etiquetas.
        "texts_with_both_labels_in_source": sum(len(labels[k]) > 1 for k in rows["key"]),
        "positive_rows": int(rows["cyberbullying_type"].sum()),
    }
    assigned |= hit
    print(name, report[name])

report["total"] = {
    "raw_rows": len(raw),
    "attributed_rows": int(assigned.sum()),
    "inconsistent": sum(v["inconsistent"] for v in report.values()),
}
print(report["total"])
print(write_json("audit_label_consistency.json", report))
