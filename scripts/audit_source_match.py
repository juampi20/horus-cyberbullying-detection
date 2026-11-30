"""A-01: atribuye cada fila del CSV crudo a los archivos de Kaggle que contienen su texto.

Las fuentes se descargan con la API publica de Kaggle, una carpeta por archivo:
  curl -L -o f.zip https://www.kaggle.com/api/v1/datasets/download/<owner>/<slug>[/<file>]
Fuentes usadas: ver reports/corpus_provenance.md.
Uso: python audit_source_match.py data/raw/cyberbullying.csv <carpeta_fuentes>
"""

import glob
import os
import sys
from collections import Counter

import pandas as pd

RAW, SRC = sys.argv[1], sys.argv[2]

TEXT_COLS = ["tweet_text", "Text", "headline"]
LABEL_COLS = ["cyberbullying_type", "oh_label", "label", "CB_Label"]


def squash(text: object) -> str:
    return " ".join(str(text).split())


def binary(value: object) -> object:
    if isinstance(value, str):
        return 0 if value == "not_cyberbullying" else 1
    return value


raw = pd.read_csv(RAW)
raw_keys = [squash(t) for t in raw["tweet_text"]]
raw_counts = Counter(raw_keys)

sources: dict[str, dict[str, Counter]] = {}
for path in sorted(glob.glob(os.path.join(SRC, "*", "*.csv"))):
    name = os.path.basename(os.path.dirname(path))
    df = pd.read_csv(path)
    text_col = next(c for c in TEXT_COLS if c in df.columns)
    label_col = next(c for c in LABEL_COLS if c in df.columns)
    labels: dict[str, Counter] = {}
    for text, label in zip(df[text_col], df[label_col], strict=True):
        labels.setdefault(squash(text), Counter())[binary(label)] += 1
    sources[name] = labels
    in_raw = sum(1 for k in labels if k in raw_counts)
    print(
        f"{name}: rows={len(df)} unique={len(labels)} unique_in_raw={in_raw}"
        f" labels={dict(df[label_col].value_counts())}"
    )

print()
owner: Counter[tuple[str, ...]] = Counter()
for key in raw_keys:
    hits = tuple(n for n, lab in sources.items() if key in lab)
    owner[hits] += 1
for hits, n in owner.most_common(15):
    print(n, hits or "NO SOURCE")

# La concordancia de etiqueta solo se mide en filas con una unica fuente.
agree: Counter[tuple[str, bool | None]] = Counter()
for key, label in zip(raw_keys, raw["cyberbullying_type"], strict=True):
    single = [n for n, lab in sources.items() if key in lab]
    if len(single) == 1:
        src_labels = sources[single[0]][key]
        agree[(single[0], label in {binary(v) for v in src_labels} or None)] += 1
print()
for k, n in sorted(agree.items(), key=str):
    print(k, n)
