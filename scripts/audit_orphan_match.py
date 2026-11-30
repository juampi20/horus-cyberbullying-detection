"""A-01: busca las filas sin fuente conocida en otros candidatos, campo por campo.

Lee con csv.reader para tolerar archivos con filas mal formadas.
Uso: python audit_orphan_match.py data/raw/cyberbullying.csv <fuentes_conocidas> <candidatos>
"""

import csv
import glob
import os
import sys
from collections import Counter

import pandas as pd

RAW, KNOWN, NEW = sys.argv[1], sys.argv[2], sys.argv[3]
csv.field_size_limit(10**8)


def squash(text: object) -> str:
    return " ".join(str(text).split())


known: set[str] = set()
for path in glob.glob(os.path.join(KNOWN, "*", "*.csv")):
    df = pd.read_csv(path)
    col = next(c for c in ("tweet_text", "Text", "headline") if c in df.columns)
    known |= set(df[col].map(squash))

raw = pd.read_csv(RAW)
keys = raw["tweet_text"].map(squash)
orphan = ~keys.isin(known)
orphan_keys = Counter(keys[orphan])
print("orphan rows", int(orphan.sum()), "unique", len(orphan_keys))


def fields(path: str, encoding: str) -> set[str]:
    out: set[str] = set()
    with open(path, encoding=encoding, errors="replace", newline="") as fh:
        for row in csv.reader(fh):
            out.update(squash(f) for f in row)
    return out


for path in sorted(glob.glob(os.path.join(NEW, "*", "*.csv"))):
    name = os.path.relpath(path, NEW)
    pool = fields(path, "utf-8") | fields(path, "latin-1")
    hit_unique = sum(1 for k in orphan_keys if k in pool)
    hit_rows = sum(n for k, n in orphan_keys.items() if k in pool)
    all_rows = int(keys.isin(pool).sum())
    print(
        f"{name}: orphan rows matched={hit_rows} (unique {hit_unique});"
        f" all raw rows matched={all_rows}"
    )
