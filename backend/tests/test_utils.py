"""Tests de paridad del pipeline de normalizacion (app/services/normalization.py).

Los casos de PARITY_CASES replican los outputs guardados en la celda de smoke test
de notebooks/00_normalize.ipynb: el backend debe producir EXACTAMENTE el mismo
resultado que el pipeline de entrenamiento.
"""

import pytest

from app.services.normalization import normalization_service

# Los pipelines se cargan una sola vez por sesion de tests (load() es idempotente)
normalization_service.load()


# Cada caso: (texto crudo, salida esperada del notebook)
PARITY_CASES = [
    # Limpieza de ruido: RT (word boundary), URLs, menciones, hashtags, emojis
    ("RT I'm learning Python and      I'm enjoying it. :) >.<", "learn python enjoy"),
    ("I have a website at https://www.example.com with discounts.", "website discount"),
    ("What do you think about the new product from @company? #opinions", "think new product"),
    ("10 ways to improve your mental health. #health #wellness 🧘", "way improve mental health"),
    # Contracciones + marcado de negacion
    ("I am not good at this", "not_good"),
    ("don't talk to me", "not_talk"),
    ("I can't believe it", "not_believe"),
    # Elongacion
    ("sooooo good", "so good"),
    ("noooo", "not"),
    ("hiiiii how are you", "hi"),
    # Tokens sin señal (un unico caracter distinto) se descartan
    ("zzzz", ""),
]

# Casos propios del backend, fuera del notebook: se mantienen aparte para no
# mezclarlos con la paridad exacta.
EXTRA_CASES = [
    # aint -> are not (alimenta la negacion); h8 -> hate (leetspeak del dataset)
    ("aint funny at all", "not_funny"),
    ("i h8 you", "hate"),
    # html.unescape ocurre ANTES de la limpieza regex: &amp; -> & -> se elimina
    ("i &amp; my friend", "friend"),
    # not/no/never son stopwords de spaCy y keep_token las conserva; una negacion
    # huerfana al final queda como "not"
    ("never give up", "not"),
    ("I do not", "not"),
]


@pytest.mark.parametrize(("text", "expected"), PARITY_CASES + EXTRA_CASES)
def test_normalize_parity(text: str, expected: str) -> None:
    assert normalization_service.normalize(text) == expected
