"""Comprobacion de describe_terms_and_length con un corpus minimo calculado a mano.

Uso: python scripts/check_eda_ablation.py
"""

import pandas as pd
from eda_ablation import add_lengths, describe_terms_and_length

CORPUS = pd.DataFrame(
    {
        "text_preprocessed": [
            "you muslim idiot",
            "muslim friend",
            "not_muslim here",
            "go away muslim now please",
            "gay",
        ],
        "label": [1, 0, 0, 1, 1],
    }
)


def main() -> None:
    result = describe_terms_and_length(add_lengths(CORPUS))

    assert result["median_words_by_class"] == {"0": 2.0, "1": 3.0}
    assert result["max_words_by_class"] == {"0": 2, "1": 5}

    # not_muslim no cuenta: el guion bajo no es limite de palabra en la regex del notebook.
    assert result["identity_terms"] == {
        "muslim": {"texts_with_term": 3, "texts_bullying": 2, "pct_bullying": 66.7},
        "gay": {"texts_with_term": 1, "texts_bullying": 1, "pct_bullying": 100.0},
    }

    # ln((1.5/9.5)/(0.5/4.5)) y ln((0.5/9.5)/(1.5/4.5)), empates en orden alfabetico.
    top_1 = result["log_odds"]["top_class_1"]
    top_0 = result["log_odds"]["top_class_0"]
    assert [r["token"] for r in top_1[:3]] == ["away", "gay", "go"]
    assert top_1[0]["log_odds"] == 0.351
    assert [r["token"] for r in top_0[:3]] == ["friend", "here", "not_muslim"]
    assert top_0[0]["log_odds"] == -1.846
    assert result["top_words_by_class"]["1"][0] == {"word": "muslim", "count": 2}

    print("check_eda_ablation: OK")


if __name__ == "__main__":
    main()
