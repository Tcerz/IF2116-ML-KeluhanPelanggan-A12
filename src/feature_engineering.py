"""
Modul rekayasa fitur (feature engineering) menggunakan ColumnTransformer
di dalam Pipeline scikit-learn agar bebas data leakage.
"""

from __future__ import annotations

from typing import List, Tuple

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_preprocessing import CAT_COLS

NUM_COLS: List[str] = ["text_word_count", "text_char_count", "has_narrative", "delay_days"]


def build_text_only_preprocessor(
    vectorizer_type: str = "tfidf",
    ngram_range: Tuple[int, int] = (1, 1),
    max_features: int = 5000,
    min_df: int = 2,
    sublinear_tf: bool = True,
) -> ColumnTransformer:
    """Membangun preprocessor teks saja untuk model baseline."""
    if vectorizer_type == "bow":
        vec = CountVectorizer(ngram_range=ngram_range, max_features=max_features, min_df=min_df)
    else:
        vec = TfidfVectorizer(
            ngram_range=ngram_range,
            max_features=max_features,
            min_df=min_df,
            sublinear_tf=sublinear_tf,
        )
    return ColumnTransformer(
        transformers=[("text", vec, "complaint_text")],
        remainder="drop",
    )


def build_combined_preprocessor(
    vectorizer_type: str = "tfidf",
    ngram_range: Tuple[int, int] = (1, 1),
    max_features: int = 5000,
    min_df: int = 2,
    sublinear_tf: bool = True,
    min_cat_freq: int = 20,
    include_numeric: bool = False,
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Membangun ColumnTransformer gabungan teks, fitur kategorikal, dan opsional numerik."""
    if vectorizer_type == "bow":
        vec = CountVectorizer(ngram_range=ngram_range, max_features=max_features, min_df=min_df)
    else:
        vec = TfidfVectorizer(
            ngram_range=ngram_range,
            max_features=max_features,
            min_df=min_df,
            sublinear_tf=sublinear_tf,
        )

    ohe = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_cat_freq)
    transformers = [
        ("text", vec, "complaint_text"),
        ("cat", ohe, CAT_COLS),
    ]

    if include_numeric:
        if scale_numeric:
            transformers.append(("num", StandardScaler(with_mean=False), NUM_COLS))
        else:
            transformers.append(("num", "passthrough", NUM_COLS))

    return ColumnTransformer(transformers=transformers, remainder="drop")
