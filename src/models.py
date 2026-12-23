"""
Modul definisi model baseline, kandidat, ensemble, dan ruang pencarian hyperparameter
untuk proyek IF2116-ML-KeluhanPelanggan-A12.
"""

from __future__ import annotations

from typing import Dict, Optional, Union

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.feature_engineering import build_combined_preprocessor, build_text_only_preprocessor
from src.feature_selection import build_chi2_selector


def compute_sqrt_balanced_weights(y: Union[pd.Series, np.ndarray]) -> Dict[str, float]:
    """Menghitung bobot kelas sqrt-balanced untuk menyeimbangkan recall minoritas & presisi."""
    series = pd.Series(y)
    counts = series.value_counts()
    n_samples = len(series)
    n_classes = len(counts)
    raw_weights = {cls: np.sqrt(n_samples / (n_classes * cnt)) for cls, cnt in counts.items()}
    mean_w = np.mean(list(raw_weights.values()))
    return {cls: float(w / mean_w) for cls, w in raw_weights.items()}


def build_dummy_pipeline() -> Pipeline:
    """Membangun model Dummy (prediksi kelas mayoritas)."""
    return Pipeline([
        ("prep", build_text_only_preprocessor()),
        ("clf", DummyClassifier(strategy="most_frequent")),
    ])


def build_baseline_lr_pipeline(random_state: int = 42) -> Pipeline:
    """Membangun model baseline TF-IDF teks saja + Logistic Regression."""
    return Pipeline([
        ("prep", build_text_only_preprocessor(ngram_range=(1, 1), max_features=5000)),
        ("clf", LogisticRegression(max_iter=500, random_state=random_state)),
    ])


def build_candidate_pipeline(
    model_name: str,
    class_weight: Optional[Union[str, Dict[str, float]]] = None,
    ngram_range: tuple = (1, 1),
    max_features: int = 5000,
    min_df: int = 2,
    vectorizer_type: str = "tfidf",
    include_numeric: bool = False,
    select_k: Optional[int] = None,
    random_state: int = 42,
    **clf_kwargs,
) -> Pipeline:
    """Membangun Pipeline lengkap untuk kandidat model klasik ML."""
    prep = build_combined_preprocessor(
        vectorizer_type=vectorizer_type,
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=min_df,
        include_numeric=include_numeric,
    )

    if model_name == "lr":
        clf = LogisticRegression(
            max_iter=clf_kwargs.pop("max_iter", 500),
            C=clf_kwargs.pop("C", 1.0),
            class_weight=class_weight,
            random_state=random_state,
            **clf_kwargs,
        )
    elif model_name == "nb":
        clf = MultinomialNB(alpha=clf_kwargs.pop("alpha", 1.0), **clf_kwargs)
    elif model_name == "svm":
        clf = LinearSVC(
            C=clf_kwargs.pop("C", 0.5),
            class_weight=class_weight,
            random_state=random_state,
            **clf_kwargs,
        )
    elif model_name == "rf":
        clf = RandomForestClassifier(
            n_estimators=clf_kwargs.pop("n_estimators", 50),
            max_depth=clf_kwargs.pop("max_depth", 25),
            class_weight=class_weight,
            n_jobs=-1,
            random_state=random_state,
            **clf_kwargs,
        )
    else:
        raise ValueError(f"Model tidak dikenal: {model_name}")

    steps = [("prep", prep)]
    if select_k is not None:
        steps.append(("select", build_chi2_selector(k=select_k)))
    steps.append(("clf", clf))
    return Pipeline(steps)


def build_voting_soft_pipeline(
    class_weight: Optional[Union[str, Dict[str, float]]] = None,
    ngram_range: tuple = (1, 2),
    max_features: int = 10000,
    include_numeric: bool = True,
    random_state: int = 42,
) -> Pipeline:
    """Membangun ensemble Voting Soft (LogisticRegression + MultinomialNB)."""
    prep = build_combined_preprocessor(
        ngram_range=ngram_range,
        max_features=max_features,
        include_numeric=include_numeric,
    )
    if isinstance(class_weight, dict):
        # VotingClassifier melakukan LabelEncoder secara alfabetis (0..K-1)
        lr_weight = {i: class_weight[k] for i, k in enumerate(sorted(class_weight.keys()))}
    else:
        lr_weight = class_weight
    lr = LogisticRegression(max_iter=500, class_weight=lr_weight, random_state=random_state)
    nb = MultinomialNB(alpha=0.5)
    voting = VotingClassifier(estimators=[("lr", lr), ("nb", nb)], voting="soft")
    return Pipeline([("prep", prep), ("clf", voting)])
