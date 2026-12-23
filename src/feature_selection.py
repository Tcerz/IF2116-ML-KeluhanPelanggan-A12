"""
Modul seleksi fitur (SelectKBest chi2) dan reduksi dimensi (TruncatedSVD)
untuk eksperimen Milestone 3 dan eksplorasi teks.
"""

from __future__ import annotations

from sklearn.decomposition import TruncatedSVD
from sklearn.feature_selection import SelectKBest, chi2


def build_chi2_selector(k: int = 3000) -> SelectKBest:
    """Mengembalikan selector SelectKBest berbasis chi-square untuk fitur non-negatif."""
    return SelectKBest(score_func=chi2, k=k)


def build_lsa_reducer(n_components: int = 50, random_state: int = 42) -> TruncatedSVD:
    """Mengembalikan TruncatedSVD (LSA) untuk reduksi dimensi matriks sparse TF-IDF."""
    return TruncatedSVD(n_components=n_components, random_state=random_state)
