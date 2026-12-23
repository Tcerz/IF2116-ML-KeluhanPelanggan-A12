"""
Modul evaluasi model klasifikasi multikelas, cross-validation, kurva ROC/PR,
dan analisis kesalahan (error analysis).
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import label_binarize


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    y_proba: Optional[np.ndarray] = None,
    classes: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Menghitung metrik lengkap klasifikasi multikelas (fokus F1-macro)."""
    metrics: Dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
    }
    if y_proba is not None and classes is not None:
        y_bin = label_binarize(y_true, classes=classes)
        try:
            metrics["roc_auc_macro"] = float(
                roc_auc_score(y_bin, y_proba, average="macro", multi_class="ovr")
            )
            metrics["pr_auc_macro"] = float(average_precision_score(y_bin, y_proba, average="macro"))
        except ValueError:
            metrics["roc_auc_macro"] = float("nan")
            metrics["pr_auc_macro"] = float("nan")
    return metrics


def evaluate_on_split(
    model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_eval: pd.DataFrame,
    y_eval: pd.Series,
    model_label: str,
) -> Tuple[Dict[str, object], np.ndarray, Optional[np.ndarray]]:
    """Melatih model pada X_train dan mengevaluasinya pada X_eval beserta waktu latih."""
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    y_pred = model.predict(X_eval)
    y_proba = model.predict_proba(X_eval) if hasattr(model, "predict_proba") else None
    classes = list(model.classes_) if hasattr(model, "classes_") else sorted(y_train.unique())

    metrics = compute_classification_metrics(y_eval, y_pred, y_proba=y_proba, classes=classes)
    row: Dict[str, object] = {"model": model_label, "train_time_s": round(train_time, 2)}
    row.update({k: round(v, 4) for k, v in metrics.items()})
    return row, y_pred, y_proba


def run_stratified_cv(
    builder_fn,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    random_state: int = 42,
) -> Dict[str, object]:
    """Menjalankan Stratified K-Fold CV dan mengembalikan skor tiap fold, mean, dan std."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    f1_scores, bal_accs, accs = [], [], []
    for train_idx, val_idx in skf.split(X, y):
        pipe = builder_fn()
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds = pipe.predict(X.iloc[val_idx])
        f1_scores.append(f1_score(y.iloc[val_idx], preds, average="macro", zero_division=0))
        bal_accs.append(balanced_accuracy_score(y.iloc[val_idx], preds))
        accs.append(accuracy_score(y.iloc[val_idx], preds))
    return {
        "f1_macro_folds": [round(float(x), 4) for x in f1_scores],
        "f1_macro_mean": round(float(np.mean(f1_scores)), 4),
        "f1_macro_std": round(float(np.std(f1_scores, ddof=1)), 4),
        "bal_acc_mean": round(float(np.mean(bal_accs)), 4),
        "accuracy_mean": round(float(np.mean(accs)), 4),
    }


def run_group_cv(
    builder_fn,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    n_splits: int = 5,
) -> Dict[str, object]:
    """Menjalankan GroupKFold stress test untuk menguji generalisasi ke masalah baru."""
    gkf = GroupKFold(n_splits=n_splits)
    f1_scores = []
    for train_idx, val_idx in gkf.split(X, y, groups):
        pipe = builder_fn()
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds = pipe.predict(X.iloc[val_idx])
        f1_scores.append(f1_score(y.iloc[val_idx], preds, average="macro", zero_division=0))
    return {
        "group_f1_macro_mean": round(float(np.mean(f1_scores)), 4),
        "group_f1_macro_std": round(float(np.std(f1_scores, ddof=1)), 4),
    }


def build_error_summary(
    df_eval: pd.DataFrame,
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    classes: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Membuat ringkasan pasangan misklasifikasi terbanyak dan sampel kesalahan paling yakin."""
    err_df = df_eval.copy()
    err_df["y_true"] = y_true.values
    err_df["y_pred"] = y_pred
    err_df["is_error"] = err_df["y_true"] != err_df["y_pred"]

    if y_proba is not None:
        err_df["pred_confidence"] = np.max(y_proba, axis=1)
    else:
        err_df["pred_confidence"] = np.nan

    mis = err_df[err_df["is_error"]].copy()
    pair_counts = (
        mis.groupby(["y_true", "y_pred"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    top_confident_errors = mis.sort_values("pred_confidence", ascending=False).head(25)
    return pair_counts, top_confident_errors
