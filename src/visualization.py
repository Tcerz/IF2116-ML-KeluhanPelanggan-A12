"""
Modul visualisasi konsisten beresolusi 300 DPI untuk EDA, perbandingan model,
confusion matrix, kurva diagnostik, dan interpretabilitas fitur.
"""

from __future__ import annotations

from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve
from sklearn.preprocessing import label_binarize

plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
sns.set_theme(style="whitegrid", palette="viridis")


def plot_target_distribution(series: pd.Series, out_path: str) -> None:
    """Membuat grafik batang distribusi kelas target."""
    counts = series.value_counts()
    total = len(series)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    colors = sns.color_palette("viridis", n_colors=len(counts))
    bars = ax.bar(range(len(counts)), counts.values, color=colors)
    ax.set_xticks(range(len(counts)))
    ax.set_xticklabels(counts.index, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Jumlah Pengaduan")
    ax.set_title("Distribusi Kelas Target (Company response to consumer)", fontweight="bold")
    for bar, val in zip(bars, counts.values):
        pct = 100.0 * val / total
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.01,
            f"{val:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_ylim(0, counts.max() * 1.18)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    classes: List[str],
    title_prefix: str,
    out_path: str,
) -> None:
    """Membuat dua heatmap confusion matrix berdampingan (jumlah & recall per kelas)."""
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    short_labels = [c[:18] + ".." if len(c) > 20 else c for c in classes]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", xticklabels=short_labels, yticklabels=short_labels,
        ax=axes[0], cbar=False, annot_kws={"size": 8}
    )
    axes[0].set_title(f"{title_prefix} — Jumlah Sampel", fontweight="bold")
    axes[0].set_xlabel("Predicted Label")
    axes[0].set_ylabel("True Label")
    axes[0].tick_params(axis="x", rotation=25)

    sns.heatmap(
        cm_norm, annot=True, fmt=".2f", cmap="Blues", xticklabels=short_labels, yticklabels=short_labels,
        ax=axes[1], vmin=0.0, vmax=1.0, annot_kws={"size": 8}
    )
    axes[1].set_title(f"{title_prefix} — Recall per Kelas", fontweight="bold")
    axes[1].set_xlabel("Predicted Label")
    axes[1].set_ylabel("True Label")
    axes[1].tick_params(axis="x", rotation=25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(df_comp: pd.DataFrame, out_path: str) -> None:
    """Membuat grafik batang horizontal perbandingan F1-macro dan Balanced Accuracy."""
    df_s = df_comp.sort_values("f1_macro", ascending=True)
    y_pos = np.arange(len(df_s))
    height = 0.36

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    ax.barh(y_pos - height / 2, df_s["f1_macro"], height, label="F1-macro", color="#1b4f72")
    ax.barh(y_pos + height / 2, df_s["balanced_accuracy"], height, label="Balanced Accuracy", color="#2e8b57")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_s["model"], fontsize=9)
    ax.set_xlabel("Skor Evaluasi")
    ax.set_xlim(0, 1.0)
    ax.set_title("Perbandingan Performa Model (F1-macro & Balanced Accuracy)", fontweight="bold")
    ax.legend(loc="lower right")
    for i, (f1v, bav) in enumerate(zip(df_s["f1_macro"], df_s["balanced_accuracy"])):
        ax.text(f1v + 0.01, i - height / 2, f"{f1v:.4f}", va="center", fontsize=8)
        ax.text(bav + 0.01, i + height / 2, f"{bav:.4f}", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_roc_and_pr_curves(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    classes: List[str],
    out_path: str,
) -> None:
    """Membuat kurva ROC dan Precision-Recall One-vs-Rest per kelas."""
    y_bin = label_binarize(y_true, classes=classes)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    colors = sns.color_palette("tab10", n_colors=len(classes))

    for i, (cls, color) in enumerate(zip(classes, colors)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
        roc_auc = auc(fpr, tpr)
        axes[0].plot(fpr, tpr, color=color, lw=1.8, label=f"{cls[:20]} (AUC={roc_auc:.3f})")

        prec, rec, _ = precision_recall_curve(y_bin[:, i], y_proba[:, i])
        pr_auc = auc(rec, prec)
        axes[1].plot(rec, prec, color=color, lw=1.8, label=f"{cls[:20]} (AUC={pr_auc:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_title("Kurva ROC (One-vs-Rest)", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=7.5, loc="lower right")

    axes[1].set_title("Kurva Precision-Recall (One-vs-Rest)", fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=7.5, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_learning_curve_scores(
    train_sizes: np.ndarray,
    train_scores: np.ndarray,
    val_scores: np.ndarray,
    out_path: str,
) -> None:
    """Membuat grafik learning curve (F1-macro train vs validation)."""
    tr_mean, tr_std = train_scores.mean(axis=1), train_scores.std(axis=1)
    va_mean, va_std = val_scores.mean(axis=1), val_scores.std(axis=1)

    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ax.plot(train_sizes, tr_mean, "o-", color="#1b4f72", label="Training F1-macro")
    ax.fill_between(train_sizes, tr_mean - tr_std, tr_mean + tr_std, alpha=0.15, color="#1b4f72")
    ax.plot(train_sizes, va_mean, "s-", color="#d35400", label="Validation CV F1-macro")
    ax.fill_between(train_sizes, va_mean - va_std, va_mean + va_std, alpha=0.15, color="#d35400")
    ax.set_title("Learning Curve Model Terpilih (Diagnostik Bias-Variance)", fontweight="bold")
    ax.set_xlabel("Jumlah Sampel Latih")
    ax.set_ylabel("F1-macro")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
