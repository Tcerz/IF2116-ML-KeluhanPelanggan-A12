"""
Modul preprocessing data dan pemisahan dataset bebas data leakage
untuk proyek IF2116-ML-KeluhanPelanggan-A12.
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE: int = 42
TARGET_COL: str = "Company response to consumer"
TEXT_COLS: List[str] = ["Product", "Sub-product", "Issue", "Sub-issue"]
NARRATIVE_COL: str = "Consumer complaint narrative"
CAT_COLS: List[str] = ["Company", "State", "Submitted via", "Tags"]
LEAKY_COLS: List[str] = ["Timely response?", "Company public response"]

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_XXXX_RE = re.compile(r"\b[xX]{2,}\b")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_MULTI_SPACE_RE = re.compile(r"\s+")


def clean_text(text: object) -> str:
    """Membersihkan teks secara stateless (deterministik per baris).

    Langkah: lowercase, hapus URL, hapus token sensor XXXX, hapus angka dan
    tanda baca, serta normalisasi spasi. Stopword dipertahankan karena kata
    negasi (mis. 'not', 'no') membawa makna penting.
    """
    if not isinstance(text, str):
        if pd.isna(text):
            return ""
        text = str(text)
    s = text.lower()
    s = _URL_RE.sub(" ", s)
    s = _XXXX_RE.sub(" ", s)
    s = _NON_ALPHA_RE.sub(" ", s)
    s = _MULTI_SPACE_RE.sub(" ", s).strip()
    return s


def load_and_audit_raw(csv_path: str) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Memuat dataset mentah CFPB dan mengembalikan ringkasan audit dasar."""
    df = pd.read_csv(csv_path, low_memory=False)
    audit = {
        "n_rows_raw": int(len(df)),
        "n_cols_raw": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_ids": int(df["Complaint ID"].duplicated().sum()) if "Complaint ID" in df.columns else 0,
        "missing_target": int(df[TARGET_COL].isna().sum()),
        "non_null_narrative": int(df[NARRATIVE_COL].notna().sum()) if NARRATIVE_COL in df.columns else 0,
    }
    return df, audit


def prepare_base_dataframe(df: pd.DataFrame, include_narrative: bool = True) -> pd.DataFrame:
    """Menyiapkan dataframe bersih tanpa kolom pasca-respons (anti-leakage)."""
    out = df.dropna(subset=[TARGET_COL]).copy()

    # Gabungkan kolom teks terstruktur (+ narasi bila tersedia dan diaktifkan)
    parts = [out[c].fillna("").astype(str) for c in TEXT_COLS if c in out.columns]
    if include_narrative and NARRATIVE_COL in out.columns:
        has_narr = out[NARRATIVE_COL].notna().astype(int)
        parts.append(out[NARRATIVE_COL].fillna("").astype(str))
    else:
        has_narr = pd.Series(0, index=out.index, dtype=int)

    combined_raw = parts[0]
    for p in parts[1:]:
        combined_raw = combined_raw + " " + p

    out["complaint_text"] = combined_raw.map(clean_text)
    out["has_narrative"] = has_narr
    out["text_word_count"] = out["complaint_text"].str.split().str.len().fillna(0).astype(int)
    out["text_char_count"] = out["complaint_text"].str.len().fillna(0).astype(int)

    # Isi missing values fitur kategorikal dengan 'Unknown'
    for col in CAT_COLS:
        if col in out.columns:
            out[col] = out[col].fillna("Unknown").astype(str).str.strip().replace("", "Unknown")

    # Hitung selisih hari pengiriman ke perusahaan (fitur domain pra-respons)
    if "Date received" in out.columns and "Date sent to company" in out.columns:
        d_rec = pd.to_datetime(out["Date received"], errors="coerce", utc=True)
        d_sent = pd.to_datetime(out["Date sent to company"], errors="coerce", utc=True)
        delay = (d_sent - d_rec).dt.total_seconds() / 86400.0
        out["delay_days"] = delay.fillna(0.0).clip(lower=0.0, upper=365.0)
    else:
        out["delay_days"] = 0.0

    # Kolom grup untuk GroupKFold stress test (berdasarkan kombinasi Product + Issue)
    out["issue_group"] = (
        out["Product"].fillna("Unknown").astype(str) + " | " + out["Issue"].fillna("Unknown").astype(str)
    )

    # Hapus kolom bocor secara eksplisit
    cols_to_drop = [c for c in LEAKY_COLS if c in out.columns]
    if cols_to_drop:
        out = out.drop(columns=cols_to_drop)

    return out


def stratified_train_val_test_split(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    test_size: float = 0.20,
    val_size_of_dev: float = 0.25,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Membagi data menjadi train (60%), validation (20%), dan test (20%) secara stratified."""
    dev_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df[target_col],
        random_state=random_state,
    )
    train_df, val_df = train_test_split(
        dev_df,
        test_size=val_size_of_dev,
        stratify=dev_df[target_col],
        random_state=random_state,
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)
