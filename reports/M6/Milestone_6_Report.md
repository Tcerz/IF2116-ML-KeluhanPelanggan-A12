# Laporan Milestone 6 (Pertemuan 13) — Hyperparameter Tuning & Model Selection

- **Project ID:** A12 (`IF2116-ML-KeluhanPelanggan-A12`)
- **Anggota Kelompok:**
  1. Fauzan Ramadhan Harahap — NIM 231110937
  2. Eka Satria — NIM 231111582
  3. Mhd. Hatami — NIM 231111710

## 1. Ringkasan Proses & Hasil Tuning (`notebooks/07_hyperparameter_tuning.ipynb`)
Tuning dilakukan menggunakan `RandomizedSearchCV` (5-fold `StratifiedKFold`, `scoring='f1_macro'`, `n_iter=8`, `random_state=42`) pada subsampel latih 60.000 baris, lalu dievaluasi pada *validation set* penuh (43.563 baris):

| Model | Best CV F1-macro | Val Accuracy | Val Bal. Acc | Val F1-macro | Val MCC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| LR Sqrt-Balanced (Default) | — | 0,6590 | 0,5710 | 0,3753 | 0,2698 |
| **LR Sqrt-Balanced (Tuned)** | **0,3679** | **0,6588** | **0,5729** | **0,3755** | **0,2701** |
| LinearSVM Sqrt-Balanced (Default) | — | 0,7123 | 0,4329 | 0,3848 | 0,2317 |
| LinearSVM Sqrt-Balanced (Tuned) | 0,3807 | 0,7136 | 0,4331 | 0,3904 | 0,2321 |

Konfigurasi terbaik `LR Sqrt-Balanced (Tuned)`: `ngram_range=(1, 2)`, `max_features=5000`, `min_df=1`, `C=1.0`.

## 2. Justifikasi Pemilihan Model Final (`notebooks/08_model_comparison.ipynb`)
**Logistic Regression (`sqrt-balanced`, Tuned)** dipilih sebagai model final karena: (1) memperoleh **MCC tertinggi (0,2701)** dan **Balanced Accuracy tertinggi (0,5729)** di seluruh eksperimen, (2) menghasilkan probabilitas terkalibrasi untuk ROC-AUC/PR-AUC, dan (3) koefisiennya dapat diinterpretasikan langsung.
