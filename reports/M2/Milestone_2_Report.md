# Laporan Milestone 2 (Pertemuan 9) — Probabilistic & Margin-Based ML

- **Project ID:** A12 (`IF2116-ML-KeluhanPelanggan-A12`)
- **Anggota Kelompok:**
  1. Fauzan Ramadhan Harahap — NIM 231110937
  2. Eka Satria — NIM 231111582
  3. Mhd. Hatami — NIM 231111710

## Ringkasan Eksperimen Milestone 2
Pada Milestone 2 (`notebooks/04_baseline_model.ipynb` & `05_candidate_models.ipynb`), model *baseline* TF-IDF teks + *Logistic Regression* (Validation F1-macro **0,1718**, Balanced Accuracy **0,2025**) dibandingkan dengan model probabilistik (*Multinomial Naive Bayes*) dan berbasis margin (*Linear SVM*) serta *Random Forest* menggunakan fitur terstruktur (*Company*, *State*, *Submitted via*, *Tags*):

| Model (Validation Set, n=43.563) | Accuracy | Balanced Acc | F1-macro | MCC |
| :--- | :---: | :---: | :---: | :---: |
| Dummy (Majority Class) | 0,7154 | 0,2000 | 0,1668 | 0,0000 |
| Baseline: TF-IDF (Teks) + LR | 0,7157 | 0,2025 | 0,1718 | 0,0272 |
| K1: LR + Struktur | 0,7253 | 0,2869 | 0,3169 | 0,1721 |
| K2: Multinomial NB + Struktur | 0,7005 | 0,4415 | 0,2827 | 0,1143 |
| K3: Linear SVM + Struktur | 0,7253 | 0,2722 | 0,2958 | 0,1650 |
| K4: Random Forest + Struktur | 0,7186 | 0,2066 | 0,1810 | 0,0886 |

**Temuan Utama:** Penambahan fitur terstruktur (*Company* dengan Cramér's V 0,5290) memberikan lonjakan F1-macro sebesar **+0,1451** pada `K1`, sedangkan *Multinomial NB* (`K2`) menghasilkan *Balanced Accuracy* awal tertinggi (0,4415).
