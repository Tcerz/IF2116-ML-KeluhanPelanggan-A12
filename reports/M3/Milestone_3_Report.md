# Laporan Milestone 3 (Pertemuan 10) — Feature Engineering & Feature Selection

- **Project ID:** A12 (`IF2116-ML-KeluhanPelanggan-A12`)
- **Anggota Kelompok:**
  1. Fauzan Ramadhan Harahap — NIM 231110937
  2. Eka Satria — NIM 231111582
  3. Mhd. Hatami — NIM 231111710

## Ringkasan Eksperimen Milestone 3
Pada `notebooks/06_advanced_experiments.ipynb`, dilakukan perbandingan empat konfigurasi fitur pada model *Logistic Regression* (fitur *engineered* mencakup TF-IDF bigram `max_features=15000` dan fitur numerik `text_word_count`, `text_char_count`, `has_narrative`, `delay_days` yang diskalakan dengan `StandardScaler(with_mean=False)` di dalam `Pipeline`):

| Eksperimen Fitur | Accuracy | Balanced Acc | F1-macro | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| M3-Exp A: Original (Unigram TF-IDF + OHE) | 0,7253 | 0,2869 | 0,3169 | 0,8299 | 0,4457 |
| M3-Exp B: Engineered (Bigram + OHE + Num) | 0,7257 | 0,2868 | 0,3165 | 0,8302 | 0,4493 |
| M3-Exp C: Selected (Original + Chi2 k=3000) | 0,7255 | 0,2838 | 0,3125 | 0,8300 | 0,4462 |
| M3-Exp D: Engineered + Selected (Chi2 k=5000) | 0,7253 | 0,2775 | 0,3030 | 0,8302 | 0,4426 |

**Keputusan:** Fitur rekayasa (`M3-Exp B`) meningkatkan PR-AUC (0,4457 → 0,4493) dan ROC-AUC (0,8299 → 0,8302), sedangkan seleksi Chi-square agresif sedikit menurunkan F1-macro sehingga fitur lengkap tetap dipertahankan untuk tahap selanjutnya.
