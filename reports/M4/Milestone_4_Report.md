# Laporan Milestone 4 (Pertemuan 11) — Text Mining & NLP Konvensional

- **Project ID:** A12 (`IF2116-ML-KeluhanPelanggan-A12`)
- **Anggota Kelompok:**
  1. Fauzan Ramadhan Harahap — NIM 231110937
  2. Eka Satria — NIM 231111582
  3. Mhd. Hatami — NIM 231111710

## Ringkasan Eksperimen Milestone 4
Memenuhi *Special Requirement for Text-Based Projects* pada `notebooks/06_advanced_experiments.ipynb`:
- Perbandingan **BoW Unigram + MultinomialNB** (F1-macro **0,1974**, Acc 0,2029) vs **TF-IDF Unigram+Bigram + MultinomialNB** (F1-macro **0,2893**, Acc 0,7007) membuktikan pembobotan TF-IDF + normalisasi L2 krusial untuk teks keluhan.
- Penanganan ketidakseimbangan kelas pada `Logistic Regression`:
  - Tanpa bobot: F1-macro **0,3169**, Bal. Acc 0,2869
  - `balanced` penuh: F1-macro **0,3480**, Bal. Acc 0,6622, Acc turun ke 0,4729
  - **`sqrt-balanced`**: F1-macro **0,3753**, Bal. Acc **0,5710**, Acc **0,6590**, MCC **0,2698** (kompromi terbaik).
- *Voting Soft Ensemble* (LR `sqrt-balanced` + NB) mencapai F1-macro **0,3281** (Acc 0,6835), di bawah LR `sqrt-balanced` tunggal.
