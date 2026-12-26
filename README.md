# IF2116-ML-KeluhanPelanggan-A12

**Prediksi Respons Perusahaan terhadap Pengaduan Konsumen CFPB Menggunakan TF-IDF dan *Classical Machine Learning***

- **Project ID:** `A12`
- **Mata Kuliah:** IF2116 — Pembelajaran Mesin (Kelas IF-A, Universitas Mikroskil)
- **Kategori Topik:** *Text Mining*
- **Tautan Repository GitHub:** [https://github.com/Tcerz/IF2116-ML-KeluhanPelanggan-A12.git](https://github.com/Tcerz/IF2116-ML-KeluhanPelanggan-A12.git)

## Anggota Kelompok A12
1. **Fauzan Ramadhan Harahap** — NIM 231110937
2. **Eka Satria** — NIM 231111582
3. **Mhd. Hatami** — NIM 231111710

---

## Ringkasan Masalah, Tujuan & Dataset
Proyek ini memprediksi kategori tanggapan perusahaan (`Company response to consumer`, 5 kelas) pada **CFPB Consumer Complaint Database** menggunakan fitur pra-respons: gabungan teks (*Product*, *Sub-product*, *Issue*, *Sub-issue*, dan *Consumer complaint narrative* bila tersedia) serta atribut terstruktur (*Company*, *State*, *Submitted via*, *Tags*, dan fitur rekayasa *delay_days*, *text_word_count*, *has_narrative*).

### Tujuan Proyek
1. **Pipeline Anti-*Data Leakage*:** Membangun *pipeline* klasifikasi multikelas *end-to-end* yang modular, deterministik (`RANDOM_STATE=42`), dan bebas kebocoran informasi pasca-respons.
2. **Evaluasi Bertahap & Adil:** Membandingkan *baseline*, kandidat model klasik (*Logistic Regression*, *Multinomial Naive Bayes*, *Linear SVM*, *Random Forest*), eksperimen fitur, strategi *class imbalance*, hingga model tertuning menggunakan *Stratified 5-Fold CV*, *GroupKFold*, dan *hold-out test set* dengan **F1-macro** sebagai metrik utama (didukung *Balanced Accuracy*, *MCC*, *ROC-AUC*, dan *PR-AUC*).
3. **Interpretabilitas & Diagnostik:** Menyediakan interpretasi koefisien fitur (*log-odds*) yang transparan serta analisis kesalahan dan keterbatasan secara empiris.

### Rumusan Pertanyaan Masalah (`Q1–Q4`)
- **Q1 (Arsitektur Anti-*Leakage*):** Bagaimana membangun *pipeline* klasifikasi teks dan atribut terstruktur yang bebas *data leakage* dari informasi pasca-respons?
- **Q2 (Kontribusi Fitur & Representasi):** Sejauh mana penambahan fitur terstruktur, *feature engineering*, dan *feature selection* meningkatkan performa dibanding *baseline* TF-IDF teks saja?
- **Q3 (Perbandingan Model, *Imbalance* & *Tuning*):** Bagaimana perbandingan performa, stabilitas *cross-validation*, penanganan *class imbalance* (`264,09:1`), dan dampak *hyperparameter tuning*?
- **Q4 (Interpretabilitas & Pola Kegagalan):** Faktor fitur apa yang paling memengaruhi keputusan model final, dan pada segmen atau pola kasus mana model masih mengalami kegagalan?

### Ringkasan Dataset
- **Dataset Mentah:** 250.000 baris × 16 kolom → **217.812 baris valid** setelah menghapus target kosong.
- **Ketidakseimbangan Kelas:** Rasio **264,09:1** (`Closed with explanation` 71,54% vs `Untimely response` 0,27%).
- **Anti-*Data Leakage*:** Kolom pasca-respons `Timely response?` (Cramér's V = 0,7767) dan `Company public response` (Cramér's V = 0,2179) dikeluarkan; seluruh *transformer* (`TfidfVectorizer`, `OneHotEncoder`, `StandardScaler`) di-*fit* hanya pada data latih di dalam `Pipeline`.
- **Pembagian Data (*Stratified*, `random_state=42`):** Train 130.686 (60%) / Validation 43.563 (20%) / Test 43.563 (20%).

---

## Ringkasan Hasil Model Final & Pemetaan Milestone ke Pertanyaan Masalah
Model final terpilih adalah **Logistic Regression (`sqrt-balanced`, `C=1.0`, TF-IDF Bigram `max_features=5000` + One-Hot + Fitur Numerik)** karena memberikan keseimbangan terbaik antara **MCC (0,2704)**, **Balanced Accuracy (0,5886)**, **F1-macro (0,3843)**, probabilitas terkalibrasi (**ROC-AUC 0,8267**, **PR-AUC 0,4391**), serta interpretabilitas koefisien *log-odds*.

| Model | Accuracy | Balanced Acc | F1-macro | MCC | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy (Majority Class, Val) | 0,7154 | 0,2000 | 0,1668 | 0,0000 | 0,5000 | 0,2000 |
| Baseline: TF-IDF Teks + LR (Val) | 0,7157 | 0,2025 | 0,1718 | 0,0272 | 0,7221 | 0,2889 |
| K1: LR + Struktur (Val) | 0,7253 | 0,2869 | 0,3169 | 0,1721 | 0,8299 | 0,4457 |
| LinearSVM Sqrt-Balanced Tuned (Val) | 0,7136 | 0,4331 | 0,3904 | 0,2321 | — | — |
| **Final: LR Sqrt-Balanced Tuned (Test)** | **0,6603** | **0,5886** | **0,3843** | **0,2704** | **0,8267** | **0,4391** |

### Pemetaan Milestone (`M1–M7`) terhadap Pertanyaan Masalah & Bukti Hasil
| Milestone | Pertanyaan Terjawab | Ringkasan Temuan & Bukti Hasil Empiris | Lokasi Laporan & Artefak Bukti |
| :--- | :---: | :--- | :--- |
| **M1 (UTS)** — Data Understanding & Baseline | **Q1** | Audit dataset CFPB, eliminasi fitur bocor (`Timely response?` V=0,7767; `Company public response` V=0,2179), dan *baseline* teks (F1-macro **0,1718**). | `notebooks/01`–`04`, `experiments/baseline/` |
| **M2 (P9)** — Probabilistic & Margin ML | **Q2, Q3** | Penggabungan fitur terstruktur (`Company` V=0,5290) menaikkan F1-macro `K1 (LR)` ke **0,3169** (+0,1451), mengungguli `K2 (MNB)` **0,2827**, `K3 (LinearSVM)` **0,2958**, & `K4 (RF)` **0,1810**; uji stabilitas `Stratified 5-Fold` (**0,3021 ± 0,0294**) & `GroupKFold` (**0,2926**). | `reports/M2/`, `notebooks/05`, `experiments/candidate_models/` |
| **M3 (P10)** — Feature Engineering & Selection | **Q2** | Fitur rekayasa (`Bigram + OHE + Num`) meningkatkan PR-AUC (**0,4457 → 0,4493**) & MCC (**0,1732**), sedangkan `SelectKBest(chi2)` (`k=3000`/`5000`) menurunkan F1-macro (**0,3125** / **0,3030**) sehingga fitur lengkap dipertahankan. | `reports/M3/`, `notebooks/06`, `experiments/feature_experiments/` |
| **M4 (P11)** — Text Mining & NLP Konvensional | **Q2, Q3** | **TF-IDF Bigram** unggul jauh atas **BoW Unigram** pada `MultinomialNB` (F1-macro **0,2893** vs **0,1974**); pembobotan `sqrt-balanced` pada LR menaikkan F1-macro ke **0,3753**, Bal. Acc **0,5710**, dan MCC **0,2698**. | `reports/M4/`, `notebooks/06`, `experiments/feature_experiments/` |
| **M5 (P12)** — Advanced Evaluation & Diagnostics | **Q4** | Audit 5 area diagnostik: pasangan error terbesar `Closed with explanation` ↔ `Closed with non-monetary relief` (**10.163** kasus), segmen terlemah `Checking/savings` (F1 **0,2334**), kurva ROC/PR (**0,8267** / **0,4391**), & *Learning Curve* konvergen (bebas *overfitting* parah). | `reports/M5/`, `notebooks/09`, `results/error_analysis/`, `results/figures/` |
| **M6 (P13)** — Hyperparameter Tuning & Selection | **Q3** | `RandomizedSearchCV` 5-Fold menetapkan `LR Sqrt-Balanced (C=1.0, bigram 5000)` dengan MCC tertinggi (**0,2701**), Bal. Acc **0,5729**, F1-macro **0,3755**, dan waktu latih lebih cepat (**24,20 dtk**). | `reports/M6/`, `notebooks/07`–`08`, `experiments/hyperparameter_tuning/` |
| **M7 (P14)** — Explainability & Finalization | **Q1–Q4** | Evaluasi final *hold-out test set* (`n=43.563`): F1-macro **0,3843**, Bal. Acc **0,5886**, MCC **0,2704**, ROC-AUC **0,8267**; interpretasi koefisien *log-odds* (`Experian`, `Atlanticus`, `Coinbase`, `Kriya Capital`); paket *reproducibility* lengkap. | `reports/M7/`, `reports/final_report/`, `notebooks/09`, `models/final_model/` |

---

## Struktur Repositori
- `docs/` — Ringkasan proyek, formulasi masalah, deskripsi dataset, dan referensi.
- `data/` — Dataset mentah (`raw/`), data terproses (`processed/`), dan dokumentasi data.
- `src/` — Modul Python modular (`data_preprocessing.py`, `feature_engineering.py`, `feature_selection.py`, `models.py`, `evaluation.py`, `visualization.py`).
- `notebooks/` — 9 notebook terurut (`01_data_understanding.ipynb` s.d. `09_final_model_evaluation.ipynb`) yang seluruhnya telah dieksekusi penuh.
- `experiments/` — Log dan tabel hasil eksperimen per tahapan.
- `results/` — Grafik 300 DPI (`figures/`), tabel (`tables/`), evaluasi akhir (`evaluation/`), dan analisis kesalahan (`error_analysis/`).
- `models/` — Model final terserialisasi (`final_model/final_model.joblib`) dan `model_config.json`.
- `reports/` — Dokumentasi Milestone `M2`–`M7` dan **Laporan Presentasi Final PDF** (`reports/final_report/IF2116-ML-KeluhanPelanggan-A12_Final_Report.pdf`).
- `reproducibility/` — Spesifikasi lingkungan, pengelolaan `random_state`, `experiment_config.json`, dan panduan eksekusi ulang.

### Penjelasan Lengkap 9 Notebook (`notebooks/01`–`09`)
Seluruh *notebook* telah dieksekusi penuh secara berurutan dan mengimpor fungsi modular dari `src/`:

| No | Notebook | Fokus & Tugas yang Ditangani | Keluaran / Artefak Utama |
| :---: | :--- | :--- | :--- |
| **01** | `01_data_understanding.ipynb` | Memuat dataset mentah (`250.000 × 16`), mengaudit *missing values*, duplikat, rentang tanggal, serta deteksi *data leakage* pasca-respons via Cramér's V. | Ringkasan audit skema & daftar kolom bocor (`Timely response?`, `Company public response`) |
| **02** | `02_eda.ipynb` | Analisis distribusi 5 kelas target (`264,09:1`), proporsi respons per perusahaan (`Company`), panjang teks, dan n-gram teratas per kelas. | Grafik 300 DPI di `results/figures/eda_*.png` |
| **03** | `03_preprocessing.ipynb` | Pembersihan baris target kosong (`217.812` valid), pembuatan fitur numerik (`delay_days`, `text_word_count`, `has_narrative`), & split *stratified* 60/20/20. | Data bersih Train / Validation / Test di `data/processed/` |
| **04** | `04_baseline_model.ipynb` | Membangun dan mengevaluasi `DummyClassifier` serta *Baseline* `LogisticRegression` (TF-IDF teks saja) sebagai tolok ukur awal. | `experiments/baseline/` & `baseline_confusion_matrix.png` |
| **05** | `05_candidate_models.ipynb` | Melatih 4 kandidat fitur gabungan (`LR`, `MultinomialNB`, `LinearSVM`, `Random Forest`) + uji kestabilan `Stratified 5-Fold CV` & *stress test* `GroupKFold`. | `experiments/candidate_models/` (`candidate_cv_and_group_metrics.csv`) |
| **06** | `06_advanced_experiments.ipynb` | Eksperimen fitur **M3** (`Exp A–D`, `SelectKBest(chi2)`), perbandingan **NLP M4** (`BoW` vs `TF-IDF`), strategi *imbalance* (`balanced` vs `sqrt-balanced`), & `Voting Soft Ensemble`. | `experiments/feature_experiments/feature_and_nlp_experiments.csv` |
| **07** | `07_hyperparameter_tuning.ipynb` | *Hyperparameter tuning* `RandomizedSearchCV` (5-Fold CV, `scoring='f1_macro'`) pada `LR` dan `LinearSVM` `sqrt-balanced`, membandingkan sebelum vs sesudah tuning. | `experiments/hyperparameter_tuning/tuning_comparison.csv` |
| **08** | `08_model_comparison.ipynb` | Menggabungkan seluruh hasil eksperimen (`04–07`), membandingkan metrik, deviasi CV, dan efisiensi waktu latih, lalu menetapkan model final. | `experiments/model_comparison/`, `results/tables/`, `model_comparison.png` |
| **09** | `09_final_model_evaluation.ipynb` | Melatih ulang model terpilih pada data latih penuh, mengevaluasi **satu kali** pada *hold-out test set*, menyimpan model, serta menjalankan diagnostik M5 (*error*, segmen, ROC/PR, *learning curve*) & interpretasi koefisien M7. | `models/final_model/`, `results/evaluation/`, `results/error_analysis/`, `final_*.png` |

---

## Cara Instalasi & Menjalankan Eksperimen

### A. Menjalankan Secara Lokal
```bash
pip install -r requirements.txt
```
Pastikan berkas dataset `data/raw/complaints.csv` tersedia (lihat `data/README.md`), lalu jalankan notebook secara berurutan dari `notebooks/01_data_understanding.ipynb` hingga `notebooks/09_final_model_evaluation.ipynb`. Lihat panduan lengkap pada `reproducibility/run_instructions.md`.

### B. Menjalankan di Google Colab (Direkomendasikan untuk Uji Coba Cepat)
Karena kesembilan notebook saling bergantung (`src/` dan hasil antara di `data/processed/`, `experiments/`, `models/`), **jangan membuka file `.ipynb` secara terpisah tanpa meng-clone repositori**. Gunakan satu notebook Colab baru sebagai *runner* dan jalankan sel berikut secara berurutan:

1. **Clone repositori & instal dependensi:**
   ```python
   !git clone https://github.com/Tcerz/IF2116-ML-KeluhanPelanggan-A12.git
   %cd /content/IF2116-ML-KeluhanPelanggan-A12
   !pip install -q -r requirements.txt
   ```

2. **Masukkan dataset `complaints.csv` ke `data/raw/`** *(dataset tidak ikut di GitHub karena ukuran file; pilih salah satu cara)*:
   - **Cara 1 — Upload langsung dari komputer:**
     ```python
     from google.colab import files
     import shutil
     uploaded = files.upload()  # pilih file complaints.csv
     shutil.move('complaints.csv', 'data/raw/complaints.csv')
     ```
   - **Cara 2 — Salin dari Google Drive** *(lebih cepat untuk file besar)*:
     ```python
     from google.colab import drive
     drive.mount('/content/drive')
     !cp "/content/drive/MyDrive/complaints.csv" data/raw/complaints.csv
     ```

3. **Jalankan seluruh pipeline (`01` s.d. `09`) secara berurutan:**
   ```python
   import subprocess, glob
   for nb in sorted(glob.glob('notebooks/*.ipynb')):
       print('Menjalankan:', nb)
       subprocess.run(
           ['jupyter', 'nbconvert', '--to', 'notebook', '--execute', '--inplace', nb],
           check=True
       )
   ```
   > **Catatan:** Jika ingin membuka dan menjalankan satu notebook tertentu secara manual di Colab (misal `09_final_model_evaluation.ipynb`), pastikan langkah 1–2 dan notebook `03_preprocessing.ipynb` sudah dijalankan lebih dulu, lalu tambahkan `%cd /content/IF2116-ML-KeluhanPelanggan-A12` di paling atas sel kode pertama agar impor modul `src/` dan path `data/` terbaca dengan benar.
