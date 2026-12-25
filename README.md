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

## Ringkasan Masalah & Dataset
Proyek ini memprediksi kategori tanggapan perusahaan (`Company response to consumer`, 5 kelas) pada **CFPB Consumer Complaint Database** menggunakan fitur pra-respons: gabungan teks (*Product*, *Sub-product*, *Issue*, *Sub-issue*, dan *Consumer complaint narrative* bila tersedia) serta atribut terstruktur (*Company*, *State*, *Submitted via*, *Tags*, dan fitur rekayasa *delay_days*, *text_word_count*, *has_narrative*).

- **Dataset Mentah:** 250.000 baris × 16 kolom → **217.812 baris valid** setelah menghapus target kosong.
- **Ketidakseimbangan Kelas:** Rasio **264,09:1** (`Closed with explanation` 71,54% vs `Untimely response` 0,27%).
- **Anti-*Data Leakage*:** Kolom pasca-respons `Timely response?` (Cramér's V = 0,7767) dan `Company public response` (Cramér's V = 0,2179) dikeluarkan; seluruh *transformer* (`TfidfVectorizer`, `OneHotEncoder`, `StandardScaler`) di-*fit* hanya pada data latih di dalam `Pipeline`.
- **Pembagian Data (*Stratified*, `random_state=42`):** Train 130.686 (60%) / Validation 43.563 (20%) / Test 43.563 (20%).

---

## Ringkasan Hasil Model Final (Hold-Out Test Set)
Model final terpilih adalah **Logistic Regression (`sqrt-balanced`, `C=1.0`, TF-IDF Bigram `max_features=5000` + One-Hot + Fitur Numerik)** karena memberikan keseimbangan terbaik antara **MCC (0,2704)**, **Balanced Accuracy (0,5886)**, **F1-macro (0,3843)**, probabilitas terkalibrasi (**ROC-AUC 0,8267**, **PR-AUC 0,4391**), serta interpretabilitas koefisien *log-odds*.

| Model | Accuracy | Balanced Acc | F1-macro | MCC | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy (Majority Class, Val) | 0,7154 | 0,2000 | 0,1668 | 0,0000 | 0,5000 | 0,2000 |
| Baseline: TF-IDF Teks + LR (Val) | 0,7157 | 0,2025 | 0,1718 | 0,0272 | 0,7221 | 0,2889 |
| K1: LR + Struktur (Val) | 0,7253 | 0,2869 | 0,3169 | 0,1721 | 0,8299 | 0,4457 |
| LinearSVM Sqrt-Balanced Tuned (Val) | 0,7136 | 0,4331 | 0,3904 | 0,2321 | — | — |
| **Final: LR Sqrt-Balanced Tuned (Test)** | **0,6603** | **0,5886** | **0,3843** | **0,2704** | **0,8267** | **0,4391** |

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
