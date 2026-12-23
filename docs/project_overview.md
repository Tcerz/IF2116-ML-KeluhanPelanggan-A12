# Project Overview — IF2116-ML-KeluhanPelanggan-A12

## 1. Identitas Proyek
- **Project ID:** A12 (`IF2116-ML-KeluhanPelanggan-A12`)
- **Judul Proyek:** Prediksi Respons Perusahaan terhadap Pengaduan Konsumen CFPB Menggunakan TF-IDF dan *Classical Machine Learning*
- **Mata Kuliah:** IF2116 — Pembelajaran Mesin (Kelas IF-A)
- **Kategori Topik:** *Text Mining*
- **Institusi:** Program Studi S-1 Teknik Informatika, Fakultas Informatika, Universitas Mikroskil, Medan
- **Tautan Repository GitHub:** [https://github.com/Tcerz/IF2116-ML-KeluhanPelanggan-A12.git](https://github.com/Tcerz/IF2116-ML-KeluhanPelanggan-A12.git)

## 2. Anggota Kelompok
1. **Fauzan Ramadhan Harahap** — NIM 231110937
2. **Eka Satria** — NIM 231111582
3. **Mhd. Hatami** — NIM 231111710

## 3. Ringkasan Eksekutif
Proyek ini mengembangkan sistem klasifikasi multikelas berbasis *Text Mining* dan *Classical Machine Learning* untuk memprediksi kategori tanggapan perusahaan (*Company response to consumer*) terhadap pengaduan konsumen pada *Consumer Financial Protection Bureau* (CFPB) *Consumer Complaint Database*. Dengan menggabungkan representasi teks TF-IDF (*Product*, *Sub-product*, *Issue*, *Sub-issue* serta narasi pengaduan apabila tersedia) dan fitur terstruktur (*Company*, *State*, *Submitted via*, *Tags*) di dalam `Pipeline` *scikit-learn* yang bebas *data leakage*, proyek ini mengevaluasi performa model mulai dari *baseline* hingga *hyperparameter tuning*, analisis diagnostik kesalahan, dan interpretabilitas fitur.

## 4. Peta Artefak & Laporan
- **Notebook Eksperimen:** `notebooks/01_data_understanding.ipynb` hingga `notebooks/09_final_model_evaluation.ipynb`
- **Modul Kode:** `src/` (`data_preprocessing.py`, `feature_engineering.py`, `feature_selection.py`, `models.py`, `evaluation.py`, `visualization.py`)
- **Laporan Milestone:** `reports/M2/` hingga `reports/M7/`
- **Laporan Presentasi Final (PDF):** `reports/final_report/IF2116-ML-KeluhanPelanggan-A12_Final_Report.pdf`
- **Panduan Reprodusibilitas:** `reproducibility/run_instructions.md`
