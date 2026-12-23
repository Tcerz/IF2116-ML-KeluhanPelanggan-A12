# Laporan Milestone 7 (Pertemuan 14) — Explainability, Reproducibility & Finalization

- **Project ID:** A12 (`IF2116-ML-KeluhanPelanggan-A12`)
- **Anggota Kelompok:**
  1. Fauzan Ramadhan Harahap — NIM 231110937
  2. Eka Satria — NIM 231111582
  3. Mhd. Hatami — NIM 231111710

## 1. Evaluasi Final pada Hold-Out Test Set (`n=43.563`)
- **Accuracy:** 0,6603 | **Balanced Accuracy:** 0,5886 | **F1-macro:** 0,3843 | **F1-weighted:** 0,6516
- **MCC:** 0,2704 | **ROC-AUC macro:** 0,8267 | **PR-AUC macro:** 0,4391 | **Fit time:** 33,92 s

## 2. Interpretasi Model (`results/error_analysis/top_feature_coefficients.csv`)
Koefisien *log-odds* `LogisticRegression` menunjukkan bahwa atribut perusahaan (`Company`) dan frasa topik spesifik menjadi pendorong utama prediksi kelas (mis. kata terkait rekening/kartu untuk `Closed with monetary relief`, entitas biro kredit dan jenis investigasi untuk `Closed with non-monetary relief` dan `Closed with explanation`).

## 3. Reproducibility & Finalisasi
Seluruh dependensi (`requirements.txt`, `reproducibility/environment.txt`), konfigurasi global (`reproducibility/experiment_config.json`), seed (`RANDOM_STATE=42`), dan 9 notebook terverifikasi siap direproduksi. Laporan Presentasi Final tersedia di `reports/final_report/IF2116-ML-KeluhanPelanggan-A12_Final_Report.pdf`.
