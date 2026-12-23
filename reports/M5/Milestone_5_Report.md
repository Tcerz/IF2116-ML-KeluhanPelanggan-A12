# Laporan Milestone 5 (Pertemuan 12) — Advanced Evaluation & Diagnostic Analysis

- **Project ID:** A12 (`IF2116-ML-KeluhanPelanggan-A12`)
- **Anggota Kelompok:**
  1. Fauzan Ramadhan Harahap — NIM 231110937
  2. Eka Satria — NIM 231111582
  3. Mhd. Hatami — NIM 231111710

## Ringkasan Temuan Diagnostik (`notebooks/09_final_model_evaluation.ipynb`)
1. **Error Distribution Analysis:** Dari 43.563 sampel uji, pasangan kesalahan terbanyak adalah `Closed with explanation` → `Closed with non-monetary relief` (6.869 kasus) dan sebaliknya (3.294 kasus), serta `In progress` → `Closed with explanation` (2.471 kasus).
2. **Segment-Based Performance Analysis:**
   - Segmen produk `Debt collection` mencapai F1-macro tertinggi (**0,3607**, Acc 0,7019), sedangkan `Checking or savings account` terendah (**0,2334**, Acc 0,4247).
   - Pengaduan yang memiliki narasi bebas (`has_narrative=1`, n=1.123) memperoleh F1-macro lebih tinggi (**0,3974**) dibanding tanpa narasi (**0,3828**).
3. **Diagnostic Curves (ROC & PR):** Model menghasilkan **ROC-AUC macro 0,8267** dan **PR-AUC macro 0,4391**, menunjukkan kemampuan pemeringkatan probabilitas yang baik meski *precision* kelas minoritas masih rendah akibat tumpang tindih fitur.
4. **Learning Curve Analysis:** Kurva *training* dan *validation* konvergen tanpa jarak *overfitting* lebar, menandakan batas performa disebabkan oleh kapasitas informasi fitur (bukan varians model berlebih).
5. **GroupKFold Stress Test (`05`):** Penurunan moderat dari Stratified CV (0,3021 → 0,2926 pada K1) menunjukkan ketergantungan sebagian pada pola kategori masalah historis.
