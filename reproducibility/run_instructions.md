# Panduan Menjalankan Ulang Eksperimen (Run Instructions)

## 1. Persiapan Lingkungan
Pastikan Python 3.11+ terpasang, lalu instal seluruh dependensi dari direktori root `IF2116-ML-KeluhanPelanggan-A12/`:

```bash
pip install -r requirements.txt
```

## 2. Verifikasi Dataset
Pastikan berkas `data/raw/complaints.csv` tersedia (lihat `data/README.md` untuk tautan unduh resmi CFPB).

## 3. Urutan Eksekusi Pipeline
Jalankan kesembilan notebook secara berurutan dari direktori root repositori:

1. `notebooks/01_data_understanding.ipynb` — audit data mentah & deteksi *leakage*
2. `notebooks/02_eda.ipynb` — analisis eksploratori & pembuatan grafik EDA
3. `notebooks/03_preprocessing.ipynb` — pembersihan & split *stratified* 60/20/20
4. `notebooks/04_baseline_model.ipynb` — evaluasi Dummy & Baseline LR
5. `notebooks/05_candidate_models.ipynb` — evaluasi 4 kandidat, 5-Fold CV & GroupKFold
6. `notebooks/06_advanced_experiments.ipynb` — eksperimen fitur M3, NLP & imbalance M4
7. `notebooks/07_hyperparameter_tuning.ipynb` — tuning `RandomizedSearchCV` (M6)
8. `notebooks/08_model_comparison.ipynb` — komparasi menyeluruh & seleksi model final
9. `notebooks/09_final_model_evaluation.ipynb` — evaluasi akhir *test set*, diagnostik M5, interpretasi & *error analysis*

Atau jalankan sekaligus melalui Python:

```bash
python -c "import subprocess, glob; [subprocess.run(['jupyter','nbconvert','--to','notebook','--execute','--inplace',n], check=True) for n in sorted(glob.glob('notebooks/*.ipynb'))]"
```
