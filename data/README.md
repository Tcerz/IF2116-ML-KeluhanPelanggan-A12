# Dokumentasi Dataset (`data/`)

## 1. Sumber & Lisensi
- **Nama Dataset:** CFPB *Consumer Complaint Database*
- **Sumber Resmi:** Consumer Financial Protection Bureau (CFPB) — [https://www.consumerfinance.gov/data-research/consumer-complaints/](https://www.consumerfinance.gov/data-research/consumer-complaints/)
- **Lisensi:** *Public Domain* (karya pemerintah Amerika Serikat, bebas digunakan untuk penelitian dan edukasi).
- **Berkas Mentah (`data/raw/complaints.csv`):** Berkas CSV utuh (250.000 baris × 16 kolom) dari arsip resmi CFPB tanpa melalui Excel sehingga terhindar dari pemotongan baris (*Excel row limit truncation*).

## 2. Alur Pemrosesan (`data/processed/`)
1. Pembuangan baris tanpa label target (`Company response to consumer` kosong: 32.188 baris), menyisakan **217.812 baris valid**.
2. Penghapusan kolom pasca-respons (`Timely response?` dan `Company public response`) untuk mencegah *data leakage*.
3. Pembersihan teks *stateless* (`clean_text`) pada gabungan `Product`, `Sub-product`, `Issue`, `Sub-issue`, dan `Consumer complaint narrative` (bila tersedia).
4. Pemisahan *stratified* 60/20/20 (`random_state=42`) menjadi:
   - `data/processed/train.csv` (60%)
   - `data/processed/val.csv` (20%)
   - `data/processed/test.csv` (20%, dikunci hingga evaluasi akhir di `09_final_model_evaluation.ipynb`)

## 3. Reproduksi Pengunduhan Data
Apabila berkas `.csv` tidak disertakan di GitHub karena batas ukuran berkas, unduh ulang data dari situs resmi CFPB atau *mirror* terverifikasi dan simpan sebagai `data/raw/complaints.csv`, lalu jalankan `notebooks/01_data_understanding.ipynb` hingga `03_preprocessing.ipynb`.
