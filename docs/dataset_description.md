# Dataset Description — CFPB Consumer Complaint Database

## 1. Gambaran Umum
Dataset berasal dari *Consumer Financial Protection Bureau* (CFPB) *Consumer Complaint Database* yang mencatat pengaduan konsumen terhadap institusi keuangan. Satu baris merepresentasikan satu pengaduan unik (`Complaint ID`).

- **Dimensi Awal:** 250.000 baris × 16 kolom
- **Baris Valid (Target Terisi):** 217.812 baris (32.188 baris tanpa target dikeluarkan)
- **Rentang Tanggal:** 29 September 2022 – 6 Juli 2026
- **Ketersediaan Narasi Bebas:** 5.920 baris memiliki `Consumer complaint narrative` (ditandai dengan fitur biner `has_narrative`).

## 2. Kamus Fitur & Peran Kolom
| Kolom | Tipe | Peran dalam Pemodelan | Keterangan |
| :--- | :--- | :--- | :--- |
| `Product`, `Sub-product`, `Issue`, `Sub-issue` | Teks/Kategorikal | Komponen Teks (`complaint_text`) | Mendeskripsikan produk dan inti keluhan |
| `Consumer complaint narrative` | Teks bebas | Komponen Teks (opsional) | Uraian bebas konsumen bila tersedia |
| `Company`, `State`, `Submitted via`, `Tags` | Kategorikal | Fitur Terstruktur (*One-Hot*) | Atribut entitas dan kanal pengaduan |
| `Date received`, `Date sent to company` | Tanggal | Fitur Rekayasa (`delay_days`) | Selisih hari penerimaan hingga pengiriman |
| `Company response to consumer` | Kategorikal (5 kelas) | **Target (`y`)** | Kategori respons perusahaan |
| `Timely response?`, `Company public response` | Kategorikal | **Dikeluarkan (*Anti-Leakage*)** | Informasi pasca-respons |
| `Complaint ID`, `ZIP code` | ID / Kode Pos | Tidak dipakai sebagai prediktor | Pengenal unik / granularitas tinggi |

## 3. Distribusi Kelas Target (217.812 Baris Valid)
- `Closed with explanation`: 155.815
- `Closed with non-monetary relief`: 42.794
- `In progress`: 17.697
- `Closed with monetary relief`: 916
- `Untimely response`: 590

## 4. Strategi Pemisahan Data
Data dibagi secara *stratified* (`random_state=42`) dengan rasio **60% latih / 20% validasi / 20% uji** sebelum proses vektorisasi TF-IDF dan *One-Hot Encoding* agar tidak terjadi kebocoran informasi.
