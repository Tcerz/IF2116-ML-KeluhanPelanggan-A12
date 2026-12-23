# Problem Formulation — A12 Keluhan Pelanggan

## 1. Latar Belakang
*Consumer Financial Protection Bureau* (CFPB) menerima jutaan pengaduan konsumen terkait produk dan layanan keuangan seperti pelaporan kredit, kartu kredit, penagihan utang, dan hipotek. Pemeriksaan manual terhadap volume pengaduan yang sangat besar membutuhkan waktu lama dan rentan tidak konsisten. Selain itu, jenis masalah yang sama dapat berakhir dengan kategori tanggapan perusahaan (*Company response to consumer*) yang berbeda tergantung konteks produk, isu, dan perusahaan terkait.

## 2. Identifikasi Masalah
1. **Ketidakseimbangan Kelas Berat (*Class Imbalance*):** Target terdiri atas 5 kategori (*Closed with explanation*, *Closed with non-monetary relief*, *In progress*, *Closed with monetary relief*, dan *Untimely response*) dengan rasio ketimpangan yang sangat tinggi antara kelas mayoritas dan minoritas.
2. **Risiko *Data Leakage*:** Beberapa atribut dalam basis data CFPB (seperti `Timely response?` dan `Company public response`) merupakan informasi pasca-respons yang tidak tersedia saat pengaduan masuk, sehingga wajib dikeluarkan dari fitur prediktor.
3. **Keterbatasan Representasi Teks & Generalisasi:** Tanpa atau dengan keterbatasan kolom narasi bebas, kombinasi fitur terstruktur yang berulang menuntut pemilihan metrik evaluasi yang adil (*F1-macro*, *balanced accuracy*, *MCC*) serta strategi *class weighting* dan *feature engineering* yang terukur.

## 3. Rumusan Pertanyaan Proyek
1. Bagaimana membangun *pipeline* klasifikasi teks dan atribut terstruktur yang bebas *data leakage* untuk memprediksi `Company response to consumer` dari informasi yang tersedia saat pengaduan diterima?
2. Sejauh mana penambahan fitur terstruktur, *feature engineering*, dan *feature selection* meningkatkan performa dibanding *baseline* TF-IDF teks saja?
3. Bagaimana perbandingan performa, stabilitas *cross-validation*, dan *trade-off* antar algoritma (*Logistic Regression*, *Multinomial Naive Bayes*, *Linear SVM*, dan *Random Forest*) serta pengaruh *hyperparameter tuning*?
4. Faktor fitur apa yang paling memengaruhi keputusan model final, dan pada segmen atau pola kasus apa model masih mengalami kegagalan prediksi?

## 4. Tujuan & Kriteria Keberhasilan
- Membangun *pipeline* klasifikasi multikelas *end-to-end* yang modular, deterministik, dan bebas *data leakage*.
- Membandingkan model *baseline*, kandidat, eksperimen fitur, dan model tertuning menggunakan skema validasi *Stratified K-Fold* dan *hold-out test set*.
- Menggunakan **F1-macro** sebagai metrik utama, didukung *Accuracy*, *Balanced Accuracy*, *Precision/Recall macro*, dan *Matthews Correlation Coefficient* (MCC).
- Menghasilkan interpretasi fitur yang transparan serta analisis kesalahan diagnostik untuk mendukung pengambilan keputusan yang jujur secara ilmiah.
