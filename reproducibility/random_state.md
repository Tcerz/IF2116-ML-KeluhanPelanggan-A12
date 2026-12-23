# Pengelolaan Random State & Determinisme

Untuk menjamin seluruh eksperimen bersifat deterministik dan dapat direproduksi secara identik, seluruh komponen stokastik pada repositori ini dikunci menggunakan **`RANDOM_STATE = 42`**:

1. **Sampling & Pembagian Data (`01`, `03`):**
   - Pengambilan sampel stratified dari dataset mentah menggunakan `random_state=42`.
   - Pemisahan *train / validation / test* menggunakan `train_test_split(..., stratify=y, random_state=42)`.
2. **Validasi Silang (`05`, `06`, `07`, `08`):**
   - `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
3. **Pelatihan Model & Tuning (`04`–`09`):**
   - Seluruh estimator yang memiliki komponen acak (*LogisticRegression*, *LinearSVC*, *RandomForestClassifier*, *RandomizedSearchCV*) menerima `random_state=42`.
   - Parameter konfigurasi global tercatat secara terpusat di `reproducibility/experiment_config.json` dan `models/model_config.json`.
