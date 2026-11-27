# NutriCheck Indonesia — Sistem Klasifikasi Kategori Gizi Makanan dan Minuman Indonesia Berbasis Machine Learning (Random Forest)

**Identitas Mahasiswa**
- **Nama:** Ayu Dhia Khansa
- **NIM:** 253307009
- **Kelas:** TI-3A (Teknologi Informasi - Politeknik Negeri Madiun)
- **Mata Kuliah:** Sistem Cerdas (Proyek Akhir / UAS - Modul 15)

---

## 1. Nama Aplikasi
**NutriCheck Indonesia** (Aplikasi Web Klasifikasi Kategori Kepadatan Gizi Makanan dan Minuman Khas Indonesia)

---

## 2. Masalah yang Diselesaikan
Mahasiswa dan masyarakat umum sering mengonsumsi berbagai makanan maupun minuman sehari-hari tanpa mengetahui apakah komposisi kalori, lemak, dan karbohidrat di dalamnya masih tergolong seimbang atau sudah terlalu padat energi sehingga porsinya perlu dibatasi.

Aplikasi web berbasis **Django** ini membantu pengguna mengecek kategori gizi suatu menu per 100 gram secara cepat menggunakan model **Random Forest Classifier**, sekaligus menyimpan riwayat pengecekan pengguna ke dalam database **SQLite**.

---

## 3. Dataset yang Digunakan
- **Nama Dataset:** Indonesian Food and Drink Nutrition Dataset
- **Sumber:** Kaggle (`https://www.kaggle.com/datasets/open-source-indonesian-food-nutrition` — *sesuaikan dengan URL tab Kaggle Anda*)
- **Lisensi:** CC0: Public Domain (Open Data)
- **Jumlah Data:** 1.346 baris data makanan dan minuman khas Indonesia dengan 0 *missing values*.
- **Fitur Input (4 Parameter Nutrisi per 100g):**
  1. `calories` (kkal)
  2. `proteins` (gram)
  3. `fat` (gram)
  4. `carbohydrate` (gram)
- **Target Klasifikasi (`kategori_gizi`):**
  - `0` = **Aman / Gizi Relatif Seimbang**
  - `1` = **Padat Energi / Perlu Porsi Terukur**

---

## 4. Metode yang Digunakan
1. **Preprocessing Data:** Pembersihan nama kolom, penghapusan duplikat nama menu, validasi tipe data numerik, dan pengecekan nilai kosong (*missing values*).
2. **Feature Engineering (Pelabelan Target):** Pembentukan label biner berdasarkan indeks kepadatan makronutrien per 100 gram yang mempertimbangkan kontribusi kalori, lemak, dan karbohidrat terhadap kandungan protein.
3. **Pembagian Data (*Train/Test Split*):** 70% data latih (**942 sampel**) dan 30% data uji (**404 sampel**) menggunakan `stratify=y` dan `random_state=42`.
4. **Algoritma Pemodelan:** **Random Forest Classifier** (`n_estimators=100`, `max_depth=6`, `random_state=42`) menggunakan library `scikit-learn`.
5. **Integrasi Aplikasi Web:** Model terlatih disimpan ke format `.joblib` (`ml_engine/model_gizi.joblib`) dan dimuat langsung oleh backend **Django** (`predictor/views.py`) untuk melayani prediksi *real-time*, pencarian 1.346 menu dataset, penyimpanan riwayat SQLite, dan tampilan metrik evaluasi.

---

## 5. Hasil dan Evaluasi Model (Split 70% Training / 30% Testing)

Pengujian pada **404 sampel data uji (30%)** menghasilkan performa berikut:

| Metrik Evaluasi | Nilai |
| :--- | :---: |
| **Accuracy** | **97.03%** |
| **Precision** | **95.87%** |
| **Recall** | **94.31%** |
| **F1-Score** | **95.08%** |

**Confusion Matrix (404 Sampel Uji):**

| Aktual \ Prediksi | Prediksi: Aman / Seimbang (0) | Prediksi: Padat Energi (1) |
| :--- | :---: | :---: |
| **Aktual: Aman / Seimbang (0)** | **True Negative (TN): 276** | False Positive (FP): 5 |
| **Aktual: Padat Energi (1)** | False Negative (FN): 7 | **True Positive (TP): 116** |

**Tingkat Pengaruh Fitur (*Feature Importance*):**
- `calories`: **49.1%**
- `carbohydrate`: **24.0%**
- `fat`: **14.3%**
- `proteins`: **12.6%**

---

## 6. Cara Menjalankan Aplikasi

1. Buka folder proyek `UAS_Siscer_Gizi` di terminal (PowerShell / VS Code).
2. Buat dan aktifkan *virtual environment*:
   ```powershell
   py -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
3. Instal seluruh dependensi yang diperlukan:
   ```powershell
   pip install -r requirements.txt
   ```
4. *(Opsional)* Latih ulang model dan bangkitkan file `.joblib` serta `.json`:
   ```powershell
   python ml_engine/train_model.py
   ```
5. Jalankan migrasi database SQLite dan server web Django:
   ```powershell
   python manage.py migrate
   python manage.py runserver
   ```
6. Buka browser dan akses **`http://127.0.0.1:8000/`**.

---

## 7. Refleksi Singkat
- **Hal yang Berhasil:** Alur *end-to-end* dari pelatihan model *Random Forest* hingga integrasi ke dalam aplikasi web Django berjalan mulus tanpa *error*. Fitur pencarian langsung terhadap seluruh 1.346 menu CSV serta tombol isi cepat memudahkan pengujian variasi makanan dan minuman Indonesia.
- **Keterbatasan Sistem:** Nilai nutrisi pada dataset menggunakan takaran standar per **100 gram**, bukan takaran satu porsi saji riil (misalnya 1 piring nasi goreng atau 1 gelas minuman), serta belum mencakup parameter **gula tambahan** dan **natrium/garam** karena keterbatasan kolom pada dataset.
- **Insight Evaluasi:** Dari hasil *feature importance* (49,1%) dan *confusion matrix* (hanya 5 *false positive* dan 7 *false negative* dari 404 data uji), kandungan **kalori** dan **karbohidrat** terbukti menjadi indikator paling dominan dalam membedakan menu padat energi dengan menu yang relatif seimbang.
