# Final Project Komputasi Statistika Intensif: GA, SA, dan Random Forest

Repository ini berisi website dan notebook untuk Project Final mata kuliah Komputasi Statistika Intensif. Proyek ini membandingkan lima metode seleksi variabel pada model *Random Forest* (RF) untuk memprediksi churn pelanggan telekomunikasi.

**Website:** https://rohviska11.github.io/ksi-seleksi-variabel/

## Data

Penelitian menggunakan empat dataset publik dari Kaggle. Keempat dataset tersebut juga digunakan dalam penelitian Hendro dkk. (2026).

| Kode | Dataset | Jumlah Pelanggan | Jumlah Variabel | Churn |
|---|---|---:|---:|---:|
| D1 | Churn in Telecoms | 3.333 | 19 | 14,5% |
| D2 | IBM Telco Customer Churn | 7.043 | 19 | 26,5% |
| D3 | Cell2Cell | 51.047 | 56 | 28,8% |
| D4 | Telecom Churn | 3.333 | 10 | 14,5% |

D4 merupakan versi ringkas dari D1 dan menggunakan data pelanggan yang sama. Karena itu, keduanya tidak diperlakukan sebagai dua sampel yang saling bebas dalam analisis.

## Metodologi

Penelitian dilakukan melalui beberapa tahapan, mulai dari eksplorasi data hingga evaluasi dan perbandingan hasil antar-dataset.

**1. Eksplorasi dan pembersihan data**

Setiap dataset diperiksa berdasarkan distribusi variabel target, tipe data, missing values, duplikasi, pencilan, dan korelasi antarvariabel. Kolom identitas yang tidak digunakan dalam pemodelan dihapus. Pembersihan yang tidak memerlukan informasi dari keseluruhan data, seperti mengubah format teks menjadi numerik, dilakukan sebelum pembagian data.

**2. Pembagian data**

Evaluasi menggunakan *nested cross-validation* dengan 3-fold stratified pada outer-fold dan 3-fold pada inner-fold. Inner-fold hanya menggunakan data latih dari outer-fold yang bersangkutan dan digunakan untuk menghitung fitness serta melakukan tuning RF.

Proses imputasi dan encoding ditempatkan dalam pipeline scikit-learn. Dengan demikian, setiap proses preprocessing di-fit ulang menggunakan data latih pada fold yang sedang berjalan untuk menghindari data leakage.

**3. Metode seleksi variabel**

Penelitian membandingkan lima metode seleksi variabel. Setiap variabel asli direpresentasikan sebagai satu bit dalam kromosom, dengan nilai 1 menunjukkan variabel digunakan dan 0 menunjukkan variabel tidak digunakan.

- **RF:** menggunakan seluruh variabel tanpa seleksi dan menjadi metode pembanding.
- **RF-EFI:** melatih RF dengan 300 pohon, menjumlahkan nilai feature importance untuk setiap variabel asli, kemudian memilih variabel dengan importance di atas median.
- **RF-SA:** menggunakan *Simulated Annealing* dengan 50 iterasi. Pada setiap iterasi, satu bit dibalik untuk menghasilkan solusi baru. Solusi yang lebih baik diterima, sedangkan solusi yang lebih buruk masih memiliki peluang diterima sebesar exp(-Δ/T). Tiga pola cooling schedule diuji, yaitu linear, logaritmik, dan geometrik. Suhu awal ditentukan melalui dua pendekatan: T0 = 2p berdasarkan paper dan T0 hasil kalibrasi dari data.
- **RF-GA:** menggunakan *Genetic Algorithm* dengan ukuran populasi 30 dan 20 generasi. Lima kombinasi operator diuji dengan melibatkan metode crossover (one-point, two-point, dan uniform) serta seleksi induk (tournament, roulette, dan rank).
- **RF-SA-GA:** merupakan metode hybrid yang mengikuti kerangka SAGA (Marjit dkk., 2023). Sebanyak 120 kromosom awal dibangkitkan secara acak, kemudian dikelompokkan menggunakan KMeans menjadi 30 klaster. Kromosom terbaik dari setiap klaster selanjutnya diperbaiki menggunakan SA selama 20 iterasi. Hasilnya digunakan sebagai populasi awal GA yang dijalankan selama 50 generasi dengan probabilitas crossover dan mutasi adaptif.

**4. Fungsi fitness**

SA, GA, dan hybrid menggunakan fungsi fitness yang sama dengan mengacu pada GRAS (Persamaan 25):

Fitness(S) = 0,99 × E(S) + 0,01 × |S| / p

Dengan E(S) merupakan classification error dari RF proxy (50 pohon) berdasarkan inner 3-fold CV, |S| adalah jumlah variabel yang terpilih, dan p adalah jumlah seluruh variabel. Komponen kedua berfungsi sebagai penalti untuk subset dengan jumlah variabel yang lebih besar.

Khusus untuk D3, perhitungan fitness menggunakan subsampel sebanyak 10.000 baris untuk mengurangi waktu komputasi.

**5. Pemilihan konfigurasi**

Terdapat enam konfigurasi yang diuji pada SA dan lima konfigurasi pada GA. Untuk setiap dataset, konfigurasi yang digunakan sebagai representasi RF-SA dan RF-GA dipilih berdasarkan nilai fitness terendah pada inner CV. Hasil pada data uji tidak digunakan dalam proses pemilihan konfigurasi.

**6. Pelatihan dan evaluasi model**

Setelah variabel terpilih diperoleh, hyperparameter RF dituning menggunakan `RandomizedSearchCV` dengan 15 kandidat dan inner 3-fold CV. F1 digunakan sebagai scoring utama dalam proses tuning.

Model dengan hyperparameter terbaik kemudian dilatih ulang menggunakan seluruh data latih dan dievaluasi satu kali pada data uji di setiap outer-fold.

Evaluasi menggunakan accuracy, precision, recall, F1-score, ROC-AUC, dan PR-AUC. F1-score dan PR-AUC menjadi metrik utama karena distribusi kelas churn pada dataset tidak seimbang.

**7. Analisis sensitivitas**

Analisis sensitivitas dilakukan pada fold 1 untuk D1, D2, dan D4. Pada setiap percobaan, satu parameter diubah sementara parameter lainnya dipertahankan.

Parameter yang diuji meliputi:
- **SA:** suhu awal, cooling rate, dan jumlah iterasi.
- **GA:** ukuran populasi, jumlah generasi, probabilitas crossover (Pc), dan probabilitas mutasi (Pm).
- **Hybrid SA-GA:** parameter pada tahap SA, nilai alpha, serta parameter RF.

**8. Perbandingan antar-dataset**

Hasil setiap metode dirangking pada masing-masing dataset. Selanjutnya, perbedaan kinerja antar-metode dianalisis menggunakan uji Friedman dan dilanjutkan dengan *Nemenyi post-hoc test* melalui *critical difference diagram*.

## Hasil dan Temuan Utama

Beberapa hasil yang diperoleh dari eksperimen adalah sebagai berikut.

- Tidak ada satu metode yang memberikan hasil terbaik pada seluruh dataset. F1-score tertinggi diperoleh RF-GA pada D1 (0,837) dan D4 (0,753), RF-EFI pada D2 (0,637), serta RF tanpa seleksi variabel pada D3 (0,479).
- Hasil uji Friedman tidak menunjukkan perbedaan yang signifikan secara statistik antar-kelima metode (p-value F1 berada pada rentang 0,33–0,49).
- Seleksi variabel mampu mengurangi jumlah variabel sekitar 30–55% dengan penurunan F1-score tidak lebih dari 0,02 pada sebagian besar kondisi. Pengecualian ditemukan pada RF-EFI di D1 dan D4 serta RF-SA di D1.
- Penggunaan T0 = 2p menghasilkan suhu awal SA yang terlalu tinggi dibandingkan skala fitness (0–1). Akibatnya, ketiga cooling schedule memberikan hasil yang sama. Kalibrasi suhu awal menghasilkan fitness yang lebih baik, meskipun peningkatan tersebut tidak selalu diikuti oleh kenaikan F1-score.
- Hybrid SA-GA menghasilkan fitness terendah pada D1. Namun, metode ini tidak menghasilkan F1-score tertinggi pada dataset mana pun dan membutuhkan waktu komputasi sekitar 1,7–5,6 kali lebih lama dibandingkan GA.

## Struktur Repository

Repository ini terdiri atas beberapa folder dan file utama.

| Berkas/Folder | Keterangan |
|---|---|
| `index.html`, `style.css`, `app.js` | File utama website yang memuat halaman beranda, hasil eksperimen, metodologi, dan referensi. |
| `sim.js`, `engine.js`, `worker.js` | File untuk menjalankan simulator SA, GA, dan hybrid SA-GA melalui browser. |
| `data/` | Menyimpan hasil agregat, log fitness, dan sampel sebanyak 1.500 baris dari setiap dataset untuk kebutuhan simulator. |
| `notebooks/` | Berisi notebook eksperimen beserta output yang dihasilkan. |
| `src/ksi_fs/` | Berisi modul Python yang digunakan untuk menjalankan eksperimen. |

### Modul `src/ksi_fs/`

| File | Keterangan |
|---|---|
| `config.py` | Menyimpan nilai parameter yang digunakan beserta sumbernya, baik dari paper maupun rancangan eksperimen. |
| `data.py` | Membaca dan melakukan pembersihan awal pada keempat dataset. |
| `preprocessing.py` | Menangani imputasi, one-hot encoding, frequency encoding, dan pipeline RF. |
| `fitness.py` | Menghitung fungsi fitness menggunakan RF proxy dan inner cross-validation. |
| `sa.py` | Implementasi SA, termasuk cooling schedule, suhu awal, dan aturan penerimaan solusi. |
| `ga.py` | Implementasi GA, meliputi seleksi induk, crossover, mutasi, dan elitism. |
| `hybrid.py` | Implementasi hybrid SA-GA, mulai dari pembentukan pool acak, pengelompokan dengan KMeans, perbaikan solusi menggunakan SA, hingga proses GA. |
| `evaluation.py` | Menangani nested cross-validation, tuning RF, evaluasi model, dan penyimpanan hasil. |
| `plots.py` | Berisi fungsi untuk membuat grafik yang digunakan dalam notebook. |

### Notebook

Seluruh notebook eksperimen berada di folder `notebooks/`.

| Notebook | Keterangan |
|---|---|
| `00_Setup_SmokeTest.ipynb` | Berisi ringkasan dataset, pemeriksaan data leakage, uji coba singkat, dan estimasi waktu komputasi. |
| `01` sampai `04` | Eksperimen lengkap pada D1 hingga D4, meliputi eksplorasi data, penerapan lima metode, analisis sensitivitas, dan evaluasi. |
| `05_Comparison_All_Datasets.ipynb` | Rekap hasil dari seluruh dataset serta pengujian menggunakan Friedman dan Nemenyi. |

## Menjalankan Notebook

File data mentah tidak disertakan dalam repository. Untuk menjalankan ulang eksperimen, unduh keempat dataset dari Kaggle dan simpan dalam folder `Dataset/` yang sejajar dengan folder `src/`.

Nama file dataset perlu disesuaikan dengan yang digunakan pada `src/ksi_fs/data.py`. Setelah data tersedia, notebook dapat dijalankan dari folder `notebooks/`.

Seluruh output pada notebook juga sudah disimpan, sehingga hasil eksperimen tetap dapat dilihat tanpa harus menjalankan ulang setiap proses komputasi.

## Simulator Website

Website menyediakan simulator interaktif untuk mencoba metode SA, GA, dan hybrid SA-GA pada dataset yang tersedia. Pengguna dapat memilih dataset D1 hingga D4 atau mengunggah dataset sendiri dalam format CSV.

Perhitungan fitness pada simulator menggunakan RF proxy yang disesuaikan dengan eksperimen, yaitu 50 pohon, `max_features = sqrt`, dan class weight seimbang dengan inner CV.

Untuk mengurangi waktu komputasi, nilai fitur dikelompokkan ke dalam maksimal 32 bin. Proses evaluasi juga dibagi ke beberapa Web Worker agar dapat berjalan secara paralel di browser.

