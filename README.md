# Seleksi variabel churn: RF, EFI, SA, GA, dan hybrid SA-GA

Repository ini berisi website dan notebook Project Final mata kuliah Komputasi Statistika Intensif. Penelitiannya membandingkan lima cara memilih variabel untuk model Random Forest (RF) yang memprediksi churn pelanggan telekomunikasi. Website dapat dibuka di https://rohviska11.github.io/ksi-seleksi-variabel/.

## Data

Empat dataset publik dari Kaggle dipakai. Keempatnya juga dipakai oleh Hendro dkk. (2026).

| Kode | Dataset | Pelanggan | Variabel | Churn |
|---|---|---|---|---|
| D1 | Churn in Telecoms | 3.333 | 19 | 14,5% |
| D2 | IBM Telco Customer Churn | 7.043 | 19 | 26,5% |
| D3 | Cell2Cell | 51.047 | 56 | 28,8% |
| D4 | Telecom Churn | 3.333 | 10 | 14,5% |

D4 berisi pelanggan yang sama dengan D1 dalam bentuk ringkas, sehingga hasil keduanya tidak diperlakukan sebagai dua sampel yang saling bebas.

## Alur metodologi

1. **Eksplorasi dan pembersihan data.** Distribusi target, tipe variabel, missing value, duplikasi, pencilan, dan korelasi diperiksa pada setiap dataset. Kolom identitas dibuang. Pembersihan yang berlaku per baris, misalnya mengubah teks menjadi angka, dilakukan sebelum data dibagi.

2. **Pembagian data.** Setiap dataset dibagi dengan *nested cross-validation*. Lapisan luar memakai 3 fold stratified: dua pertiga data untuk memilih variabel dan melatih model, sepertiga sisanya untuk menguji. Lapisan dalam (3 fold, hanya dari data latih) dipakai untuk menghitung fitness dan menuning RF. Imputasi dan encoding berada di dalam pipeline scikit-learn, sehingga selalu di-fit ulang dari data latih fold yang sedang berjalan.

3. **Lima metode seleksi variabel.** Setiap variabel asli diwakili satu bit dalam kromosom (1 = dipakai, 0 = dibuang).
   - **RF**: semua variabel dipakai, sebagai pembanding.
   - **RF-EFI**: RF 300 pohon dilatih, importance dijumlahkan per variabel asli, lalu variabel dengan importance di atas median dipilih.
   - **RF-SA**: *simulated annealing* 50 iterasi. Setiap langkah membalik satu bit, dan solusi yang lebih buruk masih bisa diterima dengan peluang exp(-Δ/T). Tiga pola pendinginan (linear, logaritmik, geometrik) diuji dengan dua cara menentukan suhu awal: T0 = 2p dari paper dan T0 yang dikalibrasi dari data.
   - **RF-GA**: *genetic algorithm* dengan populasi 30 dan 20 generasi. Lima kombinasi operator crossover (one-point, two-point, uniform) dan seleksi induk (tournament, roulette, rank) dibandingkan.
   - **RF-SA-GA**: hybrid yang mengikuti kerangka SAGA (Marjit dkk., 2023). Sebanyak 120 kromosom acak dikelompokkan dengan KMeans menjadi 30 klaster, lalu kromosom terbaik dari tiap klaster diperbaiki dengan SA selama 20 iterasi. Hasilnya menjadi populasi awal GA yang berjalan 50 generasi dengan peluang crossover dan mutasi adaptif.

4. **Fungsi fitness.** SA, GA, dan hybrid meminimumkan fitness yang sama (GRAS, Persamaan 25):

   Fitness(S) = 0,99 × E(S) + 0,01 × |S| / p

   E(S) adalah error klasifikasi RF proxy (50 pohon) pada inner 3-fold, |S| adalah jumlah variabel terpilih, dan p adalah jumlah seluruh variabel. Suku kedua memberi sedikit penalti untuk subset yang besar. Untuk D3, fitness dihitung pada subsampel 10.000 baris agar waktu komputasinya terjangkau.

5. **Pemilihan konfigurasi.** SA punya enam konfigurasi dan GA punya lima. Konfigurasi yang mewakili RF-SA dan RF-GA di setiap dataset dipilih dari fitness inner CV terendah. Skor data uji tidak dipakai untuk memilih.

6. **Pelatihan dan evaluasi.** Pada variabel terpilih, hyperparameter RF dituning dengan `RandomizedSearchCV` (15 kandidat, inner 3-fold, skor F1). Model terbaik dilatih ulang pada seluruh data latih, lalu diuji satu kali pada data uji fold luar. Metrik yang dilaporkan adalah accuracy, precision, recall, F1, ROC-AUC, dan PR-AUC. F1 dan PR-AUC menjadi acuan utama karena kelas churn tidak seimbang.

7. **Analisis sensitivitas.** Pada fold 1 (D1, D2, dan D4), satu parameter diubah sementara parameter lain tetap. Parameter yang diuji meliputi suhu awal, laju pendinginan, dan jumlah iterasi SA; ukuran populasi, jumlah generasi, Pc, dan Pm pada GA; tahap SA di dalam hybrid; nilai alpha; serta parameter RF.

8. **Perbandingan lintas dataset.** Peringkat metode dihitung per dataset, lalu diuji dengan uji Friedman dan *critical difference* Nemenyi.

## Temuan utama

- Tidak ada metode yang unggul di semua dataset. F1 tertinggi dicapai RF-GA di D1 (0,837) dan D4 (0,753), RF-EFI di D2 (0,637), dan RF tanpa seleksi di D3 (0,479).
- Uji Friedman tidak signifikan (p-value F1 0,33 sampai 0,49), sehingga kelima metode tidak dapat dinyatakan berbeda secara statistik.
- Seleksi variabel dapat membuang sekitar 30 sampai 55% variabel tanpa menurunkan F1 lebih dari 0,02, kecuali RF-EFI di D1 dan D4 serta RF-SA di D1.
- Dengan T0 = 2p, suhu SA terlalu tinggi untuk skala fitness 0 sampai 1, sehingga ketiga pola pendinginan memberi hasil yang sama. Kalibrasi T0 selalu memperbaiki fitness, tetapi tidak selalu memperbaiki F1.
- Hybrid SA-GA memberi fitness paling rendah di D1, tetapi tidak pernah memberi F1 tertinggi dan butuh waktu 1,7 sampai 5,6 kali GA.

## Isi repository

| Berkas atau folder | Isi |
|---|---|
| `index.html`, `style.css`, `app.js` | Halaman website: beranda, hasil eksperimen, metodologi, dan referensi |
| `sim.js`, `engine.js`, `worker.js` | Simulator GA, SA, dan hybrid yang berjalan di browser |
| `data/` | Hasil agregat, log fitness, dan sampel 1.500 baris per dataset untuk simulator |
| `notebooks/` | Notebook eksperimen beserta outputnya |
| `src/ksi_fs/` | Kode program eksperimen yang dipanggil oleh notebook |

Isi modul `src/ksi_fs`:

| Berkas | Isi |
|---|---|
| `config.py` | Seluruh nilai parameter beserta sumbernya (paper atau rancangan sendiri) |
| `data.py` | Pembacaan dan pembersihan awal keempat dataset |
| `preprocessing.py` | Imputasi, one-hot encoding, frequency encoding, dan pipeline RF |
| `fitness.py` | Fungsi fitness dengan RF proxy dan inner cross-validation |
| `sa.py` | Simulated annealing: pola pendinginan, suhu awal, dan aturan penerimaan |
| `ga.py` | Genetic algorithm: seleksi induk, crossover, mutasi, dan elitism |
| `hybrid.py` | Hybrid SA-GA: pool acak, pemilihan dengan KMeans, tahap SA, lalu GA |
| `evaluation.py` | Nested cross-validation, tuning RF, evaluasi, dan penyimpanan hasil |
| `plots.py` | Fungsi grafik yang dipakai di notebook |

Notebook di folder `notebooks/`:

| Notebook | Isi |
|---|---|
| `00_Setup_SmokeTest.ipynb` | Ringkasan data, uji kebocoran data, uji coba singkat, dan estimasi waktu |
| `01` sampai `04` | Eksperimen lengkap untuk D1 sampai D4: eksplorasi, kelima metode, sensitivitas, dan perbandingan |
| `05_Comparison_All_Datasets.ipynb` | Rekap lintas dataset dan uji Friedman-Nemenyi |

File data mentah tidak disertakan di repository ini. Untuk menjalankan ulang notebook, unduh keempat dataset dari Kaggle, simpan di folder `Dataset/` sejajar dengan `src/` dengan nama file seperti di `src/ksi_fs/data.py`, lalu jalankan notebook dari folder `notebooks/`. Output setiap sel sudah tersimpan, sehingga hasilnya dapat dibaca tanpa menjalankan ulang.

## Simulator di website

Fitness di simulator memakai RF yang mengikuti RF proxy eksperimen (50 pohon, `max_features = sqrt`, bobot kelas seimbang, inner CV). Agar cepat, nilai fitur dikelompokkan menjadi paling banyak 32 bin, dan evaluasi dibagi ke beberapa Web Worker yang berjalan paralel. Data dapat dipilih dari D1 sampai D4 atau diunggah sendiri dalam format CSV.

Untuk membuka website secara lokal, jalankan `python -m http.server` di folder ini, lalu buka `http://localhost:8000`.
