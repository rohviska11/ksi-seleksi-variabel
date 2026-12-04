# Seleksi variabel churn: RF, EFI, SA, GA, dan hybrid SA-GA

Website statis hasil Project Final KSI. Isinya:

- **Simulator GA, SA, dan hybrid SA-GA**: semua hyperparameter bisa diatur lewat slider (dengan penanda nilai optimal), lalu prosesnya diikuti langkah demi langkah dengan animasi kromosom: seleksi, crossover, mutasi, dan generasi baru untuk GA; tetangga, Δ, peluang terima, dan keputusan untuk SA; pool, klaster KMeans, perbaikan SA, dan GA adaptif untuk hybrid. Setiap run disimpan agar pengaruh perubahan parameter bisa dibandingkan. Data bisa dipilih dari D1-D4 atau diunggah sebagai CSV. Fitness di browser memakai regresi logistik.
- **Hasil eksperimen**: ringkasan lima metode, eksplorasi per konfigurasi, sensitivitas parameter, dan metodologi.

Folder `data/` diekspor oleh `tools/export_website_data.py` di repository project: hasil agregat, log fitness, dan sampel stratified 1.500 baris per dataset publik (tanpa kolom ID) untuk simulator.

Menjalankan secara lokal: `python -m http.server` di folder ini, lalu buka `http://localhost:8000`.
