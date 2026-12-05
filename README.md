# Seleksi variabel churn: RF, EFI, SA, GA, dan hybrid SA-GA

Website statis hasil Project Final KSI, dengan menu:

- **Beranda**: latar belakang (mengapa data churn perlu seleksi variabel), alur penelitian, lima metode, temuan utama, dan cara memakai simulator.
- **Simulator** (GA, SA, hybrid SA-GA): semua hyperparameter bisa diatur dengan penanda nilai optimal. Prosesnya diikuti langkah demi langkah dengan animasi kromosom, dan setiap run disimpan untuk dibandingkan. Data dipilih dari D1-D4 atau diunggah sebagai CSV.
- **Hasil eksperimen**: ringkasan, eksplorasi per konfigurasi, dan sensitivitas parameter.
- **Metodologi & Referensi**: rumus, sumber parameter, contoh langkah dari log, dan paper penunjang.

Fitness di simulator memakai Random Forest yang mengikuti RF proxy eksperimen (50 pohon, max_features sqrt, class weight balanced, inner CV). Supaya cepat, split dicari pada fitur yang sudah dibinning (maksimal 32 bin) dan evaluasi dibagi ke beberapa Web Worker paralel (`worker.js`). Logika SA/GA/hybrid ada di `engine.js`, sedangkan tampilan simulator di `sim.js`.

Folder `data/` diekspor oleh `tools/export_website_data.py` di repository project: hasil agregat, log fitness, dan sampel stratified 1.500 baris per dataset publik (tanpa kolom ID) untuk simulator.

Menjalankan secara lokal: `python -m http.server` di folder ini, lalu buka `http://localhost:8000`.
