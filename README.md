# Seleksi variabel churn: RF, EFI, SA, GA, dan hybrid SA-GA

Website statis hasil Project Final KSI. Isinya:

- **Ringkasan**: perbandingan lima metode di empat dataset churn, peringkat, dan uji Friedman.
- **Eksplorasi hasil**: pilih dataset, metode, dan konfigurasi SA/GA (atau langsung konfigurasi optimal), lalu lihat metrik per fold, kurva konvergensi, confusion matrix, dan variabel terpilih.
- **Sensitivitas parameter**: pengaruh tiap parameter SA, GA, hybrid, alpha, dan RF.
- **Coba dataset sendiri**: unggah CSV, atur semua parameter, dan jalankan SA, GA, serta hybrid di browser (classifier regresi logistik).
- **Metodologi**: rumus, sumber parameter, dan contoh langkah dari log eksperimen.

Data di folder `data/` adalah hasil agregat dan log fitness yang diekspor oleh `tools/export_website_data.py` di repository project. Data pelanggan mentah tidak disertakan.

Menjalankan secara lokal: `python -m http.server` di folder ini, lalu buka `http://localhost:8000`.
