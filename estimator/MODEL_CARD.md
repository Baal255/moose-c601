# Model card A-03 v1

Tanggal 28 Oktober 2026. Python 3.13.3. Status development_prototype. Sumber okupansi: 12 skenario MQ kondisional berlabel asumsi. Sumber suhu: N01 arsip asli dan N02 kampanye dipulihkan, CRC32 valid, waktu NTP asli. Sumber dan seed tersimpan dalam reports/input_manifest_sha256.json dan split_protocol.json. Data sumber tidak dimodifikasi.

Model okupansi pilihan validasi: occ__N01_0__xgboost. Balanced accuracy test 0.5400, macro F1 0.3158; hanya hasil simulasi. Referensi jurnal: occ__N01_0__N01_1__knn, test balanced accuracy 0.2428. Hasil ini belum cukup untuk klaim jumlah orang nyata atau kendali AC tanpa pengawasan.

Model suhu pilihan validasi: temp__N01_1__N02_1__xgboost. MAE test 0.4675 C, baseline 0.2341 C. Baseline menang pada test. Akurasi satu sensor atau pengurangan hardware belum terbukti. Keterbatasan: hanya satu kejadian pendinginan validasi dan satu kejadian utama test, distribusi antar zona berubah saat AC, model pohon tidak menjamin ekstrapolasi suhu di luar pelatihan.

StandardScaler hanya dalam pipeline kNN/logistic, fit pada train. XGBoost memakai fitur dalam unit asli. k kandidat 3/5/11/21, XGBoost depth 2/4. Mean/std/kurtosis untuk MQ/T/RH mengadaptasi jurnal; std ddof=1, Fisher excess kurtosis tidak bias, konstanta=0. Model suhu memakai suhu/RH current/history dari input yang dipertahankan. Riwayat suhu target tidak dipakai.

Generator v1 memakai koefisien lingkungan dari seluruh periode dan T/RH yang diulang, sehingga split ML tidak menghapus ketergantungan simulator ini. Statistik label dan hubungan okupansi ke gas adalah asumsi. Menambah skenario tidak menggantikan label lapangan. Besar baseline N02:mq1 dipertahankan dan tidak membuktikan okupansi tinggi. Pemeriksaan sederhana tidak dapat mendeteksi semua gangguan kanal.

Runtime menolak input yang tidak lengkap/gap/reboot/q invalid/MQ hampir nol. Filter heater 48jam adalah domain prototipe yang perlu dikaji ulang saat implementasi. Rentang min/max fitur memberi peringatan deskriptif, bukan detektor OOD terkalibrasi. Tidak ada confidence probabilistik, interval galat terkalibrasi, atau prediksi jumlah orang presisi.

Backend harus mempertahankan metadata validation_status, menangani unavailable, menyimpan histori, dan memastikan pemetaan kanal. Model adalah estimator; aturan/FSM dan pengiriman IR berada pada komponen lain. Tidak ada pengukuran energi AC atau klaim penghematan kWh.

Semua hasil test dilaporkan. Model dipilih dari validasi, kemudian tidak di-fit ulang memakai data test. Model dan evaluator diekspor bersama untuk audit.
