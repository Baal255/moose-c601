# Hasil AI A-03 dan serah terima backend

Proyek selesai disiapkan pada 28 Oktober 2026 di folder AI_Backend untuk VS Code. Python 3.13.3, virtual environment lokal, konfigurasi debugger, build task, tes, model terlatih, dan API lokal tersedia. Ekstensi Python/Pylance/debugger sudah terpasang pada VS Code pengguna.

Ada 58 konfigurasi model tersimpan: 48 model okupansi (kNN, logistic regression, XGBoost pada 16 konfigurasi fitur) dan 10 konfigurasi soft sensor suhu XGBoost yang memuat 24 model target. kNN mengikuti struktur fitur jurnal Fidarliyan dkk.; XGBoost dan logistic regression menjadi pembanding.

## Hasil okupansi

Pilihan berdasarkan validasi: `occ__N01_0__xgboost`. Input ['N01:0']. Model dipilih dengan balanced accuracy validasi, diikuti macro F1; data test tidak dipakai memilih algoritma atau konfigurasi.

| Model | Balanced accuracy validasi | Balanced accuracy test | Macro F1 test |
|---|---:|---:|---:|
| Pilihan validasi (xgboost) | 65.3% | 54.0% | 0.316 |
| Acuan jurnal (kNN) | 52.8% | 24.3% | 0.245 |

Recall test pilihan validasi: low 63.3%, medium 2.9%, high 95.7%. Model acuan kNN belum mentransfer dengan baik ke keluarga parameter/hari yang ditahan. Pilihan XGBoost lebih baik pada validasi, tetapi hasil test masih terbatas. Ini hasil pada label **sintetis**, bukan akurasi menghitung orang sebenarnya. Pipeline dapat diintegrasikan sebagai prototipe; status `simulation_only` wajib dipertahankan.

Kelas low berarti okupansi relatif <1/3, medium [1/3,2/3), high >=2/3 sesuai asumsi generator. Kapasitas fisik dan jumlah orang aktual tidak tersedia. Low mencakup nol. Tidak ada ppm CO2 atau jumlah orang presisi yang dihasilkan.

## Hasil suhu

Pilihan XGBoost berdasarkan MAE validasi: `temp__N01_1__N02_1__xgboost`. Input ['N01:1', 'N02:1']; target ['N01:0', 'N02:0']. MAE rata-rata target: validasi 0.137 C, test 0.467 C. Pembanding sederhana berupa mean suhu input + offset median yang hanya dipasang di train memberikan MAE test 0.234 C.

| Input yang dipertahankan | MAE test XGBoost C | MAE test pembanding C |
|---|---:|---:|
| N01:0 | 0.481 | 0.239 |
| N01:1 | 0.581 | 0.271 |
| N02:0 | 0.600 | 0.385 |
| N02:1 | 0.523 | 0.330 |
| N01:0,N01:1 | 0.465 | 0.292 |
| N01:0,N02:0 | 0.621 | 0.244 |
| N01:0,N02:1 | 0.432 | 0.319 |
| N01:1,N02:0 | 0.689 | 0.279 |
| N01:1,N02:1 | 0.467 | 0.234 |
| N02:0,N02:1 | 0.599 | 0.189 |

MAE pilihan XGBoost per hari test:

| Hari WIB | XGBoost C | Pembanding C |
|---|---:|---:|
| 2026-10-24 | 0.659 | 0.288 |
| 2026-10-26 | 0.070 | 0.123 |

Pada percobaan awal ini XGBoost belum mengalahkan pembanding sederhana pada data test. Keuntungan pada validasi tidak bertahan pada kejadian pendinginan test. Model tetap disertakan agar dapat direproduksi dan dievaluasi oleh backend engineer. Hasil ini belum mendukung pelepasan sensor fisik atau klaim satu sensor sudah cukup. Kanal tetap disebut N01:0/N01:1/N02:0/N02:1 karena pemetaan ke S1-S4 belum terkonfirmasi.

## Cara melihat dan menjalankan di VS Code

1. Buka folder AI_Backend. Interpreter sudah diarahkan ke `.venv/Scripts/python.exe`.
2. Jalankan `demo.py` melalui F5, pilihan **Backend inference demo**, untuk melihat prediksi dua tugas.
3. F5 **FastAPI localhost** menjalankan API. Dokumentasi interaktif berada di `http://127.0.0.1:8000/docs`.
4. Terminal: `.\.venv\Scripts\python.exe -m pytest -q` untuk tes.
5. Build task **AI: train and evaluate new run** membuat percobaan di `runs/` dan mempertahankan model hasil evaluasi saat ini. Training memerlukan dataset sumber di Data_Sintetis; lihat README.

## Yang dikirim ke backend engineer

Kirim `dist/A03_AI_Backend_v1.zip`. Paket mencakup model, scaler kNN, registry/konfigurasi fitur, kode prediksi, API FastAPI, contoh request/response, lock dependensi, laporan, tes, Dockerfile opsional, dan petunjuk setup. Backend Python dapat memanggil fungsi langsung; Node/Java/PHP dapat mengirim HTTP ke layanan Python. Link Colab atau sesi VS Code tidak dibutuhkan untuk menjalankan prediksi.

Notebook tidak diperlukan. Paket ini berjalan lokal menggunakan CPU tanpa API AI eksternal. Dockerfile disediakan, tetapi build Docker belum dijalankan pada PC ini. Pengujian lokal Python dan paket ZIP menjadi bukti integrasi yang digunakan.

## Protokol evaluasi

Suhu memakai rekaman nyata, hari train 19/20/21/23/25 Oktober, validasi 22, test 24/26. Ini holdout per hari/kejadian, bukan peramalan urutan waktu maju. Tidak ada suhu target atau kanal yang dilepas pada input model.

Okupansi memakai train S01/S02/S04/S05/S06 pada hari train, validasi S03/S07/S08 pada 22 Oktober, test S09-S12 pada 24/26 Oktober. Jadwal validasi dipilih agar semua tiga kelas terwakili. Keluarga slow clearance/weak gas response berada di test. Generator memakai statistik lingkungan seluruh periode dan mengulang lintasan T/RH, sehingga pengujian ini belum menjadi validasi fisik independen.

Fitur memakai jendela kausal `(t-300s,t]`, tepat 10 rekaman 30 detik. Ekstraksi dilakukan setiap 5 menit saat pelatihan, tanpa jendela saling bertumpang tindih. Baris gap, reboot, missing, nilai kualitas tidak nol, dan MQ <=1mV pada input ditolak. Mask fault oracle simulator tidak dipakai sebagai fitur atau sebagai penentu kualitas runtime. Pergeseran N02:mq1 dapat lolos pemeriksaan nilai sederhana dan tetap menjadi keterbatasan.

Filter heat_s>=48jam merupakan batas domain prototipe pelatihan, bukan aturan universal pemanasan ulang MQ. Backend perlu mengirim counter yang sama; bila counter hilang atau berada di bawah filter, prototipe mengembalikan unavailable. Penyesuaian domain ini harus disertai evaluasi ulang.

Training dibalanskan dengan subsampling kelas mayoritas saja, tanpa menggandakan baris kelas minoritas. Test dibiarkan pada distribusi aslinya. Skala dan model hanya dipasang pada train. Fitur tanggal, label, ID skenario, jadwal event, dan gas laten tidak dipakai. Prediksi menggunakan akhir window sebagai target label, termasuk perubahan kelas di dalam window.

## Kontrak dan kualitas keluaran

`estimate_status=available` hanya berarti input bisa diproses. `quality_status=degraded` menandai fitur di luar rentang train; status ini bukan probabilitas kesalahan. Input invalid memberi nilai prediksi null, bukan kelas low. `neighbor_vote_fraction` milik kNN adalah fraksi suara tetangga, bukan confidence terkalibrasi.

Prediksi okupansi bersifat stateless. Penyimpanan histori sensor, sinkronisasi dua controller, kebijakan smoothing/histeresis, dan keputusan perintah AC perlu diatur backend. Paket ini menghasilkan estimasi dan tidak mengirim perintah AC.

Lihat `MODEL_CARD.md`, `reports/`, `models/registry.json`, dan contoh JSON untuk rincian.
