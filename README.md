# MOOSE — kode dan data pendukung C601

Repositori ini mendampingi laporan individu C601 MOOSE. Jalur berkas mengikuti Lampiran A.4, “Indeks Rujukan Kode dan Data”.

| Bagian | Berkas |
|---|---|
| Perhitungan numerik | [Notebook C601](bukti/C601_Analisis_Numerik.ipynb) |
| Pelatihan estimator A-03 | [train.py](bukti/train.py) |
| Rujukan firmware dan BEMS | [bukti/rujukan](bukti/rujukan/) |
| Cuplikan rekaman dan tiga visual | [bukti/tambahan](bukti/tambahan/) |

Untuk mengulang perhitungan notebook di VS Code, pasang dependensi Python dari [requirements.txt](requirements.txt), pilih kernel yang sesuai, lalu jalankan semua sel. Notebook menyertakan data dan model yang digunakan pada perhitungan yang direproduksi. Rujukan firmware dan BEMS merupakan salinan berkas untuk menelusuri simbol yang dibahas pada laporan. Repositori ini memuat berkas pendukung laporan, sehingga kompilasi firmware atau peluncuran BEMS memerlukan proyek asal.

Commit GitHub mencatat publikasi paket rujukan ini. Versi arsip lokal notebook yang dirujuk pada laporan ialah `af4e1f8ae547`.
