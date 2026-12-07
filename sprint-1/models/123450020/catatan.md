# Catatan Model 123450020

## Jalur Model
CNN 1D digunakan untuk klasifikasi tiga kondisi selang pompa berdasarkan sinyal listrik `bus_mV`, yaitu selang lurus, selang tertekuk 90 derajat, dan ujung selang dinaikkan 30 cm.

## Arsitektur dan Hyperparameter
- Convolutional channels: 32, 64, 64
- Kernel size: 7
- Optimizer: Adam
- Learning rate: 0.002
- Batch size: 64
- Epoch: 25
- Weight decay: 0.0001
- Batch Normalization
- Dropout: 0.2

## Ablation 1 — Pengaruh Mean per Jendela

Membandingkan CNN baseline (M0) dengan CNN yang menghilangkan mean per jendela (M1).

| Varian | Validation Accuracy | Validation Macro F1 |
|---|---:|---:|
| M0 — Baseline CNN | 0.742160 | 0.747608 |
| M1 — Mean Removal | 0.770035 | 0.754853 |

**Kesimpulan:** Pada seed 1, M1 menghasilkan nilai accuracy dan macro F1 sedikit lebih tinggi dibandingkan baseline. Penghilangan mean per jendela tidak menyebabkan penurunan performa pada eksperimen ini.

## Ablation 2 — Evaluasi Kemampuan Membedakan Kondisi Selang

Evaluasi tambahan dilakukan dengan menggabungkan kelas selang lurus dan tertekuk sebagai satu kelompok, kemudian membandingkannya dengan kelas ujung selang dinaikkan.

| Evaluasi | Hasil |
|---|---:|
| F1 ujung dinaikkan vs lurus/tekuk | 0.961326 |
| Jumlah data validasi | 287 |

**Kesimpulan:** Model mampu membedakan kondisi ujung selang dinaikkan dari gabungan dua kondisi lainnya dengan F1 sebesar 0.961326. Hasil ini menunjukkan bahwa model dapat mengenali perbedaan kondisi selang pada data validasi, tetapi belum membuktikan kemampuan diagnosis beban pompa.

## Hasil Eksperimen Multi-Seed Sprint 1

Eksperimen lima seed yang telah dilakukan pada Sprint 1:

| Varian | Rata-rata Accuracy | SD Accuracy | Rata-rata Macro F1 | SD Macro F1 |
|---|---:|---:|---:|---:|
| CNN Baseline | 0.735192 | 0.013037 | 0.732293 | 0.014572 |
| CNN Mean Removal | 0.741463 | 0.021108 | 0.729261 | 0.015578 |

Hasil tersebut merupakan eksperimen lima seed pada Sprint 1 dan dicantumkan sebagai analisis tambahan, bukan diklaim sebagai tiga seed konfigurasi akhir Sprint 2.

## Keterbatasan Data

Berdasarkan pemeriksaan `daya.csv` dan protokol pengumpulan data, sensor INA219 untuk arus pompa tidak terpasang. Data listrik yang tersedia hanya berasal dari kanal kipas (`bus_mV`), sehingga sinyal pompa diamati secara tidak langsung melalui tegangan rel.

Dengan demikian, hasil eksperimen hanya mendukung evaluasi klasifikasi kondisi selang berdasarkan sinyal listrik yang tersedia. Hasil belum dapat digeneralisasikan sebagai diagnosis beban pompa secara langsung.

## Identitas Data
- Sesi: `sesi-20261117-113416`
- Seed eksperimen anggota: 1
- Validation Macro F1 baseline: 0.747608
- Validation Accuracy baseline: 0.742160
- Data hash: `9c283bca03ef20a1840af2bae31ecf48`

## Hasil Final Sprint 2 – Tiga Seed

Model CNN konfigurasi final dievaluasi menggunakan tiga seed dengan data dan pembagian train-validasi yang sama.

| Seed | Validation Accuracy | Validation Macro-F1 |
|---|---:|---:|
| 1 | 0.742160 | 0.747608 |
| 2 | 0.745645 | 0.743838 |
| 3 | 0.717770 | 0.726251 |
| Rata-rata | 0.735192 | 0.739232 |
| Standar deviasi | 0.012401 | 0.009307 |

Seluruh eksperimen menggunakan data_hash yang sama, yaitu `9c283bca03ef20a1840af2bae31ecf48`. Evaluasi hanya menggunakan data train dan validasi, tanpa menjalankan evaluasi test.

Hasil tiga seed menunjukkan rata-rata validation macro-F1 sebesar 0.739232 dengan standar deviasi 0.009307. Variasi hasil antar-seed relatif kecil. Hasil ini menjadi evaluasi konfigurasi final CNN pada Sprint 2.
