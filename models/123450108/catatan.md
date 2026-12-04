# Komparasi Eksperimen Model – Tim 24

## 1. Deskripsi Eksperimen

Eksperimen dilakukan untuk membandingkan performa beberapa model dalam diagnosis kondisi selang pompa berdasarkan sinyal sensor dari data primer Tim 24. Terdapat tiga kondisi pengujian, yaitu selang lurus, selang tertekuk 90 derajat, dan ujung selang dinaikkan 30 cm.

## 2. Dataset dan Konfigurasi

| Komponen | Keterangan |
|---|---|
| Jenis data | Data primer Tim 24 |
| Sesi | `sesi-20261117-113416` |
| Sumber sinyal | Tegangan bus 5V (`bus_mV`) |
| Sampling rate | 200 Hz |
| Window | 1 detik (200 sampel) |
| Stride | 0,5 detik |
| Input model | `[N, 1, 200]` |
| Seed | 1 |
| Metrik utama | Macro F1 |

Pembagian dataset:
- Train: 818 window
- Validation: 287 window
- Test: 850 window

## 3. Hasil Komparasi Model

Pengujian dilakukan terhadap enam pendekatan model yang telah diintegrasikan pada repository Tim 24.

| Model | Validation Accuracy | Validation Macro F1 | Parameter | Durasi |
|---|---:|---:|---:|---:|
| CNN 1D | 0.7422 | **0.7476** | 43.747 | ±8 detik |
| Transformer | 0.7352 | 0.7351 | 85.123 | ±8 detik |
| SVM (Non-DL) | 0.6725 | 0.6757 | – | ±1 detik |
| Autoencoder | 0.6376 | 0.6330 | 31.523 | ±10 detik |
| Regresi Logistik | 0.5645 | 0.5577 | – | 0 detik |
| RNN (GRU) | 0.5436 | 0.5518 | 38.019 | ±9 detik |

## 4. Analisis Hasil

Berdasarkan hasil validasi dengan seed 1, CNN 1D memperoleh Validation Macro F1 tertinggi sebesar 0.7476 dengan Accuracy 0.7422. Transformer berada di posisi kedua dengan Macro F1 sebesar 0.7351, diikuti SVM sebagai pembanding non-Deep Learning sebesar 0.6757.

Hasil tersebut menunjukkan bahwa CNN 1D memberikan performa validasi terbaik pada konfigurasi eksperimen ini. Transformer juga menunjukkan performa kompetitif dalam mengenali pola sinyal sensor.

## 5. Artefak Eksperimen

Hasil eksperimen disimpan dalam beberapa artefak evaluasi, antara lain:
- `metrics.json`: metrik evaluasi model.
- `pred_val.npy`: hasil prediksi data validasi.
- `tambahan.json`: informasi tambahan eksperimen.

Pemeriksaan `data_hash` dilakukan untuk memastikan kesesuaian dataset dengan manifest yang digunakan.

## 6. Kesimpulan

Eksperimen berhasil menghasilkan komparasi enam pendekatan model menggunakan data primer Tim 24. CNN 1D memperoleh Validation Macro F1 tertinggi sebesar 0.7476, diikuti Transformer sebesar 0.7351 dan SVM sebesar 0.6757.

Pengujian ini masih menggunakan satu seed dan berfokus pada data validasi. Eksperimen lanjutan diperlukan melalui pengujian beberapa seed, tuning hiperparameter, dan evaluasi data test untuk memperoleh gambaran performa yang lebih menyeluruh.