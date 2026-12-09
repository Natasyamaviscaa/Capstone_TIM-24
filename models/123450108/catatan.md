# Catatan Model Transformer — 123450108

## Sprint 2

### 1. Tujuan eksperimen

Sprint 2 dilakukan untuk mengevaluasi penyempurnaan model Transformer berdasarkan hasil Sprint 1. Eksperimen mencakup dua variasi ablation dan pengujian konfigurasi akhir menggunakan tiga seed.

Evaluasi pengembangan menggunakan validation set. Test set tidak digunakan dalam eksperimen ini.

### 2. Konfigurasi model

Konfigurasi baseline mempertahankan pengaturan utama Sprint 1:

| Parameter | Nilai |
|---|---:|
| Epoch | 30 |
| Learning rate | 0.001 |
| Batch size | 64 |
| Weight decay | 0.01 |
| Dimensi embedding | 64 |
| Jumlah encoder layer | 2 |
| Jumlah attention head | 4 |
| Feed-forward dimension | 128 |
| Dropout | 0.1 |
| Patch size | 20 |
| Maksimum token | 256 |
| Optimizer | Adam |

### 3. Ablation study

Dua variasi diuji menggunakan seed 1 dengan parameter lain dipertahankan.

| Konfigurasi | Perubahan | Val accuracy | Val macro-F1 |
|---|---|---:|---:|
| Baseline | 2 layer, patch 20 | 0.731707 | 0.737011 |
| Patch 10 | Patch size 20 menjadi 10 | 0.728223 | 0.725802 |
| Layer 1 | Encoder layer 2 menjadi 1 | 0.703833 | 0.702699 |

Hasil menunjukkan bahwa kedua variasi belum memberikan peningkatan dibandingkan baseline. Pengurangan jumlah encoder layer menjadi satu menghasilkan penurunan performa yang lebih besar. Oleh karena itu, konfigurasi baseline dipilih untuk pengujian tiga seed.

### 4. Pengujian tiga seed

Konfigurasi baseline diuji menggunakan seed 1, 2, dan 3.

| Seed | Val accuracy | Val macro-F1 | Durasi |
|---|---:|---:|---:|
| 1 | 0.731707 | 0.737011 | 7.47 detik |
| 2 | 0.703833 | 0.706922 | 6.35 detik |
| 3 | 0.717770 | 0.719998 | 6.31 detik |
| **Rata-rata** | **0.717770** | **0.721310** | **6.71 detik** |

Rata-rata dihitung dari tiga hasil validation. Perbedaan skor antar-seed menunjukkan adanya variasi performa akibat inisialisasi bobot model.

### 5. Reproduksi eksperimen

Perintah untuk menjalankan eksperimen:

```powershell
python .\models\123450108\run_sprint2.py --seed 1 --variasi baseline
python .\models\123450108\run_sprint2.py --seed 1 --variasi patch10
python .\models\123450108\run_sprint2.py --seed 1 --variasi layer1

python .\models\123450108\run_sprint2.py --seed 1 --variasi baseline
python .\models\123450108\run_sprint2.py --seed 2 --variasi baseline
python .\models\123450108\run_sprint2.py --seed 3 --variasi baseline```

### 6. Catatan keterbatasan data

Data yang digunakan memiliki hash `9c283bca03ef20a1840af2bae31ecf48`, dengan 287 sampel validation dan tanpa penggunaan sampel test.

Perlu dicatat bahwa sensor INA219 untuk pompa (alamat 0x41) tidak terpasang pada sesi pengambilan data. Data `daya.csv` yang tersedia berasal dari kanal INA219 kipas (0x40), sedangkan fitur `bus_mV` merepresentasikan tegangan pada jalur suplai 5 V bersama. Dengan demikian, `bus_mV` merupakan sinyal tidak langsung dan bukan pengukuran arus pompa secara langsung. Keterbatasan ini perlu dipertimbangkan ketika menginterpretasikan hasil klasifikasi.

### 7. Kesimpulan

Berdasarkan dua eksperimen ablation, konfigurasi baseline dengan dua encoder layer dan patch size 20 memberikan validation macro-F1 tertinggi pada pengujian seed 1. Konfigurasi tersebut kemudian diuji menggunakan tiga seed dan memperoleh rata-rata validation accuracy 0.717770 serta validation macro-F1 0.721310.

Seluruh hasil ini merupakan evaluasi pada validation set. Evaluasi test set belum dilakukan.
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
