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
python .\models\123450108\run_sprint2.py --seed 3 --variasi baseline

### 6. Catatan keterbatasan data

Data yang digunakan memiliki hash `9c283bca03ef20a1840af2bae31ecf48`, dengan 287 sampel validation dan tanpa penggunaan sampel test.

Perlu dicatat bahwa sensor INA219 untuk pompa (alamat 0x41) tidak terpasang pada sesi pengambilan data. Data `daya.csv` yang tersedia berasal dari kanal INA219 kipas (0x40), sedangkan fitur `bus_mV` merepresentasikan tegangan pada jalur suplai 5 V bersama. Dengan demikian, `bus_mV` merupakan sinyal tidak langsung dan bukan pengukuran arus pompa secara langsung. Keterbatasan ini perlu dipertimbangkan ketika menginterpretasikan hasil klasifikasi.

### 7. Kesimpulan

Berdasarkan dua eksperimen ablation, konfigurasi baseline dengan dua encoder layer dan patch size 20 memberikan validation macro-F1 tertinggi pada pengujian seed 1. Konfigurasi tersebut kemudian diuji menggunakan tiga seed dan memperoleh rata-rata validation accuracy 0.717770 serta validation macro-F1 0.721310.

Seluruh hasil ini merupakan evaluasi pada validation set. Evaluasi test set belum dilakukan.
