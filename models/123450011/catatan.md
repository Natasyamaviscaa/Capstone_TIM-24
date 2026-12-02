# Catatan model 123450011 (RNN / GRU)

## Alasan optimizer
Adam (lr=1e-3) dipilih karena adaptif terhadap gradien sekuensial deret waktu arus 200 Hz dan konvergen stabil pada ukuran batch kecil.

## Regularisasi
Dropout (p=0.2) sebelum lapisan linear klasifikasi, pemisahan blok ketat (anti-kebocoran blok), serta normalisasi Z-score yang dihitung hanya dari data latih.

## Pencarian hyperparameter (tabel)
| Konfigurasi | Arsitektur | lr | Batch Size | Status |
|---|---|---|---|---|
| rnn_gru_h64_seed1 | GRU (hidden=64, 1 layer) | 1e-3 | 64 | Menunggu data primer daya.csv kanal pompa valid |

## Ablation (>= 2)
1. Ablasi kanal input: pembandingan kanal pompa (target) vs. kanal non-pompa (kipas pada sesi 20261117-113416 ditolak eksplisit oleh src/protokol/data.py).
2. Ablasi normalisasi: normalisasi Z-score murni statistik data latih vs. tanpa normalisasi per kanal.

## Hasil 3 seed konfigurasi akhir
- Status saat ini (sesi-20261117-113416, data_hash 8eddd811170ad8557a249eb5b389569c): pelatihan RNN ditahan karena daya.csv hanya memuat kanal kipas sehingga muat() mengembalikan ValueError dan metrics.json belum dihasilkan secara sah dari data primer kanal pompa.
