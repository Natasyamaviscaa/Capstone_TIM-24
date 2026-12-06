# Catatan model 123450011 (RNN / GRU)

## Penyempurnaan & Alasan Desain (Sprint 1 -> Sprint 2)
- **Optimizer:** `Adam` (`lr=1e-3`) dipilih untuk stabilitas pembaruan bobot sekuensial pada jendela deret waktu 200 Hz (`200` langkah waktu x `1` kanal arus) tanpa pencarian grid hyperparameter.
- **Regularisasi & Anti-Kebocoran:** `Dropout(p=0.2)` sebelum lapisan `Linear(64, num_classes)`, pemisahan berbasis ID blok (`blok` / `ulangan_blok`), dan normalisasi Z-score dihitung hanya dari statistik data latih.
- **Kejujuran Data Sprint 2:** mengikuti aturan Sprint 2 (tanpa ambil data ulang, tanpa audio, tanpa `--final`), sesi `sesi-20261117-113416` (`data_hash: 8eddd811170ad8557a249eb5b389569c`) hanya mencatat kanal `kipas` pada `daya.csv`, sehingga pelatihan pada sesi aktual ditahan eksplisit oleh `src/protokol/data.py`.

## Ablation (>= 2) — Diagnostik Varian, Metrik, dan Kesimpulan
| Varian / Ablation | Deskripsi Perlakuan | Metrik / Hasil Terukur | Kesimpulan Satu Kalimat |
|---|---|---|---|
| **A1-Dasar (`M0` / kanal `pompa` wajib)** | Memuat sinyal target kanal `pompa` (200 Hz, jendela 1 s, buang 1 s awal) dengan normalisasi Z-score dari data latih | Sesi `sesi-20261117-113416`: `ValueError` (kanal `pompa` tidak ada; hanya `['kipas']`); `metrics.json` sesi aktual belum terbit | Tanpa kanal `pompa` pada `daya.csv`, model RNN tidak dapat dilatih secara sah untuk mendiagnosis beban pompa dari sinyal arus target. |
| **A2-Kanal (`kipas` vs `pompa`)** | Membandingkan penggunaan kanal non-target `kipas` pada `sesi-20261117-113416` terhadap syarat kanal `pompa` | Ditolak tegas oleh `_ekstrak_jendela_sesi` (`ValueError`); `0` jendela beban pompa dipakai | Menolak kanal `kipas` mencegah model RNN mempelajari pola kipas atau derau yang tidak merepresentasikan beban hidrolik pompa. |
| **A3-Struktur & Validasi Runner (`seed=1`)** | Uji alur `GRUModel` (`1` layer GRU, `hidden=64`, `Dropout(0.2)`, `Adam lr=1e-3`, `batch_size=64`, 25 epoch) pada data simulasi 200 Hz (120 latih / 30 val / 30 uji; input `[N, 200, 1]`, logit `[N, 3]`, pred `[N]`) | `GRUModel` berjalan (`durasi=24.0s` pada CPU, menghasilkan `pred_val` `[30]`), lalu `subprocess` `src.common.evaluate` berhenti saat memanggil `data.muat()` asli (`ValueError` kanal `kipas`) | Kerangka eksekusi `GRUModel` dan bentuk tensor input-output sudah sesuai spesifikasi tugas, namun evaluasi akhir terhenti karena `data.muat()` asli membaca sesi tanpa kanal `pompa`. |

## Konfigurasi Akhir & Status Seed (1, 2, 3)
- **Konfigurasi akhir yang ditetapkan:** `GRUModel` (`in_dim=1`, `hidden_size=64`, `num_layers=1`, `dropout=0.2`, `lr=1e-3`, `batch_size=64`, `epochs=25`), `data_hash` manifes sesi saat ini `8eddd811170ad8557a249eb5b389569c`, tanpa menjalankan `--final`.
- **Kebijakan seed:** sesuai ketentuan Kartu #21, tiga seed (`seed 1, 2, 3`) dijalankan bila jalur berada di atas tebakan acak pada protokol yang benar; karena kanal `pompa` belum tersedia pada data sesi saat ini dan tidak ada sinyal beban pompa terukur yang melampaui tebakan acak, dijalankan diagnostik `seed=1` beserta batas datanya tanpa mengklaim `metrics.json` klasifikasi beban pompa.
