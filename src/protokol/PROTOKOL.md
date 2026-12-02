# Protokol Evaluasi Tim — Tim 24 (`24 · Capstone_TIM-24`)

Diisi Penjaga Data & Evaluasi (`Eigi Artamevia`) dan diajukan ke pembimbing (`Christyan Tamaro Nadeak`) / tim pengajar (`Ardika Satria`) melalui *pull request* ke `main` pada cabang kerja anggota (`123450011/kerja`).

| Butir | Isi |
|---|---|
| Kasus (dari kartu Kasus tim) | Diagnosis beban pompa dari sinyal listrik saja (`selang lurus`, `selang tertekuk 90°`, atau `ujung selang dinaikkan 30 cm`) pada taraf daya pompa `120`, `160`, `200`, `255` (96 kondisi = 6 blok × 16 kondisi) |
| Sumber dataset | `github.com/sains-data/capstone-dl-2026-starter` & sesi meja Ruang Cerdas 5 Volt (`sesi-20261117-113416`, `daya.csv` + `label.csv`) |
| Jenis tugas (`TUGAS`) | `klasifikasi` (3 kelas: `0` = selang lurus, `1` = selang tertekuk 90°, `2` = ujung selang dinaikkan 30 cm) |
| Target / label | `beban_pompa` (3 kelas label bulat `0`, `1`, `2`) |
| Ukuran data latih / validasi / uji | Dibagi berbasis ID blok (4 blok latih / 1 blok validasi / 1 blok uji; pada skema 14 jendela × 1 detik per kondisi dari 96 kondisi = 896 / 224 / 224 jendela berukuran `(200, 1)`) |
| Cara split | Pemisahan ketat berbasis ID blok (`blok` / `ulangan_blok`) menggunakan `split.SEED_SPLIT` (`2026`) agar tidak ada blok yang sama pada data latih, validasi, dan uji |
| Metrik utama untuk komparasi | `macro-F1` (F1-makro), dilaporkan sebagai rerata ± simpangan baku dari 3 seed (pada Sprint 2), disertai pemisahan per taraf daya (`120`, `160`, `200`, `255`), ukuran ONNX (KB), dan latensi (ms) di laptop meja |
| Praproses yang sama untuk semua model | Filter kanal arus `pompa` (INA219 `0x41`, jumper A0) pada `daya.csv` (`200 Hz`), buang **1 detik pertama** tiap kondisi, potong jendela **1 detik** (`200 sampel`), split per blok, dan normalisasi Z-score dihitung **hanya dari data latih** |
| Anggaran komputasi per run | ≤ 20 menit pelatihan per run di CPU laptop |
| Evaluasi data uji | Sekali pada tahap evaluasi akhir (`--final`) dengan pemisahan berbasis blok tanpa kebocoran |
| `data_hash` saat dibekukan | Dihitung otomatis oleh `src.common.manifest.data_hash()` setelah berkas data aktif terdaftar di `data/MANIFEST.json` |

## Catatan Klarifikasi Kanal & Kualitas Data Sesi
- Pada `daya.csv` sesi `sesi-20261117-113416`, baris kanal yang tercatat baru `kipas` (`342.710` baris) sehingga pemuat `src/protokol/data.py` menolak membuat data latih/uji dari kanal yang bukan `pompa` dan mengembalikan pesan kesalahan eksplisit bila kanal `pompa` belum ada.
- Pemisahan blok dan normalisasi Z-score murni dari data latih telah diverifikasi melalui uji fungsi `muat()` pada data kanal `pompa` 200 Hz.

Disetujui pembimbing pada: Menunggu peninjauan *pull request* GitHub
