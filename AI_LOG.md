# AI_LOG — <Nama tim>

Satu baris per pemakaian AI yang bermakna (ChatGPT, Claude, Copilot, Bravais, dan sejenisnya).
Ringkas dan jujur; transkrip penuh tidak diminta. Yang dinilai bukan "pakai AI atau tidak",
melainkan "mengerti atau tidak" — isi kolom terakhir dengan apa yang Anda ubah dari keluarannya.

| Tanggal | Siapa (NIM) | Alat | Untuk apa | Apa yang diubah dari keluarannya |
|---|---|---|---|---|
| 2026-11-03 | 12345678 | Copilot | kerangka DataLoader | ganti normalisasi, tambah seed worker |
| 2026-11-30 | 123450011 | Asisten AI | Pemotong jendela data (src/protokol/data.py) dan PROTOKOL.md | Memeriksa daya.csv sesi 17 Nov (ditemukan hanya kanal kipas), menambahkan validasi penolakan kanal non-pompa, serta memverifikasi split per blok dan normalisasi murni dari data latih |
| 2026-11-30 | 123450011 | Asisten AI | data/MANIFEST.json & src/protokol/CATATAN-SESI.md (Kartu #5) | Memeriksa 96 kondisi sesi 17 Nov, menghitung statistik arus_mA per beban_pompa & daya pompa (kanal kipas), mencatat kondisi dipakai/dikeluarkan, dan menetapkan prosedur penyamaan data_hash antaranggota |
| 2026-11-30 | 123450011 | Asisten AI | models/123450011/run.py & models/123450011/catatan.md (Kartu #14) | Menyelaraskan alur RNN/GRU dengan kontrak evaluasi dan validasi data.muat(), mendokumentasikan penahanan pelatihan pada sesi kanal kipas (data_hash 8eddd811170ad8557a249eb5b389569c), dan menangani error DLL torch saat validasi |

## Kartu #24 — Diagnostik Mutu Data Sprint 1 & PROTOKOL.md (NIM 123450011)
- **Tanggal:** 2026-12-06
- **NIM / Peran:** `123450011` (Eigi Artamevia — Penjaga Data & Evaluasi, jalur RNN)
- **Keluaran AI yang dipakai:** Draf pembaruan `src/protokol/PROTOKOL.md` (ringkasan status L3, tabel perubahan Sprint 1 ke Sprint 2, spesifikasi teknis, dan bukti sinyal hilang pada kanal `pompa`) serta rancangan unit test `tests/test_protokol_data.py` untuk pemotong jendela, penolakan kanal non-`pompa`, pemisahan blok, dan konsistensi `data_hash`.
- **Apa yang diubah dari keluarannya:** Menyesuaikan narasi `data_hash` secara eksplisit terhadap hasil `src.common.manifest.data_hash()` lokal (`8eddd811170ad8557a249eb5b389569c`) sambil mencatat perbedaan terhadap acuan `9c283bca03ef20a1840af2bae31ecf48` pada deskripsi kartu #24, serta memverifikasi langsung eksekusi `python -m pytest -v` (`3 passed`) tanpa menjalankan `--final` maupun memakai audio.
