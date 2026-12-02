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
