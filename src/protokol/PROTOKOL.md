# Protokol Evaluasi Tim — Tim 24 (`24 · Capstone_TIM-24`)

Diisi Penjaga Data & Evaluasi (`Eigi Artamevia`, NIM `123450011`) dan diajukan ke pembimbing (`Christyan Tamaro Nadeak`) / tim pengajar (`Ardika Satria`) melalui *pull request* ke `main` pada cabang kerja anggota (`123450011/kerja`).

## Ringkasan Status Data & Protokol Sprint 2 (L3)
- **Status tim:** **L3** — data sesi meja yang tersedia (`sesi-20261117-113416`) belum menjawab pertanyaan kasus diagnosis beban pompa dari sinyal listrik secara tuntas karena kanal `pompa` tidak tersedia pada `daya.csv` (seluruh rekaman kanal yang tersedia adalah `kipas`), dan sensor arus pompa belum terpasang/terekam pada sesi tersebut.
- **Prinsip Sprint 2:** memakai data yang ada apa adanya tanpa pengambilan data ulang, tidak memakai audio, tidak menjalankan `--final` sebagai klaim sukses dari validasi Sprint 1, dan melaporkan batas data secara jujur.

## Perubahan Protokol dari Sprint 1 ke Sprint 2
| Aspek | Sprint 1 | Sprint 2 (Saat Ini) |
|---|---|---|
| Fokus utama | Menyiapkan pemotong jendela, `PROTOKOL.md`, kerangka `run.py`, dan baseline/validasi awal | Diagnostik mutu data apa adanya, `PROTOKOL.md` yang jujur (status L3), uji pemotong/pemisah, serta ablation & seed pada masing-masing jalur |
| Kondisi kanal data sesi | Mengacu rencana kanal `pompa` (200 Hz, jendela 1 s, buang 1 s awal); pada `sesi-20261117-113416` ditemukan `daya.csv` hanya memuat kanal `kipas` | Tetap mempertahankan validasi ketat penolakan kanal non-`pompa` (`ValueError`) agar model tidak melatih sinyal yang keliru |
| Evaluasi data uji (`--final`) | Belum dijalankan / ditahan | **Tidak dijalankan (`--final` belum disentuh)** untuk klaim keberhasilan Sprint 2 |
| Modalitas audio | Rencana awal sensor/mikrofon | **Tidak dipakai** pada protokol kasus tim |
| `data_hash` | Dihitung dari berkas pada `data/MANIFEST.json` (`8eddd811170ad8557a249eb5b389569c` pada berkas sesi aktif saat ini) | Wajib diverifikasi konsisten melalui `src.common.manifest.data_hash()`; nilai `9c283bca03ef20a1840af2bae31ecf48` pada catatan kartu #24 dicatat sebagai acuan hash sesi lain yang tidak sama dengan isi berkas sesi lokal saat ini |

## Spesifikasi Teknis Protokol
| Butir | Isi |
|---|---|
| Kasus | Diagnosis beban pompa dari sinyal listrik saja (`selang lurus`, `selang tertekuk 90°`, atau `ujung selang dinaikkan 30 cm`) pada taraf daya pompa `120`, `160`, `200`, `255` (rencana 96 kondisi = 6 blok × 16 kondisi) |
| Sumber data | `github.com/sains-data/capstone-dl-2026-starter` & berkas terdaftar di `data/MANIFEST.json` (`data/sesi-20261117-113416/daya.csv` dan `label.csv`) |
| Jenis tugas (`TUGAS`) | `klasifikasi` (3 kelas: `0` = selang lurus, `1` = selang tertekuk 90°, `2` = ujung selang dinaikkan 30 cm) |
| Target / label | `beban_pompa` (3 kelas label bulat `0`, `1`, `2`) |
| Satuan & cara split | Pemisahan ketat berbasis ID blok (`blok` / `ulangan_blok`) menggunakan `split.SEED_SPLIT` (`2026`) sehingga satuan blok tidak muncul di latih dan validasi/uji secara bersamaan |
| Praproses baku | Filter kanal `pompa` (200 Hz), buang **1 detik pertama** tiap kondisi, potong jendela **1 detik** (`200` sampel), split berbasis blok, dan normalisasi Z-score dihitung **hanya dari data latih** |
| Metrik & batas komputasi | `macro-F1`, diagnostik mutu data/sidik blok/ablation, ≤ 20 menit per run di CPU laptop; tanpa `--final` di Sprint 2 |

## Bukti Diagnostik Sinyal Hilang pada Data Sesi Saat Ini
- `daya.csv` pada `data/sesi-20261117-113416` tidak memuat kanal `pompa`, sehingga `_ekstrak_jendela_sesi` menolak pemrosesan secara eksplisit dan mencegah pelatihan model pada kanal `kipas` yang bukan target.
- Karena sinyal arus `pompa` tidak tersedia pada sesi ini, metrik klasifikasi beban pompa pada data sesi aktual belum dapat diinterpretasikan sebagai bukti keberhasilan klasifikasi beban pompa.

Disetujui pembimbing pada: Menunggu peninjauan *pull request* GitHub
