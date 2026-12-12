# Laporan Tim — Tim 24: Diagnosis Beban Pompa dari Sinyal Listrik Saja

> **Status Kasus: L3 (B-min longgar).** Data Sprint 1 (`sesi-20261117-113416`) dipakai apa adanya tanpa slot ulang. Sensor arus pompa INA219 (`0x41`) tidak terpasang sehingga sinyal listrik yang tersisa hanya tegangan rel 5 V (`bus_mV`). Seluruh angka di bawah bersumber langsung dari artefak terverifikasi (`results/*/metrics.json`, `results/*/rekap_3seed.json`, `results/*/ablation_seed1.json`, `artifacts/tl_m1_meta.json`, `artifacts/hasil_inferensi_val.json`, dan `artifacts/hasil_diagnostik_l3.json`). **Data uji (`850` jendela) tidak disentuh (`n_test = 0`).**

---

## Ringkasan

Tim 24 membandingkan lima keluarga pendekatan *deep learning* (CNN 1-D, Transformer, Autoencoder, RNN/GRU, dan Transfer Learning ResNet 1-D) bersama baseline starter (Regresi Logistik) serta pembanding non-DL (fitur statistik + 8 pita FFT → SVM/Random Forest) untuk mengklasifikasikan tiga keadaan beban selang pompa (`selang lurus`, `selang tertekuk 90 derajat`, `ujung selang dinaikkan 30 cm`) dari satu kanal tegangan rel `bus_mV` (200 Hz, jendela 1 s).

**Temuan utama:** penyempurnaan jalur Transfer Learning dengan penghapusan level DC per jendela (`TL M1`, `models/123450024`) meningkatkan F1-makro validasi 3 seed menjadi **`0,7718 ± 0,0062`** (dengan berkas ONNX hanya **`139,28 KB`** dan latensi CPU satu contoh **`0,144 ms`** forward / **`0,198 ms`** end-to-end), **tetapi diagnostik sidik blok (`B0 = 0,780–0,997` bahkan setelah DC dihapus) membuktikan bahwa data Sprint 1 belum mampu memisahkan beban selang secara jujur lintas blok sehingga model belum layak dipakai di produksi tanpa pemasangan sensor arus pompa INA219.**

---

## Protokol

Perbandingan antar-model dijaga adil lewat kontrak `src.protokol.data` (`src/protokol/PROTOKOL.md`):

| Butir Protokol | Ketetapan |
|---|---|
| Dataset primer | Sesi meja `sesi-20261117-113416`, 4 berkas terverifikasi sha256 (`data/MANIFEST.json`) |
| Masukan & keluaran | 1 kanal `bus_mV` (200 Hz, jendela 1 s, langkah 0,5 s, buang 1 s awal) → `[N, 1, 200]`, 3 kelas |
| Split beku (`SEED_SPLIT = 2026`) | Satuan pemisahan = **blok**: latih `818` jendela (ulangan 1–3 blok `{1-2, 1-3, 2-3}`), validasi `287` jendela (ulangan 4 blok `{1-2, 1-3, 2-3}`), uji `850` jendela (blok `{1-1, 2-1, 2-2}`) |
| `data_hash` | `9c283bca03ef20a1840af2bae31ecf48` (identik pada seluruh artefak) |
| Metrik utama | `val_macro_f1` + rincian F1 per kelas dan F1 per daya pompa (`120 / 160 / 200 / 255`) |
| Praproses tanpa kebocoran | Skala `StandarKanal` dihitung dari data latih (`818` jendela) saja |
| Anggaran komputasi | ≤ 20 menit CPU laptop per jalur per seed |
| Jumlah seed | Sprint 1: minimal 1 seed; Sprint 2 (jalur selesai): 3 seed (`1, 2, 3`); ablation: 1 seed (`1`) |
| Evaluasi data uji | **Belum disentuh (`n_test = 0`)** — hanya boleh sekali di sprint terakhir (`--final`) oleh koordinator protokol |

---

## Hasil

### 1. Tabel Komparasi Jalur (Validasi Dalam-Blok, `n_val = 287`, `n_test = 0`)

Angka ditarik dari `results/*/metrics.json`, `results/*/tambahan.json`, `results/123450024/rekap_3seed.json`, dan `results/non-dl/rekap_3seed.json` (tabel otomatis Sprint 1: `reports/hasil_komparasi.md`).

| Folder | Jalur / Model | Tahap & Seed | `val_acc` | **`val_macro_f1`** | Parameter | Latensi CPU 1 contoh (ms) | Ukuran / Catatan Artefak | Durasi latih (s) | `test_acc` |
|---|---|---|---:|---:|---:|---:|---|---:|---:|
| `123450024` | **TL `M1` (ResNet 1-D pralatih + hapus DC)** *(terpilih DoD B)* | **Sprint 2 (seed 1,2,3)** | **0,7875 ± 0,0070** | **0,7718 ± 0,0062** | **34.755** | **0,144** (ONNX) / **0,198** (e2e) *(0,78 PyTorch)* | **`139,28 KB`** (`artifacts/tl_m1.onnx`) | 12,7 | belum (`n_test=0`) |
| `non-dl` | Pembanding Non-DL (`non-dl-svm`) | Sprint 2 (seed 1,2,3) | 0,6725 ± 0,0000 | 0,6757 ± 0,0000 | — | 0,685 (e2e sklearn) | 56,38 KB raw / 26,82 KB gzip (joblib) | 1,2 | belum (`n_test=0`) |
| `non-dl` *(rujukan)* | Kandidat Non-DL RF (300 pohon) | Sprint 2 (seed 1,2,3) | 0,6632 ± 0,0081 | 0,6537 ± 0,0055 | — | 22,927 (e2e sklearn) | 3.953,36 KB raw / 848,28 KB gzip | 1,2 | belum (`n_test=0`) |
| `contoh-cnn` | CNN 1-D (kunci Sprint 1) | Sprint 1 (seed 1) | 0,7422 | 0,7474 | 43.747 | 0,26 (PyTorch) | referensi Sprint 1 | 18 | belum (`n_test=0`) |
| `contoh-trf` | Transformer (kunci Sprint 1) | Sprint 1 (seed 1) | 0,7387 | 0,7430 | 85.123 | 0,28 (PyTorch) | referensi Sprint 1 | 3 | belum (`n_test=0`) |
| `contoh-ae` | AE (encoder + kepala, kunci Sprint 1) | Sprint 1 (seed 1) | 0,6376 | 0,6314 | 31.523 | 0,17 (PyTorch) | referensi Sprint 1 | 16 | belum (`n_test=0`) |
| `tl` | TL `M0` (Sprint 1, dengan DC) | Sprint 1 (seed 1) | 0,6376 | 0,6284 | 34.755 | 1,10 (PyTorch) | baseline TL Sprint 1 | 285 | belum (`n_test=0`) |
| `baseline` | Baseline starter (Regresi Logistik) | Sprint 1 (seed 1) | 0,5645 | 0,5577 | — | — | batas bawah starter | 0 | belum (`n_test=0`) |
| `contoh-rnn` | RNN / GRU (kunci Sprint 1) | Sprint 1 (seed 1) | 0,5436 | 0,5518 | 38.019 | 0,40 (PyTorch) | di bawah baseline | 3 | belum (`n_test=0`) |

### 2. Analisis Kesalahan per Jalur (Kelas yang Sering Tertukar pada Validasi)

| Jalur | F1 `lurus` | F1 `tertekuk 90°` | F1 `ujung dinaikkan` | Pola Kesalahan Utama |
|---|---:|---:|---:|---|
| **TL `M1` (`123450024`, seed 3)** | **0,5612** | **0,7600** | **0,9946** | **50/89** (`56,2%`) jendela `selang lurus` salah ditebak sebagai `tertekuk 90°`; `tertekuk` salah ke `lurus` `10/105`; `dinaikkan` hampir sempurna (`92/93`). |
| Non-DL (`non-dl-svm`) | 0,4598 | 0,6063 | 0,9609 | `lurus` ↔ `tertekuk` tertukar simetris (`49/89` lurus → tertekuk; `38/105` tertekuk → lurus); `dinaikkan` `86/93`. |
| CNN 1-D (`contoh-cnn`, S1) | 0,651 | 0,630 | 0,961 | `48/105` `tertekuk` salah ditebak `lurus`; `19/89` `lurus` → `tertekuk`. |
| Transformer (`contoh-trf`, S1) | 0,620 | 0,680 | 0,930 | `30/89` `lurus` → `tertekuk` dan `33/105` `tertekuk` → `lurus`. |
| AE (`contoh-ae`, S1) | 0,350 | 0,570 | 0,970 | `60/89` `lurus` salah ditebak `tertekuk`; `38/105` `tertekuk` → `lurus`. |
| RNN (`contoh-rnn`, S1) | 0,350 | 0,520 | 0,780 | Gagal memisahkan semua kelas dengan stabil; bahkan `24/93` `dinaikkan` tertukar ke `tertekuk`. |
| Baseline starter | 0,390 | 0,560 | 0,730 | `48/89` `lurus` → `tertekuk`; `27/105` `tertekuk` → `lurus`; kebingungan tersebar ke 3 kelas. |

---

## Analisis

Membedakan **fakta eksperimen**, **interpretasi**, dan **dugaan**:

1. **Fakta eksperimen — mengapa TL `M1` meningkat tajam dari TL `M0` (`0,6283` → `0,7656` seed 1; `0,7718 ± 0,0062` 3 seed):**
   - Menghapus level DC per jendela (`M1`) menghilangkan offset tegangan ~4.750 mV dan menyelaraskan masukan ke distribusi pra-latih sintetis backbone yang berpusat di nol.
   - Membekukan backbone (`M0_backbone_beku`) menurunkan F1 menjadi `0,5780` (`−0,0503`), membuktikan *fine-tuning* penuh diperlukan agar filter 1-D beradaptasi ke domain `bus_mV`.
   - Pada Non-DL (`models/non-dl/ablation.py`), menghapus DC hanya menurunkan F1 tipis (`0,6757` → `0,6679`, Δ `−0,0078`) dan fitur dominan RF bukanlah `mean` (peringkat ke-8, bobot `0,0720`), melainkan **`skew` (`0,1319` → `0,1547`)** serta **energi pita FFT (`fft_pita1`, `fft_pita3`)**.

2. **Fakta eksperimen — mengapa performa validasi tinggi TIDAK membuktikan kelayakan model (Diagnostik L3 `diagnostik_l3.py`):**
   - **Sensor arus pompa INA219 (`0x41`) tidak terpasang**; `daya.csv` hanya merekam kanal `kipas` (arus median `−0,1 mA`), disertai 12 kali Wi-Fi ESP32 putus (`313` jendela ditolak, `12` kondisi dibuang).
   - **Pergeseran antarblok menyamai/melebihi efek beban:** pada kelas yang sama (`selang lurus`), median `bus_mV` bergeser `+65,1 / +52,7 / +61,8 / +3,9 mV` (PWM `120/160/200/255`) antar-ulangan blok, sehingga efek beban konsisten hanya pada **`0/8` pasangan**.
   - **Sidik blok `B0` tetap sangat kuat setelah DC dibuang:** akurasi membedakan dua blok berlabel sama pada fitur statistik adalah `0,835 / 0,994 / 0,812` (rata-rata `0,8803`) pada `M0`, dan tetap **`0,872 / 0,997 / 0,780`** (rata-rata **`0,8830`**) pada `M1`; pada embedding 32-dim TL `M1` rata-ratanya **`0,8283`**.
   - **Pergeseran rezim riak AC antarblok:** pada blok latih, blok `2-3` (`ujung dinaikkan`, satu-satunya blok latih dari UB-2) memiliki `AC std = 29,26 mV`, `skew = −0,707`, jauh berbeda dari blok `1-2` (`tertekuk`, UB-1: `AC std = 53,49 mV`, `skew = +0,189`) dan blok `1-3` (`lurus`, UB-1: `AC std = 53,20 mV`, `skew = −0,250`).

3. **Interpretasi & dugaan (belum dievaluasi pada blok uji):**
   - *Interpretasi:* F1 kelas `ujung dinaikkan` (`0,98–0,99`) terutama menangkap ciri rezim blok UB-2 (riak AC lebih kecil & *skew* negatif tajam), sementara dua kelas dalam ulangan blok yang sama (`lurus` vs `tertekuk`, keduanya UB-1) masih saling tertukar tinggi (`56,2%` `lurus` masuk ke `tertekuk`).
   - *Dugaan:* Pemeriksaan statistik sinyal mentah (tanpa menjalankan prediksi model pada data uji) menunjukkan blok uji `2-1` (`tertekuk`, `AC std = 32,88 mV`, `skew = −1,033`) dan `2-2` (`lurus`, `AC std = 31,64 mV`, `skew = −0,809`) justru berada di rezim riak rendah seperti blok latih `2-3`. Oleh karena itu, bila dievaluasi sekali pada blok uji (`--final`), performa diduga kuat turun mendekati tebakan acak (~`0,33`).

---

## Rekomendasi & Artefak Inferensi DoD B (Status L3)

### 1. Jalur Terpilih & Alasan Pemilihan (Akurasi Sprint 2 + Latensi + Ukuran)

Tim memilih jalur **Transfer Learning `M1` (`models/123450024`)** yang diekspor ke ONNX (`artifacts/tl_m1.onnx`, seed 3) + skrip inferensi ringan `inferensi.py`, didampingi skrip diagnostik `diagnostik_l3.py`. Pemilihan ini **tidak** diambil dari F1 validasi Sprint 1 (`0,6284`) dan **bukan** sekadar mengejar metrik tertinggi, melainkan kombinasi empat alasan:

1. **Peningkatan teruji di Sprint 2 (bukan angka Sprint 1):** Melalui ablation `M0 vs M1` dan evaluasi 3 seed Sprint 2, TL `M1` naik ke `val_macro_f1 = 0,7718 ± 0,0062` (stabil, `SD = 0,0062`), melampaui Non-DL SVM (`0,6757 ± 0,0000`) dan TL Sprint 1 (`0,6284`).
2. **Ukuran model sangat ringkas di antara jalur DL kompetitif:** Hanya **`34.755` parameter** — lebih kecil dari CNN 1-D (`43.747`, −20,6%), RNN (`38.019`), dan kurang dari separuh Transformer (`85.123`, −59,2%). Setelah diekspor ke ONNX berkas tunggal, ukurannya hanya **`139,28 KB`** (`142.627 byte`), jauh lebih kecil daripada kandidat Non-DL Random Forest (`3.953,36 KB` raw / `848,28 KB` gzip).
3. **Latensi CPU satu contoh tercepat secara end-to-end:** Diukur 500 ulangan pada `Intel(R) Core(TM) i3-1005G1 CPU @ 1.20GHz` (1 thread, `onnxruntime 1.32.0`), latensi median satu jendela `[1, 1, 200]` adalah **`0,144 ms`** (ONNX forward, p95 `0,258 ms`) dan **`0,198 ms`** (end-to-end praproses `M1` + ONNX, p95 `0,357 ms`). Angka ini **3,5× lebih cepat** daripada Non-DL SVM end-to-end (**`0,685 ms`** karena ekstraksi fitur FFT + kernel RBF), **115× lebih cepat** daripada Non-DL RF (**`22,927 ms`**), dan **4,5× lebih cepat** daripada PyTorch eager (`0,78 ms`), dengan penggunaan waktu `< 0,04%` dari periode langkah jendela `500 ms`.
4. **Verifikasi numerik eksak & tanpa dependensi PyTorch saat inferensi:** `inferensi.py` hanya membutuhkan `onnxruntime` + `numpy`; keluaran ONNX cocok **287/287** terhadap PyTorch (`maks beda absolut logit = 9,537e-07`) dan **287/287** terhadap `results/123450024/pred_val.npy`.

### 2. Spesifikasi Artefak Inferensi & Diagnostik

| Item | Nilai Terukur |
|---|---|
| Berkas model ONNX | `artifacts/tl_m1.onnx` (`sha256: 6f523b16…9b9a026`) |
| Metadata & skala praproses | `artifacts/tl_m1_meta.json` (`mu = 7,55e-09`, `sd = 49,1692`, dihitung dari data latih) |
| Skrip inferensi ringan | `inferensi.py` (`onnxruntime` + `numpy`, tanpa PyTorch) |
| Skrip diagnostik Status L3 | `diagnostik_l3.py` (audit mutu, rezim per blok, sidik blok `B0`, `n_test = 0`) |
| **Ukuran berkas ONNX** | **`139,28 KB`** (`142.627 byte`) |
| **Latensi CPU 1 contoh (median / p95)** | **ONNX forward: `0,144 ms` / `0,258 ms`** · **End-to-end (`M1` + ONNX): `0,198 ms` / `0,357 ms`** |
| Perangkat uji CPU | `Intel(R) Core(TM) i3-1005G1 CPU @ 1.20GHz` (`threads = 1`, `onnxruntime 1.32.0`) |
| Validasi (`n_val = 287`, `n_test = 0`) | `val_acc = 0,7875`, `val_macro_f1 = 0,7719` (seed 3; 3-seed: `0,7718 ± 0,0062`) |

### 3. Batas Berlaku & Disclaimer Status L3

> **BELUM LAYAK PRODUKSI (STATUS L3).** Meskipun artefak ONNX `tl_m1.onnx` sangat ringan (`139,28 KB`) dan sangat cepat (`0,144–0,198 ms` di CPU), model **tidak boleh dipakai untuk diagnosis beban pompa di lapangan** pada data Sprint 1 karena: (1) sensor arus pompa INA219 (`0x41`) tidak terpasang; (2) efek beban pada `bus_mV` konsisten hanya `0/8` pasangan antar-ulangan blok; dan (3) sidik blok `B0` tetap `0,780–0,997` setelah penghapusan DC. Untuk kelayakan nyata dibutuhkan pemasangan INA219 `0x41` pada kanal pompa serta pengacakan keadaan selang di dalam setiap blok.

---

## Pembagian Kerja

| Anggota | NIM | Jalur | Tugas Sampingan | Bagian Laporan & Artefak yang Dikerjakan |
|---|---|---|---|---|
| **Natasya Amavisca** | `123450024` | Transfer Learning (`models/123450024`) | Pembanding Non-DL Sprint 2 (`models/non-dl`), ablation `M0 vs M1` & `B0 vs B1`, ekspor ONNX & skrip inferensi/diagnostik DoD B | `models/123450024/`, `models/non-dl/ablation.py`, `ekspor_onnx.py`, `inferensi.py`, `diagnostik_l3.py`, `artifacts/tl_m1.onnx`, `reports/tim.md`, `reports/analisis_dod_b.md`, pembaruan `README.md` |
| **Nobel Nizam** | *(tercatat di `sprint/sprint-1/nobel-nizam.md`)* | Transfer Learning Sprint 1 (`models/tl`) | Dokumentasi artefak primer & verifikasi `data_hash` Sprint 1 | `sprint/sprint-1/nobel-nizam.md`, `reports/jalur-tl-primer.md`, `reports/pembanding-non-dl.md` |
| *Slot Referensi Tim (Kunci Sprint 1)* | `contoh-{cnn,trf,ae,rnn}` | CNN 1-D, Transformer, AE, RNN | Baseline starter & protokol (`src/protokol/`, `reports/mutu-data.md`, `reports/kesalahan.md`) | Referensi pembanding seed 1 pada `results/contoh-*/` dan `results/baseline/` |

**Komponen yang tidak tersedia / catatan komparasi:** Pada repositori ini, baru jalur **TL `M1` (`123450024`)** dan **Pembanding Non-DL (`non-dl`)** yang dilengkapi eksperimen 3 seed dan ablation Sprint 2; jalur CNN 1-D, Transformer, AE, dan RNN masih menggunakan artefak seed 1 referensi Sprint 1 (`contoh-*`) dan belum dievaluasi 3 seed pada `M1`. Dampaknya pada komparasi dicatat terbuka pada tabel Hasil (kolom *Tahap & Seed*), dan jalur DoD B tidak dipilih berdasarkan angka F1 Sprint 1.
