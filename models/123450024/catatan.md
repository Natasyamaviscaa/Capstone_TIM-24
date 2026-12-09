# Catatan Jalur Transfer Learning (TL) — Sprint 2 (DoD A)

- **Identitas:** NIM `123450024` · Nama: **Natasya Amavisca**
- **Kasus:** Tim 24 — Diagnosis beban pompa dari sinyal listrik saja (`bus_mV`, 1 kanal, 200 Hz, jendela 1 s → masukan `[N, 1, 200]`, keluaran `[N, 3]`)
- **Dataset:** Sprint 1 (`sesi-20261117-113416`, tidak diubah) · `data_hash`: `9c283bca03ef20a1840af2bae31ecf48` (cocok `data/MANIFEST.json`)
- **Split protokol (`src.protokol.data.muat()`):** latih `818` jendela (ulangan 1–3 blok `{1-2, 1-3, 2-3}`), validasi `287` jendela (ulangan 4 blok `{1-2, 1-3, 2-3}`), uji `850` jendela (**tidak disentuh**, tanpa `--final`, `n_test = 0`).

---

## 1. Penyempurnaan dari Sprint 1

Pada Sprint 1 (`models/tl/`), jalur TL memakai backbone ResNet CNN 1-D (34.755 parameter) yang dipralatih mandiri (*self-supervised* autoencoder pada 2.000 sinyal 1-D sintetis bernilai rata-rata nol) lalu di-*fine-tune* penuh pada sinyal `bus_mV` utuh terstandar global (`M0`), menghasilkan `val_macro_f1 = 0,6284` (seed 1, di bawah pembanding Non-DL SVM `0,6757`).

Penyempurnaan dan evaluasi diagnostik yang diterapkan pada Sprint 2 (`models/123450024/`):
1. **Penghapusan level DC per jendela (`M1`):** Mengurangi rata-rata setiap jendela dalam presisi `float64` (`X - X.mean(axis=-1, keepdims=True)`) sebelum standardisasi `StandarKanal` (dihitung hanya dari data latih, bebas kebocoran). Tujuan utamanya ganda: (a) menguji secara terkendali apakah performa TL runtuh saat offset tegangan rel DC dihapus, dan (b) menyelaraskan distribusi masukan dengan domain pra-latih sintetis yang memang berpusat di nol (fokus pada riak AC & spektrum frekuensi).
2. **Skrip Ablation & Diagnostik Terstruktur (`models/123450024/ablation.py`):** Menjalankan seluruh *ablation* dengan **1 seed** (`seed = 1`), mencakup `M0 vs M1`, kontrol *linear probe* (`M0_backbone_beku`), serta diagnostik sidik blok vs beban (`B0 vs B1`) baik pada fitur statistik+FFT maupun embedding 32-dim backbone TL.
3. **Evaluasi Multi-Seed & Rincian Per Daya Pompa (`models/123450024/run.py`):** Mencatat F1 per kelas, F1 per daya pompa (120/160/200/255), matriks kebingungan, serta menjalankan konfigurasi akhir untuk **3 seed (1, 2, 3)** tanpa menyentuh data uji (`--final` tidak pernah digunakan).

---

## 2. Hasil Ablation Study (1 Seed, `seed = 1`, Tanpa `--final`)

Seluruh angka bersumber langsung dari `results/123450024/ablation_seed1.json` (`python models/123450024/ablation.py --seed 1`).

### 2.1 Ablation 1 (Wajib): `M0` (Utuh + DC) vs `M1` (Riak AC Saja, Tanpa DC) + Kontrol Backbone Beku

| Varian | Deskripsi Input & Pelatihan | `val_acc` | **`val_macro_f1`** | Δ F1 vs `M0` | F1 Lurus | F1 Tertekuk | F1 Dinaikkan | F1 per Daya (120 / 160 / 200 / 255) | Epoch Terbaik |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| **`M0`** (Sprint 1) | `bus_mV` utuh (dengan DC), *fine-tune* penuh | 0,6376 | **0,6283** | — | 0,3333 | 0,5847 | 0,9670 | 0,5625 / 0,9228 / 0,3978 / 0,5346 | 19 / 20 |
| **`M1`** (Sprint 2) | `bus_mV` tanpa rata-rata per jendela (riak AC saja), *fine-tune* penuh | **0,7805** | **0,7656** | **+0,1373** | **0,5532** | **0,7600** | **0,9836** | 0,6548 / 0,9086 / 0,5725 / 0,8869 | 19 / 20 |
| `M0_beku` (kontrol TL) | `bus_mV` utuh (dengan DC), backbone pra-latih dibekukan (hanya kepala linear) | 0,5784 | 0,5780 | −0,0503 | 0,3467 | 0,5370 | 0,8503 | 0,4939 / 0,7152 / 0,5671 / 0,2819 | 16 / 20 |

**Kesimpulan satu kalimat (Ablation 1 — `M0` vs `M1`):** Menghapus level tegangan DC per jendela (`M1`) tidak meruntuhkan F1 validasi dalam-blok TL melainkan justru menaikkannya dari `0,6283` menjadi `0,7656` (`+0,1373`), karena menghilangkan offset DC membuat normalisasi menonjolkan pola riak AC yang selaras dengan pra-latih backbone—namun kenaikan ini tetap berada di dalam blok latih yang masih membawa sidik blok pada komponen AC-nya.

**Kesimpulan satu kalimat (Kontrol TL — `M0_beku` vs `M0`):** Membekukan backbone pra-latih menurunkan F1-makro dari `0,6283` menjadi `0,5780` (`−0,0503`), membuktikan bahwa *fine-tuning* seluruh bobot backbone diperlukan agar filter sinyal sintetis beradaptasi ke domain `bus_mV` meja.

---

### 2.2 Ablation 2 (Utama): Diagnostik Sidik Blok (`B0`) vs Ringkasan F1 Beban Validasi (`B1`)

`B0` adalah pemeriksaan DATA (`src.protokol.sidik.uji_sidik`, validasi silang `GroupKFold(4)` per kondisi) untuk mengukur seberapa mudah **dua blok dengan label kelas yang sama** dibedakan (`0,5` = tidak terbedakan / bebas sidik blok; mendekati `1,0` = sidik blok sangat kuat). `B1` membandingkan F1 validasi kelas `"ujung selang dinaikkan 30 cm"` (satu-satunya blok latih dari ulangan blok 2: blok `2-3`) terhadap rata-rata kelas `"selang lurus"` (blok `1-3`) dan `"selang tertekuk 90 derajat"` (blok `1-2`) yang keduanya berasal dari ulangan blok 1.

#### Tabel `B0` — Akurasi Membedakan Dua Blok Berlabel Sama (Sidik Blok)

| Representasi Fitur untuk `B0` | Akurasi `selang lurus` | Akurasi `tertekuk 90°` | Akurasi `ujung dinaikkan` | **Rata-rata `B0`** | Interpretasi |
|---|---:|---:|---:|---:|---|
| Fitur statistik+FFT — `M0` (dengan DC) | 0,835 | 0,994 | 0,812 | **0,8803** | Sidik blok sangat kuat |
| Fitur statistik+FFT — `M1` (riak AC saja, `mean=0`) | 0,872 | 0,997 | 0,780 | **0,8830** | Sidik blok **tetap sangat kuat** meski DC dihapus |
| Embedding 32-dim backbone TL — `M0` | 0,830 | 0,993 | 0,622 | **0,8150** | Representasi TL merekam sidik blok |
| Embedding 32-dim backbone TL — `M1` | 0,842 | 0,996 | 0,647 | **0,8283** | Representasi TL `M1` tetap merekam sidik blok AC |

#### Tabel `B1` — Ringkasan F1 Validasi Kelas "Ujung Dinaikkan" vs "Lurus / Tertekuk"

| Varian Model TL | F1 `ujung dinaikkan` (Blok `2-3`, UB-2) | F1 `selang lurus` (Blok `1-3`, UB-1) | F1 `tertekuk 90°` (Blok `1-2`, UB-1) | Rata-rata F1 `lurus` & `tertekuk` | **Gap `dinaikkan − rata(lurus, tertekuk)`** |
|---|---:|---:|---:|---:|---:|
| TL `M0` (dengan DC) | **0,9670** | 0,3333 | 0,5847 | 0,4590 | **+0,5080** |
| TL `M1` (riak AC saja) | **0,9836** | 0,5532 | 0,7600 | 0,6566 | **+0,3270** |

**Kesimpulan satu kalimat (Ablation 2 — `B0` vs `B1`):** Akurasi sidik blok `B0` tetap sangat tinggi bahkan setelah DC dihapus (`0,780–0,997` pada fitur statistik dan `0,647–0,996` pada embedding TL `M1`), sejalan dengan ketimpangan `B1` di mana kelas `"ujung dinaikkan"` dari ulangan blok 2 selalu mendekati sempurna (`0,967–0,984`) jauh di atas `"lurus"`/`"tertekuk"` (`+0,327` hingga `+0,508`), membuktikan bahwa validasi dalam-blok masih dominan mengukur identitas blok (baik level DC maupun rezim riak AC blok) alih-alih beban selang murni.

---

## 3. Eksperimen Konfigurasi Akhir TL (3 Seed: Seed 1, 2, 3)

Karena konfigurasi terbaik hasil penyempurnaan (`M1`: hapus DC per jendela + *fine-tune* penuh backbone pra-latih) berada jauh di atas tebakan acak (`0,333`) pada validasi protokol tim (`0,7656` pada seed 1) dan konsisten mengungguli Sprint 1 (`0,6283`) maupun pembanding Non-DL (`0,6757`), konfigurasi akhir dijalankan untuk **3 seed (seed 1, 2, dan 3)** tanpa `--final`.

Artefak resmi:
- `results/123450024/metrics.json` (ditulis langsung oleh `src.common.evaluate`, `data_hash = 9c283bca03ef20a1840af2bae31ecf48`, `n_val = 287`, `n_test = 0`).
- `results/123450024/rekap_3seed.json` & `results/123450024/tambahan.json`.

| Seed | `val_acc` | **`val_macro_f1`** | Epoch Terbaik | F1 Lurus | F1 Tertekuk | F1 Dinaikkan | F1 per Daya (120 / 160 / 200 / 255) | Latensi (ms) | Durasi (s) |
|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 1 | 0,7805 | **0,7656** | 19 / 20 | 0,5532 | 0,7600 | 0,9836 | 0,6548 / 0,9086 / 0,5725 / 0,8869 | 0,79 | 11,9 |
| 2 | 0,7944 | **0,7779** | 15 / 20 | 0,5693 | 0,7698 | 0,9946 | 0,6269 / 0,8950 / 0,6337 / 0,9041 | 0,79 | 13,6 |
| 3 | 0,7875 | **0,7719** | 9 / 20 | 0,5612 | 0,7600 | 0,9946 | 0,6712 / 0,9075 / 0,6139 / 0,8690 | 0,77 | 12,7 |
| **Rata-rata ± SD** | **0,7875 ± 0,0070** | **0,7718 ± 0,0062** | — | **0,5612** | **0,7633** | **0,9909** | **0,6510 / 0,9037 / 0,6067 / 0,8867** | **0,78** | **12,7** |

### Perbandingan Terhadap Sprint 1 & Pembanding Non-DL (Validasi Protokol Tim)

| Jalur | Konfigurasi | Seed | `val_acc` | **`val_macro_f1`** | Parameter |
|---|---|---|---:|---:|---:|
| Baseline starter | Regresi Logistik (`results/baseline/`) | 1 | 0,5645 | 0,5577 | — |
| Pembanding Non-DL | Statistik + FFT → SVM (`results/non-dl/`) | 1,2,3 | 0,6725 ± 0,0000 | **0,6757 ± 0,0000** | — |
| TL Sprint 1 (`models/tl/`) | `M0` (dengan DC) | 1 | 0,6376 | 0,6284 | 34.755 |
| **TL Sprint 2 (`models/123450024/`)** | **`M1` (riak AC tanpa DC, *fine-tune* penuh)** | **1,2,3** | **0,7875 ± 0,0070** | **0,7718 ± 0,0062** | **34.755** |

---

## 4. Analisis Diagnostik & Bukti Batasan Data Sprint 1

Walaupun secara angka validasi dalam-blok TL `M1` meningkat tajam (`0,6284` → `0,7718 ± 0,0062`, melampaui Non-DL `+0,0961`), analisis diagnostik `M0 vs M1` dan `B0 vs B1` justru mengungkap **temuan krusial tentang batasan data Sprint 1**:

1. **Mengapa `M1` tidak runtuh di validasi dalam-blok?** Pemeriksaan statistik langsung pada ketiga blok latih+validasi menunjukkan bahwa pergeseran antar-ulangan blok memengaruhi **bukan hanya level DC, tetapi seluruh rezim riak AC**:
   - Blok `1-3` (`selang lurus`, UB-1): `DC = 4735,6 mV`, `std = 55,18 mV`, `skew = −0,001`, `fft_pita1 = 16,15`.
   - Blok `1-2` (`tertekuk 90°`, UB-1): `DC = 4726,2 mV`, `std = 52,56 mV`, `skew = +0,169`, `fft_pita1 = 16,08`.
   - Blok `2-3` (`ujung dinaikkan 30 cm`, UB-2): `DC = 4785,6 mV`, **`std = 28,25 mV`**, **`skew = −0,628`**, **`fft_pita1 = 14,52`**.
   Jadi, ketika DC dibuang (`M1`), blok `2-3` tetap terpisah ekstrem dari blok `1-2` dan `1-3` lewat amplitudo riak (hampir setengahnya) dan *skewness* negatif tajam—sehingga F1 `"ujung dinaikkan"` justru naik ke `0,9836–0,9946`!
2. **Kebingungan `lurus` vs `tertekuk` tetap tinggi:** Pada ketiga seed TL `M1`, tepat **50 dari 89 jendela** kelas `selang lurus` (56%) salah ditebak sebagai `selang tertekuk 90°` (matriks kebingungan baris 0: `[39, 50, 0]`). Ini membuktikan bahwa ketika dua kelas berasal dari ulangan blok yang sama (UB-1), perbedaan beban selang sulit dipisahkan secara bersih hanya dari `bus_mV`.
3. **Bukti bahwa data Sprint 1 belum cukup menjawab pertanyaan kasus:**
   - Sensor arus pompa **INA219 (0x41)** tidak terpasang (`daya.csv` hanya merekam kanal kipas yang mati, arus median `−0,1 mA`).
   - Efek beban pada tegangan rel `bus_mV` konsisten antar-ulangan blok hanya pada **0/8 pasangan** (`reports/mutu-data.md`).
   - Uji sidik blok `B0` tetap **`0,780–0,997`** pada fitur `M1` dan **`0,647–0,996`** pada embedding TL `M1`.
   - Oleh karena itu, angka validasi `0,7718 ± 0,0062` **harus dibaca secara jujur sebagai batas atas optimistis validasi dalam-blok yang masih terkontaminasi sidik blok**, bukan bukti generalisasi lintas blok. Untuk menjawab kasus secara sah di masa depan dibutuhkan pemasangan sensor arus pompa INA219 serta pengacakan keadaan selang di dalam blok (atau bila tanpa slot ulang, evaluasi jujur dilakukan sekali saja pada blok uji dengan `--final` di sprint terakhir dan diduga kuat turun mendekati tebakan acak ~`0,33`).

---

## 5. Cara Mereproduksi (di folder `sprint-1/`)

```bash
# Ablation 1 (M0 vs M1) & Ablation 2 (B0 vs B1) — 1 seed, tanpa --final
python models/123450024/ablation.py --seed 1

# Konfigurasi akhir TL (M1) — 3 seed, tanpa --final
python models/123450024/run.py --seed 1 --mode m1
python models/123450024/run.py --seed 2 --mode m1
python models/123450024/run.py --seed 3 --mode m1

# Verifikasi protokol & tes unit
python -m pytest -q
```
