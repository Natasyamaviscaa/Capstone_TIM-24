# Tim 24 — Diagnosis beban pompa dari sinyal listrik saja

Pilar Mesin dan Energi · Sesi data primer: `sesi-20261117-113416` · **Status Kasus: L3 (B-min longgar)**.

> **Disclaimer Status L3:** Data Sprint 1 dipakai apa adanya tanpa sensor arus pompa INA219 (`0x41`); sinyal listrik yang tersedia hanya tegangan rel 5 V (`bus_mV`). Pergeseran tegangan antarblok menyamai/melebihi efek beban (`0/8` pasangan konsisten) dan sidik blok `B0` tetap kuat (`0,81–0,99` pada `M0`; `0,78–1,00` pada `M1` tanpa DC). Artefak ONNX di bawah adalah purwarupa inferensi DoD B dengan keterbatasan ilmiah terbuka dan **belum layak dipakai di produksi**; data uji (`850` jendela) tidak disentuh (`n_test = 0`).

## Ringkasan Artefak Inferensi (DoD B)

- **Jalur terpilih:** Transfer Learning `M1` ([`sprint-1/models/123450024/`](sprint-1/models/123450024/)) — dipilih berdasarkan **akurasi Sprint 2 (3 seed + ablation `M1`, bukan F1 Sprint 1) sekaligus latensi CPU dan ukuran model** (`34.755` parameter, lebih kecil daripada CNN `43.747` & Transformer `85.123`, dan 3,5× lebih cepat end-to-end daripada Non-DL SVM `0,685 ms`).
- **Artefak ONNX & skrip:** [`sprint-1/artifacts/tl_m1.onnx`](sprint-1/artifacts/tl_m1.onnx), [`sprint-1/inferensi.py`](sprint-1/inferensi.py) (ringan, tanpa PyTorch), [`sprint-1/ekspor_onnx.py`](sprint-1/ekspor_onnx.py), dan skrip diagnostik [`sprint-1/diagnostik_l3.py`](sprint-1/diagnostik_l3.py).
- **Ukuran berkas ONNX:** **`139,28 KB`** (`142.627 byte`).
- **Latensi 1 contoh di CPU (`Intel Core i3-1005G1`, 1 thread, `onnxruntime 1.32.0`, 500 ulangan):** **`0,144 ms`** median (ONNX forward, p95 `0,258 ms`) · **`0,198 ms`** median (end-to-end praproses `M1` + ONNX, p95 `0,357 ms`).
- **Validasi (`n_val = 287`, `n_test = 0`):** `val_macro_f1 = 0,7718 ± 0,0062` (3 seed; seed 3 ONNX = `0,7719`, cocok `287/287` dengan PyTorch, beda logit maks `9,537e-07`).

### 5 Contoh Inferensi dari Data Validasi (Bukan Data Uji)

| No | Indeks Val | Blok | Daya Pompa (PWM) | Label Asli | Prediksi Model (ONNX) | Keyakinan | Status |
|---:|---:|---|---:|---|---|---:|---|
| 1 | 132 | `1-3` | 255 | `selang lurus` | `selang lurus` | 0,5691 | Benar |
| 2 | 168 | `1-3` | 120 | `selang lurus` | `selang tertekuk 90 derajat` | 0,5932 | Salah |
| 3 | 55 | `1-2` | 160 | `selang tertekuk 90 derajat` | `selang tertekuk 90 derajat` | 0,6212 | Benar |
| 4 | 12 | `1-2` | 200 | `selang tertekuk 90 derajat` | `selang lurus` | 0,6081 | Salah |
| 5 | 241 | `2-3` | 255 | `ujung selang dinaikkan 30 cm` | `ujung selang dinaikkan 30 cm` | 0,8064 | Benar |

*Diagnostik L3 (`sprint-1/diagnostik_l3.py`):* kelas `ujung dinaikkan` (`blok 2-3`, UB-2) memiliki keyakinan tinggi (`0,8064`, F1 `0,9946`) karena rezim riak AC blok `2-3` berbeda tajam (`std 29,26 mV`, `skew −0,707`) dibanding `blok 1-2`/`1-3` (`std 53,2–53,5 mV`), sedangkan `selang lurus` vs `tertekuk 90°` di UB-1 masih tertukar tinggi (`50/89` = `56,2%`) dan sidik blok `B0` tetap `0,780–0,997`.

## Struktur & Dokumentasi Lengkap

| Dokumen / Folder | Isi | Status |
|---|---|---|
| [`sprint-1/README.md`](sprint-1/README.md) | Dokumentasi lengkap, komparasi jalur, tabel inferensi, cuplikan mutu, dan cara menjalankan | selesai |
| [`sprint-1/reports/tim.md`](sprint-1/reports/tim.md) | Laporan tim resmi (6 bagian + spesifikasi & alasan pemilihan DoD B) | selesai |
| [`sprint-1/reports/analisis_dod_b.md`](sprint-1/reports/analisis_dod_b.md) | Analisis lengkap DoD B, benchmark CPU, 5 contoh validasi, dan diagnostik Status L3 | selesai |
| [`sprint-1/inferensi.py`](sprint-1/inferensi.py) & [`sprint-1/diagnostik_l3.py`](sprint-1/diagnostik_l3.py) | Skrip inferensi CPU ringan (ONNX Runtime) & skrip diagnostik mutu/sidik blok | selesai |

Mulai dari [`sprint-1/README.md`](sprint-1/README.md).
