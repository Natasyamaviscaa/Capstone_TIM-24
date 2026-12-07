# Catatan Sesi Eksperimen Meja - Tim 24 (sesi-20261117-113416)

## 1. Sesi & Kelengkapan Berkas
- ID Sesi: sesi-20261117-113416 (tanggal rekam 2026-11-17, simulasi=False, sidik_susunan: 78f2f12d10c57939).
- Berkas sesi lengkap: label.csv, daya.csv, aktuator.csv, digital.csv, imu.csv, lingkungan.csv, audio_index.csv, folder audio/ (audio-0001.wav s.d. audio-0036.wav), manifest.json, rencana.yaml, dan log.txt.

## 2. Jumlah Kondisi & Gangguan
- Jumlah kondisi label.csv: 96 kondisi (sesuai rencana 6 blok x 16 kondisi = 96 kondisi, selisih 0).
- Gangguan: (1) seluruh 342.710 baris daya.csv hanya mencatat kanal=kipas (kanal arus pompa tidak ada); (2) log.txt mencatat koneksi Wi-Fi ESP32 (tcp://192.168.1.102:3333) sempat terputus dan tersambung ulang.

## 3. Arus Antar-Keadaan Selang per Daya Pompa (120, 160, 200, 255)
Pada daya.csv sesi ini (kanal kipas, [t_mulai_host+1s, t_selesai_host)), rata-rata arus_mA tidak membedakan beban_pompa karena kanal pompa tidak terekam:
- Selang lurus: 120 (-0.138 mA, std 0.139), 160 (-0.138 mA, std 0.140), 200 (-0.138 mA, std 0.140), 255 (-0.138 mA, std 0.139).
- Selang tertekuk 90 derajat: 120 (-0.137 mA, std 0.141), 160 (-0.135 mA, std 0.138), 200 (-0.137 mA, std 0.139), 255 (-0.137 mA, std 0.140).
- Ujung selang dinaikkan 30 cm: 120 (-0.137 mA, std 0.140), 160 (-0.135 mA, std 0.139), 200 (-0.136 mA, std 0.145), 255 (-0.136 mA, std 0.139).

## 4. Kondisi Dipakai vs. Dikeluarkan
- Dipakai untuk pelatihan/evaluasi arus pompa 200 Hz: 0 kondisi dari daya.csv sesi ini (kanal kipas).
- Dikeluarkan/ditahan: seluruh 96 kondisi pada sesi-20261117-113416 ditahan hingga tersedia rekaman daya.csv kanal pompa yang valid.

## 5. Penyamaan data_hash Antaranggota
1. Seluruh anggota memakai daftar berkas yang sama di data/MANIFEST.json.
2. Setiap anggota meletakkan berkas sesi yang identik pada jalur yang sama di bawah data/.
3. Setiap anggota menjalankan perintah penyamaan hash di akar repositori dan memastikan nilainya sama.

```bash
python -c 'from src.common import manifest; print(manifest.data_hash())'
```
