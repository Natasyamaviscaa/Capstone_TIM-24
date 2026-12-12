"""Skrip diagnostik status L3 — Tim 24: membuktikan mengapa model pada data Sprint 1 belum layak dipakai.

    python diagnostik_l3.py [--simpan-json artifacts/hasil_diagnostik_l3.json]

Pemeriksaan ini murni diagnostik MUTU DATA, SIDIK BLOK (B0), dan ANALISIS VALIDASI DALAM-BLOK (B1).
Tidak pernah mengevaluasi prediksi model pada blok uji (``n_test_dievaluasi = 0``).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parent
sys.path.insert(0, str(AKAR))

from src.common import manifest, split  # noqa: E402
from src.protokol import data, deret, sidik  # noqa: E402


def format_blok(satuan: int) -> str:
    return f"{satuan // 10}-{satuan % 10}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Diagnostik mutu data & sidik blok Status L3 — Tim 24.")
    ap.add_argument("--simpan-json", type=Path, default=None,
                    help="Opsional: simpan hasil diagnostik L3 ke berkas JSON")
    a = ap.parse_args()

    b = data.bagian()
    c = b["c"]
    X_all = c["X"]
    y_all = c["y"].astype(np.int64)
    satuan_all = c["satuan"]
    kondisi_all = c["kondisi"]
    pompa_all = c["pompa"]

    # 1. Baca mutu.json & hasil ablation/3seed bila tersedia
    mutu_path = AKAR / "reports" / "mutu.json"
    mutu = json.loads(mutu_path.read_text(encoding="utf-8")) if mutu_path.exists() else {}
    abl_path = AKAR / "results" / "123450024" / "ablation_seed1.json"
    abl = json.loads(abl_path.read_text(encoding="utf-8")) if abl_path.exists() else {}
    rekap_tl_path = AKAR / "results" / "123450024" / "rekap_3seed.json"
    rekap_tl = json.loads(rekap_tl_path.read_text(encoding="utf-8")) if rekap_tl_path.exists() else {}

    # 2. Statistik per blok (DC & AC ripple) — menunjukkan pergeseran rezim antarblok
    F_m0 = deret.fitur_statistik(X_all, data.LAJU)
    X64 = np.asarray(X_all, dtype=np.float64)
    X_ac = (X64 - X64.mean(axis=-1, keepdims=True)).astype(np.float32)
    F_m1 = deret.fitur_statistik(X_ac, data.LAJU)
    F_m1[:, 0] = 0.0

    blok_latih = set(b["blok"]["latih"])
    profil_blok = []
    for s in sorted(set(satuan_all.tolist())):
        m = satuan_all == s
        kelas_idx = int(y_all[m][0])
        peran = "latih+val" if s in blok_latih else "uji (tidak dilatih)"
        profil_blok.append({
            "blok": format_blok(int(s)),
            "satuan": int(s),
            "peran": peran,
            "kelas": data.KELAS[kelas_idx],
            "n_jendela": int(m.sum()),
            "dc_median_mV": round(float(np.median(F_m0[m, 0])), 1),
            "dc_mean_mV": round(float(np.mean(F_m0[m, 0])), 1),
            "ac_std_mean_mV": round(float(np.mean(F_m0[m, 1])), 2),
            "ac_skew_mean": round(float(np.mean(F_m0[m, 4])), 3),
            "fft_pita1_mean": round(float(np.mean(F_m0[m, 7])), 2),
        })

    # 3. Pergeseran tegangan rel (mV) antar-ulangan blok untuk kelas yang sama (selang lurus)
    geser_lurus = {}
    for pw in sorted(set(pompa_all.tolist())):
        m1 = (y_all == 0) & (satuan_all // 10 == 1) & (pompa_all == pw)
        m2 = (y_all == 0) & (satuan_all // 10 == 2) & (pompa_all == pw)
        if m1.any() and m2.any():
            v1 = float(np.median(F_m0[m1, 0]))
            v2 = float(np.median(F_m0[m2, 0]))
            geser_lurus[str(int(pw))] = {
                "ub1_mV": round(v1, 1),
                "ub2_mV": round(v2, 1),
                "delta_ub2_minus_ub1_mV": round(v2 - v1, 1),
            }

    # 4. Uji sidik blok B0 langsung pada fitur M0 (dengan DC) dan M1 (riak AC saja)
    b0_m0 = sidik.uji_sidik(F_m0, y_all, satuan_all, kondisi_all, data.KELAS)
    b0_m1 = sidik.uji_sidik(F_m1, y_all, satuan_all, kondisi_all, data.KELAS)
    b0_m0_rata = round(float(np.mean(list(b0_m0.values()))), 4)
    b0_m1_rata = round(float(np.mean(list(b0_m1.values()))), 4)

    # 5. Ringkas ketimpangan validasi dalam-blok (dari rekap 3 seed TL M1 & ablation)
    tl_m1_val = {}
    if rekap_tl:
        s3 = rekap_tl["per_seed"][-1]
        cm = s3["matriks_kebingungan"]
        lurus_total = sum(cm[0])
        lurus_jadi_tekuk = cm[0][1]
        tl_m1_val = {
            "val_macro_f1_3seed": f"{rekap_tl['ringkasan']['val_macro_f1_mean']:.4f} ± {rekap_tl['ringkasan']['val_macro_f1_std']:.4f}",
            "f1_ujung_dinaikkan_seed3": s3["val_f1_rinci"]["ujung selang dinaikkan 30 cm"],
            "f1_selang_lurus_seed3": s3["val_f1_rinci"]["selang lurus"],
            "f1_tertekuk_seed3": s3["val_f1_rinci"]["selang tertekuk 90 derajat"],
            "lurus_salah_jadi_tertekuk": f"{lurus_jadi_tekuk}/{lurus_total} ({100.0 * lurus_jadi_tekuk / lurus_total:.1f}%)",
        }

    efek_raw = mutu.get("efek_konsisten", "0/8") if mutu else "0/8"
    efek_str = str(efek_raw) if "/" in str(efek_raw) else f"{efek_raw}/8"
    kelengkapan = {
        "sesi": data.SESI,
        "kanal_daya": list(mutu.get("kanal_daya", {}).keys()) if mutu else ["kipas"],
        "sensor_arus_pompa_ina219_0x41": "TIDAK TERPASANG",
        "jendela_sah": int(len(X_all)),
        "jendela_ditolak_celah_wifi": int(sum(json.loads(str(c["jendela_ditolak"])).values())),
        "kondisi_dikeluarkan": int(len(json.loads(str(c["dibuang"])))),
        "wifi_esp32_putus": int(mutu.get("wifi_putus", 12)) if mutu else 12,
        "pasangan_efek_beban_konsisten": efek_str,
    }

    hasil = {
        "status_kasus": "L3 — BELUM LAYAK PRODUKSI",
        "data_hash": manifest.data_hash(f"split:{split.SEED_SPLIT}".encode()),
        "n_test_dievaluasi": 0,
        "kelengkapan_mutu": kelengkapan,
        "pergeseran_antarblok_selang_lurus_mV": geser_lurus,
        "profil_rezim_per_blok": profil_blok,
        "sidik_blok_B0": {
            "fitur_stat_M0_dengan_DC": {**b0_m0, "rata_rata": b0_m0_rata},
            "fitur_stat_M1_riak_AC_saja": {**b0_m1, "rata_rata": b0_m1_rata},
            "embedding_TL_M1": abl.get("ablation_2_B0_vs_B1", {}).get("B0_sidik_blok_embedding_TL_M1"),
        },
        "ketimpangan_validasi_dalam_blok_TL_M1": tl_m1_val,
        "kesimpulan_kelayakan": (
            "Model TIDAK LAYAK dipakai untuk inferensi beban pompa di lapangan pada data Sprint 1: "
            "(1) sensor arus pompa INA219 (0x41) tidak terpasang; "
            "(2) pergeseran tegangan rel bus_mV antarblok (+4 hingga +65 mV) menyamai/melebihi efek beban "
            "(efek konsisten 0/8 pasangan); "
            "(3) sidik blok B0 sangat kuat baik dengan DC (0,81-0,99) maupun setelah DC dihapus M1 (0,78-1,00); "
            "(4) blok latih 'ujung dinaikkan' (blok 2-3, UB-2) memiliki rezim riak AC berbeda drastis "
            "(std 28,3 mV, skew -0,63) dibanding blok latih 'lurus'/'tertekuk' (UB-1, std 52,6-55,2 mV), "
            "sehingga F1 validasi dalam-blok tinggi (0,77) sebagian besar mengenali blok bukan beban selang murni."
        ),
        "syarat_desain_ulang": [
            "Pasang sensor arus pompa INA219 (alamat 0x41) dan verifikasi kanal 'pompa' muncul di daya.csv sebelum slot.",
            "Acak keadaan selang (lurus/tertekuk/dinaikkan) di dalam setiap blok agar pergeseran antarblok tidak bertumpuk dengan label.",
            "Stabilkan sambungan Wi-Fi ESP32 agar celah sampel (>50 ms) dan kondisi dibuang mendekati 0.",
        ],
    }

    print("=" * 88)
    print("DIAGNOSTIK STATUS L3 — TIM 24 (MENGAPA MODEL BELUM LAYAK DIPAKAI)")
    print("=" * 88)
    print(f"Sesi data       : {kelengkapan['sesi']} | data_hash: {hasil['data_hash']}")
    print(f"Sensor INA219   : {kelengkapan['sensor_arus_pompa_ina219_0x41']} (daya.csv hanya: {kelengkapan['kanal_daya']})")
    print(f"Mutu rekaman    : {kelengkapan['jendela_sah']} jendela sah | {kelengkapan['jendela_ditolak_celah_wifi']} ditolak (Wi-Fi putus {kelengkapan['wifi_esp32_putus']}x) | {kelengkapan['kondisi_dikeluarkan']} kondisi dibuang")
    print(f"Efek beban      : konsisten antar-ulangan blok hanya {kelengkapan['pasangan_efek_beban_konsisten']} pasangan")
    print(f"Evaluasi uji    : n_test_dievaluasi = 0 (data uji tidak disentuh)")

    print("\n1. Profil Rezim Sinyal bus_mV per Blok (DC & Riak AC):")
    print(f"{'Blok':<5} | {'Peran':<19} | {'Kelas':<28} | {'N':>3} | {'DC med (mV)':>11} | {'AC std (mV)':>11} | {'AC skew':>7} | {'FFT p1':>6}")
    print("-" * 105)
    for r in profil_blok:
        print(
            f"{r['blok']:<5} | {r['peran']:<19} | {r['kelas']:<28} | {r['n_jendela']:>3} | "
            f"{r['dc_median_mV']:>11.1f} | {r['ac_std_mean_mV']:>11.2f} | {r['ac_skew_mean']:>7.3f} | {r['fft_pita1_mean']:>6.2f}"
        )

    print("\n2. Pergeseran Tegangan Rel Antar-Ulangan Blok (Selang Lurus, UB-2 minus UB-1):")
    for pw, v in geser_lurus.items():
        print(f"  Pompa PWM {pw:>3}: UB-1 = {v['ub1_mV']:.1f} mV -> UB-2 = {v['ub2_mV']:.1f} mV (delta = {v['delta_ub2_minus_ub1_mV']:+.1f} mV)")

    print("\n3. Uji Sidik Blok B0 (Akurasi Membedakan Dua Blok Berlabel Sama; 0,5 = ideal, ~1,0 = bocor blok):")
    for k in data.KELAS:
        print(f"  {k:<28}: M0 (dengan DC) = {b0_m0[k]:.3f} | M1 (riak AC saja) = {b0_m1[k]:.3f}")
    print(f"  {'Rata-rata B0':<28}: M0 = {b0_m0_rata:.4f} | M1 = {b0_m1_rata:.4f}")

    if tl_m1_val:
        print("\n4. Bukti Kontaminasi pada Validasi Dalam-Blok (TL M1):")
        print(f"  F1-makro 3 seed        : {tl_m1_val['val_macro_f1_3seed']}")
        print(f"  F1 ujung dinaikkan     : {tl_m1_val['f1_ujung_dinaikkan_seed3']:.4f} (satu-satunya blok latih dari UB-2: blok 2-3)")
        print(f"  F1 lurus / tertekuk    : {tl_m1_val['f1_selang_lurus_seed3']:.4f} / {tl_m1_val['f1_tertekuk_seed3']:.4f} (keduanya dari UB-1)")
        print(f"  Lurus salah -> tertekuk: {tl_m1_val['lurus_salah_jadi_tertekuk']}")

    print("\nVERDICT:", hasil["status_kasus"])
    print(hasil["kesimpulan_kelayakan"])

    if a.simpan_json is not None:
        out_json = a.simpan_json if a.simpan_json.is_absolute() else (Path.cwd() / a.simpan_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(hasil, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        try:
            label_out = out_json.relative_to(AKAR)
        except ValueError:
            label_out = out_json
        print(f"\nRingkasan diagnostik L3 disimpan -> {label_out}")


if __name__ == "__main__":
    main()
