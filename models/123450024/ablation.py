from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.common import manifest, split  # noqa: E402
from src.protokol import data, deret, sidik  # noqa: E402
from src.tim import latih  # noqa: E402

FOLDER = Path(__file__).resolve().parent.name


def muat_model():
    spec = importlib.util.spec_from_file_location("model_jalur_tl_abl", Path(__file__).with_name("model.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def evaluasi_validasi(yva: np.ndarray, pred_val: np.ndarray, pompa_val: np.ndarray) -> dict:
    mt = data.metrik_tim(yva, pred_val)
    acc = float((pred_val == yva).mean())
    per_daya = {
        str(int(pw)): data.metrik_tim(yva[pompa_val == pw], pred_val[pompa_val == pw])["val_f1_makro"]
        for pw in sorted(set(pompa_val.tolist()))
    }
    M = np.zeros((3, 3), dtype=int)
    for a, t in zip(yva, pred_val):
        M[int(a), int(t)] += 1
    rinci = mt["val_f1_rinci"]
    f1_dinaikkan = rinci["ujung selang dinaikkan 30 cm"]
    f1_lurus_tekuk_rata = round(
        0.5 * (rinci["selang lurus"] + rinci["selang tertekuk 90 derajat"]), 4
    )
    return {
        "val_acc": round(acc, 6),
        "val_macro_f1": mt["val_f1_makro"],
        "val_f1_rinci": rinci,
        "f1_dinaikkan": f1_dinaikkan,
        "f1_lurus_vs_tekuk_rata": f1_lurus_tekuk_rata,
        "selisih_dinaikkan_vs_lurus_tekuk": round(f1_dinaikkan - f1_lurus_tekuk_rata, 4),
        "f1_per_daya": per_daya,
        "matriks_kebingungan": M.tolist(),
    }


def jalankan_varian(jalur, nama: str, Xtr, ytr, Xva, yva, pompa_val, seed: int, bekukan_backbone: bool = False):
    latih.atur_seed(seed)
    t0 = time.time()
    model, info = jalur.jalankan(
        Xtr,
        ytr,
        Xva,
        yva,
        None,
        seed=seed,
        latih=latih,
        cetak=f"ablation:{nama}",
        keluaran=len(data.KELAS),
        bekukan_backbone=bekukan_backbone,
    )
    logit_val = latih.prediksi(model, Xva)
    pred_val = logit_val.argmax(1)
    durasi = round(time.time() - t0, 2)
    ev = evaluasi_validasi(yva, pred_val, pompa_val)
    return model, {
        "varian": nama,
        "seed": seed,
        "bekukan_backbone": bekukan_backbone,
        "durasi_detik": durasi,
        "epoch_terbaik": info["epoch_terbaik"],
        "parameter": latih.jumlah_parameter(model),
        **ev,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    jalur = muat_model()
    b = data.bagian()
    c = b["c"]
    X_all_raw = c["X"]
    y_all = c["y"].astype(np.int64)
    satuan_all = c["satuan"]
    kondisi_all = c["kondisi"]
    pompa_val = c["pompa"][b["val"]]

    Xtr_raw, ytr = X_all_raw[b["latih"]], y_all[b["latih"]]
    Xva_raw, yva = X_all_raw[b["val"]], y_all[b["val"]]

    # Siapkan M0 (dengan DC) dan M1 (tanpa DC / riak AC saja)
    Xtr_m0, Xva_m0, _ = jalur.siapkan_masukan(Xtr_raw, Xva_raw, None, mode="m0")
    Xtr_m1, Xva_m1, _ = jalur.siapkan_masukan(Xtr_raw, Xva_raw, None, mode="m1")

    # 1. Ablation 1 (M0 vs M1) + kontrol TL (M0_beku)
    model_m0, res_m0 = jalankan_varian(jalur, "M0_utuh_dengan_DC", Xtr_m0, ytr, Xva_m0, yva, pompa_val, a.seed, False)
    model_m1, res_m1 = jalankan_varian(jalur, "M1_riak_AC_tanpa_DC", Xtr_m1, ytr, Xva_m1, yva, pompa_val, a.seed, False)
    _, res_m0_beku = jalankan_varian(jalur, "M0_backbone_beku", Xtr_m0, ytr, Xva_m0, yva, pompa_val, a.seed, True)

    # 2. Ablation 2 (B0 vs B1): diagnostik sidik blok (pemeriksaan DATA, bukan evaluasi kelas uji)
    #    - B0 pada fitur statistik+FFT M0 (utuh) dan M1 (tanpa DC)
    F_stat_m0 = deret.fitur_statistik(X_all_raw, data.LAJU)
    X_all_ac = jalur.buang_dc_per_jendela(X_all_raw)
    F_stat_m1 = deret.fitur_statistik(X_all_ac, data.LAJU)
    F_stat_m1[:, 0] = 0.0  # pastikan kolom mean eksak 0 (bebas sisa pembulatan float32)
    b0_stat_m0 = sidik.uji_sidik(F_stat_m0, y_all, satuan_all, kondisi_all, data.KELAS)
    b0_stat_m1 = sidik.uji_sidik(F_stat_m1, y_all, satuan_all, kondisi_all, data.KELAS)

    #    - B0 pada embedding 32-dim backbone TL (M0 vs M1) — menggunakan skala latih masing-masing
    X_all_m0 = deret.StandarKanal(Xtr_raw)(X_all_raw)
    X_all_m1 = deret.StandarKanal(jalur.buang_dc_per_jendela(Xtr_raw))(X_all_ac)
    emb_m0 = jalur.ekstrak_fitur(model_m0, X_all_m0)
    emb_m1 = jalur.ekstrak_fitur(model_m1, X_all_m1)
    b0_tl_m0 = sidik.uji_sidik(emb_m0, y_all, satuan_all, kondisi_all, data.KELAS)
    b0_tl_m1 = sidik.uji_sidik(emb_m1, y_all, satuan_all, kondisi_all, data.KELAS)

    def rata_b0(d: dict) -> float:
        vals = [v for v in d.values() if v is not None]
        return round(float(np.mean(vals)), 4) if vals else 0.0

    ringkasan = {
        "nim": FOLDER,
        "seed": a.seed,
        "data_hash": manifest.data_hash(f"split:{split.SEED_SPLIT}".encode()),
        "n_latih": int(len(ytr)),
        "n_val": int(len(yva)),
        "n_test_dievaluasi": 0,
        "ablation_1_M0_vs_M1": {
            "M0": res_m0,
            "M1": res_m1,
            "M0_backbone_beku": res_m0_beku,
            "delta_f1_M1_minus_M0": round(res_m1["val_macro_f1"] - res_m0["val_macro_f1"], 4),
            "delta_acc_M1_minus_M0": round(res_m1["val_acc"] - res_m0["val_acc"], 6),
        },
        "ablation_2_B0_vs_B1": {
            "B0_sidik_blok_fitur_stat_M0": {**b0_stat_m0, "rata_rata": rata_b0(b0_stat_m0)},
            "B0_sidik_blok_fitur_stat_M1": {**b0_stat_m1, "rata_rata": rata_b0(b0_stat_m1)},
            "B0_sidik_blok_embedding_TL_M0": {**b0_tl_m0, "rata_rata": rata_b0(b0_tl_m0)},
            "B0_sidik_blok_embedding_TL_M1": {**b0_tl_m1, "rata_rata": rata_b0(b0_tl_m1)},
            "B1_validasi_TL_M0": {
                "f1_dinaikkan": res_m0["f1_dinaikkan"],
                "f1_lurus": res_m0["val_f1_rinci"]["selang lurus"],
                "f1_tertekuk": res_m0["val_f1_rinci"]["selang tertekuk 90 derajat"],
                "f1_lurus_vs_tekuk_rata": res_m0["f1_lurus_vs_tekuk_rata"],
                "selisih_dinaikkan_vs_lurus_tekuk": res_m0["selisih_dinaikkan_vs_lurus_tekuk"],
            },
            "B1_validasi_TL_M1": {
                "f1_dinaikkan": res_m1["f1_dinaikkan"],
                "f1_lurus": res_m1["val_f1_rinci"]["selang lurus"],
                "f1_tertekuk": res_m1["val_f1_rinci"]["selang tertekuk 90 derajat"],
                "f1_lurus_vs_tekuk_rata": res_m1["f1_lurus_vs_tekuk_rata"],
                "selisih_dinaikkan_vs_lurus_tekuk": res_m1["selisih_dinaikkan_vs_lurus_tekuk"],
            },
        },
    }

    out = AKAR / "results" / FOLDER / f"ablation_seed{a.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(ringkasan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n=== RINGKASAN ABLATION TL ===", flush=True)
    print(f"M0 (dengan DC)    : val_macro_f1={res_m0['val_macro_f1']:.4f}, val_acc={res_m0['val_acc']:.4f}, F1 kelas={res_m0['val_f1_rinci']}")
    print(f"M1 (riak AC saja) : val_macro_f1={res_m1['val_macro_f1']:.4f}, val_acc={res_m1['val_acc']:.4f}, F1 kelas={res_m1['val_f1_rinci']}")
    print(f"M0 backbone beku  : val_macro_f1={res_m0_beku['val_macro_f1']:.4f}, val_acc={res_m0_beku['val_acc']:.4f}")
    print(f"B0 sidik blok stat M0: {b0_stat_m0} (rata={rata_b0(b0_stat_m0)})")
    print(f"B0 sidik blok stat M1: {b0_stat_m1} (rata={rata_b0(b0_stat_m1)})")
    print(f"B0 sidik blok TL   M0: {b0_tl_m0} (rata={rata_b0(b0_tl_m0)})")
    print(f"B0 sidik blok TL   M1: {b0_tl_m1} (rata={rata_b0(b0_tl_m1)})")
    print(f"Tersimpan -> {out.relative_to(AKAR)}", flush=True)


if __name__ == "__main__":
    main()
