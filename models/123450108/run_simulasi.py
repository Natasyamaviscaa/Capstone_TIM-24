
"""Pengujian end-to-end Transformer menggunakan data sintetis.

PERHATIAN:
- Data yang digunakan adalah data simulasi, bukan data sensor asli.
- Tidak memanggil data.muat() atau latih.tulis_hasil().
- Hasil disimpan terpisah dari eksperimen primer.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

from src.tim import latih

FOLDER = Path(__file__).resolve().parent
OUT = AKAR / "results" / "123450108_simulasi"


def buat_data(seed=42):
    """Membuat data sintetis dengan bentuk [N, 1, 200]."""
    rng = np.random.default_rng(seed)

    jumlah_per_kelas = 60
    panjang = 200
    jumlah_kelas = 3

    X, y = [], []

    for kelas in range(jumlah_kelas):
        for _ in range(jumlah_per_kelas):
            t = np.linspace(0, 1, panjang, endpoint=False)

            # Pola gelombang berbeda untuk setiap kelas.
            frekuensi = [3, 6, 9][kelas]
            amplitudo = [0.5, 1.0, 1.5][kelas]

            sinyal = (
                amplitudo * np.sin(2 * np.pi * frekuensi * t)
                + rng.normal(0, 0.15, panjang)
            )

            X.append(sinyal.astype(np.float32))
            y.append(kelas)

    X = np.asarray(X, dtype=np.float32)[:, None, :]
    y = np.asarray(y, dtype=np.int64)

    # Acak urutan data.
    indeks = rng.permutation(len(X))
    X, y = X[indeks], y[indeks]

    # Pembagian data secara stratified.
    indeks_train, indeks_val, indeks_test = [], [], []

    for kelas in range(jumlah_kelas):
        idx = np.where(y == kelas)[0]
        indeks_train.extend(idx[:36])
        indeks_val.extend(idx[36:48])
        indeks_test.extend(idx[48:60])

    return (
        X[indeks_train], y[indeks_train],
        X[indeks_val], y[indeks_val],
        X[indeks_test], y[indeks_test],
    )


def muat_model():
    berkas = FOLDER / "model.py"
    spec = importlib.util.spec_from_file_location(
        "model_transformer_simulasi", berkas
    )
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


def main():
    seed = 42
    latih.atur_seed(seed)

    print("=== SIMULASI TRANSFORMER ===")

    Xtr, ytr, Xva, yva, Xte, yte = buat_data(seed)

    print("\nBentuk dataset:")
    print("Train:", Xtr.shape, ytr.shape)
    print("Validation:", Xva.shape, yva.shape)
    print("Test:", Xte.shape, yte.shape)

    modul = muat_model()

    model = modul.buat(
        n_kelas=3,
        n_kanal=Xtr.shape[1],
    )

    print("\nBentuk input model:", Xtr[:2].shape)

    import torch

    with torch.no_grad():
        contoh = model(torch.from_numpy(Xtr[:2]))

    print("Bentuk output logit:", tuple(contoh.shape))

    mulai = time.time()

    info = latih.latih(
        model,
        Xtr, ytr,
        Xva, yva,
        seed=seed,
        epoch=modul.HIPER["epoch"],
        lr=modul.HIPER["lr"],
        batch=modul.HIPER["batch"],
        wd=modul.HIPER["wd"],
        cetak="[Transformer Simulasi]",
    )

    durasi = time.time() - mulai

    logit_val = latih.prediksi(model, Xva)
    pred_val = logit_val.argmax(axis=1)

    logit_test = latih.prediksi(model, Xte)
    pred_test = logit_test.argmax(axis=1)

    hasil = {
        "jenis_data": "simulasi_sintetis",
        "keterangan": "Bukan data sensor asli",
        "seed": seed,
        "bentuk_data": {
            "train": list(Xtr.shape),
            "validation": list(Xva.shape),
            "test": list(Xte.shape),
            "output_logit": list(logit_test.shape),
            "prediksi_test": list(pred_test.shape),
        },
        "metrik": {
            "val_accuracy": float((pred_val == yva).mean()),
            "val_macro_f1": latih.macro_f1(yva, pred_val),
            "test_accuracy": float((pred_test == yte).mean()),
            "test_macro_f1": latih.macro_f1(yte, pred_test),
        },
        "jumlah_parameter": latih.jumlah_parameter(model),
        "epoch_terbaik": info["epoch_terbaik"],
        "durasi_detik": round(durasi, 2),
        "riwayat": info["riwayat"],
    }

    OUT.mkdir(parents=True, exist_ok=True)

    np.save(OUT / "pred_val.npy", pred_val)
    np.save(OUT / "pred_test.npy", pred_test)

    with open(OUT / "hasil_simulasi.json", "w", encoding="utf-8") as f:
        json.dump(hasil, f, indent=2, ensure_ascii=False)

    print("\n=== HASIL SIMULASI ===")
    print(json.dumps(hasil["metrik"], indent=2))
    print("Epoch terbaik:", info["epoch_terbaik"])
    print("Jumlah parameter:", hasil["jumlah_parameter"])
    print("Durasi:", hasil["durasi_detik"], "detik")
    print("\nHasil tersimpan di:", OUT)
    print("SIMULASI SELESAI")


if __name__ == "__main__":
    main()
