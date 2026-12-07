from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

from src.tim import latih
from src.common import split

FOLDER = Path(__file__).resolve().parent
NIM = FOLDER.name
SESI = "sesi-20261117-113416"


def muat_modul(nama, berkas):
    spec = importlib.util.spec_from_file_location(nama, berkas)
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


def data_hash():
    nama_berkas = [
        f"data/{SESI}/aktuator.csv",
        f"data/{SESI}/daya.csv",
        f"data/{SESI}/label.csv",
        f"data/{SESI}/rencana.yaml",
    ]
    h = hashlib.sha256()
    for nama in sorted(nama_berkas):
        h.update(nama.encode("utf-8"))
        with (AKAR / nama).open("rb") as f:
            for bagian in iter(lambda: f.read(1 << 20), b""):
                h.update(bagian)
    h.update(f"split:{split.SEED_SPLIT}".encode())
    return h.hexdigest()[:32]


def macro_f1(y, p):
    skor = []
    for kelas in np.unique(np.concatenate([y, p])):
        tp = int(((p == kelas) & (y == kelas)).sum())
        fp = int(((p == kelas) & (y != kelas)).sum())
        fn = int(((p != kelas) & (y == kelas)).sum())
        skor.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(skor))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--variasi",
        choices=["baseline", "patch10", "layer1"],
        required=True,
    )
    parser.add_argument("--perangkat", default="cpu laptop")
    args = parser.parse_args()

    data = muat_modul("data_transformer_sprint2", FOLDER / "data_sprint2.py")
    model_module = muat_modul(
        "model_transformer_sprint2", FOLDER / "model_sprint2.py"
    )

    latih.atur_seed(args.seed)
    Xtr, ytr, Xva, yva, Xte, _ = data.muat()

    keluaran = int(ytr.max()) + 1

    mulai = time.time()
    model, info = model_module.jalankan(
        Xtr, ytr, Xva, yva, Xte,
        seed=args.seed,
        latih=latih,
        cetak=f"[Transformer Sprint 2 - {args.variasi}]",
        keluaran=keluaran,
        kodek=None,
        variasi=args.variasi,
    )
    durasi = time.time() - mulai

    pred_val = np.asarray(latih.prediksi(model, Xva)).argmax(axis=1)
    y_val = np.asarray(yva).astype(np.int64)
    pred_val = pred_val.astype(np.int64)

    folder_hasil = (
        AKAR / "results" / f"{NIM}_sprint2"
        / args.variasi / f"seed_{args.seed}"
    )
    folder_hasil.mkdir(parents=True, exist_ok=True)

    np.save(folder_hasil / "pred_val.npy", pred_val)

    metrik = {
        "val_acc": float((y_val == pred_val).mean()),
        "val_macro_f1": macro_f1(y_val, pred_val),
    }
    hasil = {
        "metrik": {k: round(v, 6) for k, v in metrik.items()},
        "seed": args.seed,
        "data_hash": data_hash(),
        "perangkat": args.perangkat,
        "model": f"transformer_sprint2_{args.variasi}",
        "n_val": len(y_val),
        "n_test": 0,
        "durasi_detik": round(durasi, 2),
    }

    (folder_hasil / "metrics.json").write_text(
        json.dumps(hasil, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    tambahan = {
        "variasi": args.variasi,
        "seed": args.seed,
        "hiperparameter": model_module.konfigurasi(args.variasi),
        "jumlah_parameter": latih.jumlah_parameter(model),
        "latensi_ms": latih.latensi_ms(model, Xva),
        "durasi_detik": durasi,
        **info,
    }

    (folder_hasil / "tambahan.json").write_text(
        json.dumps(tambahan, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(hasil, indent=2, ensure_ascii=False))
    print(f"Hasil tersimpan di: {folder_hasil}")


if __name__ == "__main__":
    main()
