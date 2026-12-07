
"""Menjalankan eksperimen seluruh model menggunakan data primer tim.

Penggunaan:
    python run_all.py
    python run_all.py --seeds 1 2 3
"""

from pathlib import Path
import subprocess
import sys
import json
import argparse

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"

ANGGOTA = [
    "123450011",
    "123450020",
    "123450024",
    "123450108",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[1])
    args = parser.parse_args()

    REPORTS.mkdir(parents=True, exist_ok=True)
    status = []
    metrik_model = []

    for nim in ANGGOTA:
        runner = MODELS / nim / "run.py"

        if not runner.exists() or runner.stat().st_size == 0:
            print(f"[SKIP] {nim}: runner belum tersedia.")
            status.append((nim, "Runner belum tersedia"))
            continue

        for seed in args.seeds:
            perintah = [
                sys.executable,
                str(runner),
                "--seed",
                str(seed),
            ]

            print(f"\nMenjalankan {nim}, seed {seed}...")
            hasil = subprocess.run(perintah, cwd=ROOT)

            if hasil.returncode != 0:
                print(f"[GAGAL] {nim}, seed {seed}")
                status.append((nim, f"Seed {seed}: gagal"))
                continue

            file_metrik = RESULTS / nim / "metrics.json"

            if file_metrik.exists():
                data = json.loads(file_metrik.read_text(encoding="utf-8"))
                metrik = data.get("metrik", data)
                metrik_model.append((nim, seed, metrik))
                status.append((nim, f"Seed {seed}: berhasil"))
            else:
                status.append(
                    (nim, f"Seed {seed}: berjalan, metrics.json belum tersedia")
                )

    tabel = [
        "# Hasil Eksperimen Data Primer",
        "",
        "| NIM | Seed | Accuracy Validasi | Macro F1 Validasi |",
        "|---|---:|---:|---:|",
    ]

    for nim, seed, metrik in metrik_model:
        acc = metrik.get("val_acc", float("nan"))
        f1 = metrik.get("val_macro_f1", float("nan"))
        tabel.append(f"| {nim} | {seed} | {acc:.4f} | {f1:.4f} |")

    tabel += ["", "## Status Eksekusi", "", "| NIM | Status |", "|---|---|"]

    for nim, hasil in status:
        tabel.append(f"| {nim} | {hasil} |")

    output = REPORTS / "hasil_komparasi.md"
    output.write_text("\n".join(tabel) + "\n", encoding="utf-8")

    print("\nEksperimen data primer selesai.")
    print("Laporan:", output)


if __name__ == "__main__":
    main()
