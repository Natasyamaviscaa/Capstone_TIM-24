
"""Menjalankan eksperimen model pada data simulasi.

Penggunaan:
    python run_all_simulasi.py
"""

from pathlib import Path
import subprocess
import sys
import json

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
RESULTS = ROOT / "results" / "simulasi"
REPORTS = ROOT / "reports"

ANGGOTA = [
    "123450011",
    "123450020",
    "123450024",
    "123450108",
]


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    status = []

    for nim in ANGGOTA:
        folder = MODELS / nim

        # Transformer memiliki runner simulasi khusus.
        if nim == "123450108":
            runner = folder / "run_simulasi.py"
            perintah = [sys.executable, str(runner)]
        else:
            runner = folder / "run.py"
            perintah = [sys.executable, str(runner), "--seed", "1"]

        if not runner.exists() or runner.stat().st_size == 0:
            print(f"[SKIP] {nim}: runner belum tersedia.")
            status.append((nim, "Belum tersedia"))
            continue

        print(f"\nMenjalankan model {nim}...")
        hasil = subprocess.run(perintah, cwd=ROOT)

        if hasil.returncode == 0:
            print(f"[OK] {nim}")
            status.append((nim, "Berhasil dijalankan"))
        else:
            print(f"[GAGAL] {nim}: periksa pesan error di atas.")
            status.append((nim, "Gagal"))

    baris = [
        "# Status Eksperimen Data Simulasi",
        "",
        "| NIM | Status |",
        "|---|---|",
    ]

    for nim, hasil in status:
        baris.append(f"| {nim} | {hasil} |")

    (REPORTS / "status_simulasi.md").write_text(
        "\n".join(baris) + "\n",
        encoding="utf-8",
    )

    print("\nEksperimen simulasi selesai.")
    print("Laporan:", REPORTS / "status_simulasi.md")


if __name__ == "__main__":
    main()
