from __future__ import annotations
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

AKAR = Path(__file__).resolve().parent


def baca_cpu() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for baris in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if baris.lower().startswith("model name") and ":" in baris:
                return baris.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def softmax(z: np.ndarray) -> np.ndarray:
    z_geser = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z_geser)
    return e / np.sum(e, axis=-1, keepdims=True)


def praproses_m1(X_raw: np.ndarray, mu: float, sd: float) -> np.ndarray:
    """Praproses M1: kurangi rata-rata DC per jendela (float64) lalu standardisasi dari data latih."""
    X64 = np.asarray(X_raw, dtype=np.float64)
    if X64.ndim == 1:
        X64 = X64[None, None, :]
    elif X64.ndim == 2:
        X64 = X64[:, None, :] if X64.shape[0] != 1 else X64[None, :, :]
    X_ac = (X64 - X64.mean(axis=-1, keepdims=True)).astype(np.float32)
    return ((X_ac - np.float32(mu)) / np.float32(sd)).astype(np.float32)


def buat_sesi(path_onnx: Path, threads: int = 1) -> ort.InferenceSession:
    opsi = ort.SessionOptions()
    opsi.intra_op_num_threads = threads
    opsi.inter_op_num_threads = threads
    opsi.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path_onnx), sess_options=opsi, providers=["CPUExecutionProvider"])


def benchmark_satu_contoh(
    sesi: ort.InferenceSession,
    nama_in: str,
    nama_out: str,
    contoh_raw: np.ndarray,
    mu: float,
    sd: float,
    warmup: int = 30,
    ulang: int = 300,
) -> dict:
    """Ukur latensi inferensi satu contoh [1, 1, 200] di CPU (ms): ONNX saja dan end-to-end."""
    x_raw = np.ascontiguousarray(contoh_raw[:1], dtype=np.float32)
    x_std = np.ascontiguousarray(praproses_m1(x_raw, mu, sd), dtype=np.float32)

    for _ in range(warmup):
        sesi.run([nama_out], {nama_in: x_std})

    waktu_onnx = []
    for _ in range(ulang):
        t0 = time.perf_counter()
        sesi.run([nama_out], {nama_in: x_std})
        waktu_onnx.append((time.perf_counter() - t0) * 1000.0)

    waktu_e2e = []
    for _ in range(ulang):
        t0 = time.perf_counter()
        xs = np.ascontiguousarray(praproses_m1(x_raw, mu, sd), dtype=np.float32)
        logit = sesi.run([nama_out], {nama_in: xs})[0]
        _ = int(np.argmax(logit, axis=1)[0])
        waktu_e2e.append((time.perf_counter() - t0) * 1000.0)

    def ringkas_ms(arr: list[float]) -> dict:
        a = np.asarray(arr, dtype=np.float64)
        return {
            "median_ms": round(float(np.median(a)), 4),
            "mean_ms": round(float(np.mean(a)), 4),
            "p95_ms": round(float(np.percentile(a, 95)), 4),
            "min_ms": round(float(np.min(a)), 4),
        }

    return {
        "warmup": warmup,
        "ulang": ulang,
        "onnx_forward_only": ringkas_ms(waktu_onnx),
        "end_to_end_praproses_plus_onnx": ringkas_ms(waktu_e2e),
    }


def format_blok(satuan: int) -> str:
    return f"{satuan // 10}-{satuan % 10}"


def pilih_contoh_validasi(
    y_val: np.ndarray,
    pred_val: np.ndarray,
    prob_val: np.ndarray,
    satuan_val: np.ndarray,
    pompa_val: np.ndarray,
    kondisi_val: np.ndarray,
    kelas: list[str],
) -> list[dict]:
    """Pilih 5 contoh validasi representatif (3 kelas, mencakup kasus benar & salah, lintas daya pompa)."""
    dipilih: list[int] = []
    daya_terpakai: set[int] = set()

    def ambil(mask: np.ndarray, utamakan_daya_baru: bool = True) -> int | None:
        kandidat = [int(i) for i in np.where(mask)[0] if int(i) not in dipilih]
        if not kandidat:
            return None
        if utamakan_daya_baru:
            baru = [i for i in kandidat if int(pompa_val[i]) not in daya_terpakai]
            if baru:
                kandidat = baru
        # Ambil indeks tengah agar deterministik dan tidak ekstrem
        return kandidat[len(kandidat) // 2]

    aturan = [
        (y_val == 0) & (pred_val == 0),  # 1. selang lurus -> benar
        (y_val == 0) & (pred_val == 1),  # 2. selang lurus -> salah (tertekuk), pola kesalahan dominan
        (y_val == 1) & (pred_val == 1),  # 3. selang tertekuk 90° -> benar
        (y_val == 1) & (pred_val == 0),  # 4. selang tertekuk 90° -> salah (lurus)
        (y_val == 2) & (pred_val == 2),  # 5. ujung dinaikkan 30 cm -> benar (blok 2-3)
    ]
    for mask in aturan:
        idx = ambil(mask, utamakan_daya_baru=True)
        if idx is not None:
            dipilih.append(idx)
            daya_terpakai.add(int(pompa_val[idx]))

    # Pastikan selalu 5 contoh
    if len(dipilih) < 5:
        for i in range(len(y_val)):
            if i not in dipilih:
                dipilih.append(i)
            if len(dipilih) == 5:
                break

    hasil = []
    for no, idx in enumerate(dipilih, start=1):
        y_asli = int(y_val[idx])
        y_pred = int(pred_val[idx])
        p = prob_val[idx]
        hasil.append({
            "no": no,
            "indeks_val": idx,
            "kondisi": int(kondisi_val[idx]),
            "blok": format_blok(int(satuan_val[idx])),
            "daya_pompa_pwm": int(pompa_val[idx]),
            "label_asli": kelas[y_asli],
            "prediksi": kelas[y_pred],
            "keyakinan": round(float(p[y_pred]), 4),
            "probabilitas": {kelas[k]: round(float(p[k]), 4) for k in range(len(kelas))},
            "status": "Benar" if y_asli == y_pred else "Salah",
        })
    return hasil


def cetak_disclaimer(meta: dict) -> None:
    print("=" * 88)
    print("PERINGATAN / DISCLAIMER STATUS L3 (B-MIN LONGGAR)")
    print("-" * 88)
    print(meta["disclaimer_l3"])
    print("=" * 88)


def main() -> None:
    ap = argparse.ArgumentParser(description="Inferensi CPU ringan ONNX Runtime — Tim 24 (TL M1).")
    ap.add_argument("--model", type=Path, default=AKAR / "artifacts" / "tl_m1.onnx",
                    help="Path berkas model ONNX")
    ap.add_argument("--meta", type=Path, default=None,
                    help="Path metadata JSON (bawaan: <stem>_meta.json di folder yang sama)")
    ap.add_argument("--input", type=Path, default=None,
                    help="Opsional: berkas .npy berisi jendela bus_mV mentah [200] / [1, 200] / [N, 1, 200]")
    ap.add_argument("--threads", type=int, default=1, help="Jumlah thread CPU ONNX Runtime (bawaan: 1)")
    ap.add_argument("--ulang", type=int, default=300, help="Jumlah pengulangan benchmark latensi CPU")
    ap.add_argument("--simpan-json", type=Path, default=None,
                    help="Opsional: simpan hasil benchmark & contoh validasi ke berkas JSON")
    a = ap.parse_args()

    path_onnx = a.model if a.model.is_absolute() else (AKAR / a.model)
    path_meta = a.meta if a.meta else path_onnx.with_name(path_onnx.stem + "_meta.json")
    if not path_onnx.exists() or not path_meta.exists():
        raise FileNotFoundError(
            f"Artefak ONNX/metadata belum ditemukan ({path_onnx}, {path_meta}). "
            "Jalankan dulu: python ekspor_onnx.py"
        )

    meta = json.loads(path_meta.read_text(encoding="utf-8"))
    mu = float(meta["standar_mu"])
    sd = float(meta["standar_sd"])
    kelas = list(meta["kelas"])
    ukuran_bytes = path_onnx.stat().st_size
    ukuran_kb = round(ukuran_bytes / 1024.0, 2)

    cetak_disclaimer(meta)
    sesi = buat_sesi(path_onnx, threads=a.threads)
    nama_in = sesi.get_inputs()[0].name
    nama_out = sesi.get_outputs()[0].name

    # Mode 1: inferensi pada berkas .npy masukan pengguna
    if a.input is not None:
        X_in = np.load(a.input)
        X_std = np.ascontiguousarray(praproses_m1(X_in, mu, sd), dtype=np.float32)
        t0 = time.perf_counter()
        logit = sesi.run([nama_out], {nama_in: X_std})[0]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        prob = softmax(logit)
        pred = np.argmax(prob, axis=1)
        print(f"Berkas model : {path_onnx.name} ({ukuran_kb:.2f} KB) | Masukan: {a.input} ({X_std.shape})")
        print(f"Waktu batch  : {dt_ms:.3f} ms ({dt_ms / len(X_std):.3f} ms/contoh)")
        for i in range(len(pred)):
            p = prob[i]
            print(f"  [{i}] prediksi='{kelas[int(pred[i])]}' (yakin={p[int(pred[i])]:.4f})")
        return

    # Mode 2 (bawaan): benchmark CPU + 5 contoh dari data VALIDASI (bukan data uji, n_test = 0)
    sys.path.insert(0, str(AKAR))
    from src.protokol import data  # noqa: E402

    b = data.bagian()
    c = b["c"]
    m_val = b["val"]
    Xva_raw = c["X"][m_val]
    yva = c["y"][m_val].astype(np.int64)
    satuan_val = c["satuan"][m_val]
    pompa_val = c["pompa"][m_val]
    kondisi_val = c["kondisi"][m_val]

    Xva_std = np.ascontiguousarray(praproses_m1(Xva_raw, mu, sd), dtype=np.float32)
    logit_val = sesi.run([nama_out], {nama_in: Xva_std})[0]
    prob_val = softmax(logit_val)
    pred_val = np.argmax(prob_val, axis=1)

    mt = data.metrik_tim(yva, pred_val, logit=logit_val)
    val_acc = round(float((pred_val == yva).mean()), 6)
    bench = benchmark_satu_contoh(sesi, nama_in, nama_out, Xva_raw, mu, sd, warmup=30, ulang=a.ulang)
    contoh5 = pilih_contoh_validasi(yva, pred_val, prob_val, satuan_val, pompa_val, kondisi_val, kelas)

    cpu_nama = baca_cpu()
    print(f"\nModel ONNX      : {path_onnx.relative_to(AKAR)}")
    print(f"Ukuran berkas   : {ukuran_kb:.2f} KB ({ukuran_bytes} bytes)")
    print(f"Parameter       : {meta['parameter']:,} | Seed: {meta['seed']} | Mode: {meta['mode_sinyal']}")
    print(f"Perangkat CPU   : {cpu_nama} (threads={a.threads}, onnxruntime {ort.__version__})")
    print(
        f"Latensi 1 contoh: ONNX forward = {bench['onnx_forward_only']['median_ms']:.3f} ms "
        f"(p95 {bench['onnx_forward_only']['p95_ms']:.3f} ms) | "
        f"End-to-end (M1+ONNX) = {bench['end_to_end_praproses_plus_onnx']['median_ms']:.3f} ms "
        f"(p95 {bench['end_to_end_praproses_plus_onnx']['p95_ms']:.3f} ms)"
    )
    print(
        f"Validasi (n={len(yva)}, n_test=0): val_acc = {val_acc:.4f}, "
        f"val_macro_f1 = {mt['val_f1_makro']:.4f} | per kelas = {mt['val_f1_rinci']}"
    )

    print("\n5 Contoh Inferensi dari Data Validasi (ulangan 4 blok latih; BUKAN data uji):")
    print(f"{'No':>2} | {'Idx':>3} | {'Blok':<4} | {'PWM':>3} | {'Label Asli':<28} | {'Prediksi Model':<28} | {'Yakin':>6} | Status")
    print("-" * 98)
    for r in contoh5:
        print(
            f"{r['no']:>2} | {r['indeks_val']:>3} | {r['blok']:<4} | {r['daya_pompa_pwm']:>3} | "
            f"{r['label_asli']:<28} | {r['prediksi']:<28} | {r['keyakinan']:>6.4f} | {r['status']}"
        )

    ringkasan = {
        "model": meta["model"],
        "berkas_onnx": str(path_onnx.relative_to(AKAR)),
        "ukuran_bytes": int(ukuran_bytes),
        "ukuran_kb": ukuran_kb,
        "parameter": int(meta["parameter"]),
        "seed": int(meta["seed"]),
        "data_hash": meta["data_hash"],
        "cpu": cpu_nama,
        "threads": int(a.threads),
        "onnxruntime_versi": ort.__version__,
        "benchmark_cpu_satu_contoh": bench,
        "validasi": {
            "n_val": int(len(yva)),
            "n_test_dievaluasi": 0,
            "val_acc": val_acc,
            "val_macro_f1": mt["val_f1_makro"],
            "val_f1_rinci": mt["val_f1_rinci"],
        },
        "contoh_inferensi_validasi": contoh5,
        "status_kasus": "L3",
        "disclaimer_l3": meta["disclaimer_l3"],
    }
    if a.simpan_json is not None:
        out_json = a.simpan_json if a.simpan_json.is_absolute() else (Path.cwd() / a.simpan_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(ringkasan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        try:
            label_out = out_json.relative_to(AKAR)
        except ValueError:
            label_out = out_json
        print(f"\nRingkasan inferensi disimpan -> {label_out}")


if __name__ == "__main__":
    main()
