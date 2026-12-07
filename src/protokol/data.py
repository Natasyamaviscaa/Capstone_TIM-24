"""Pemuat data kasus Tim 24: Diagnosis beban pompa dari sinyal listrik saja."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from src.common import manifest, split

TUGAS = "klasifikasi"
FS_HZ = 200
DURASI_JENDELA_DETIK = 1.0
BUANG_AWAL_DETIK = 1.0

LABEL_MAP = {
    "selang lurus": 0,
    "selang_lurus": 0,
    "lurus": 0,
    "selang tertekuk 90 derajat": 1,
    "selang tertekuk 90°": 1,
    "selang_tertekuk_90": 1,
    "tekuk_90": 1,
    "ujung selang dinaikkan 30 cm": 2,
    "ujung_dinaikkan_30cm": 2,
    "naik_30cm": 2,
}


def _normalisasi_label(nilai: object) -> int:
    teks = str(nilai).strip().lower()
    if teks in LABEL_MAP:
        return LABEL_MAP[teks]
    if teks.isdigit():
        idx = int(teks)
        if idx in (0, 1, 2):
            return idx
    raise ValueError(f"Label beban_pompa tidak dikenali: {nilai!r}")


def _ekstrak_jendela_sesi(
    folder_sesi: Path,
    kanal_target: str = "pompa",
    fs: int = FS_HZ,
    durasi_jendela: float = DURASI_JENDELA_DETIK,
    buang_awal: float = BUANG_AWAL_DETIK,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mengekstrak jendela 1 detik dari kanal arus pompa per kondisi & ID blok."""
    jalur_daya = folder_sesi / "daya.csv"
    jalur_label = folder_sesi / "label.csv"
    if not jalur_daya.exists() or not jalur_label.exists():
        raise FileNotFoundError(
            f"Berkas daya.csv atau label.csv tidak ditemukan di {folder_sesi}"
        )

    df_daya = pd.read_csv(jalur_daya)
    df_label = pd.read_csv(jalur_label)

    if "kanal" not in df_daya.columns or "arus_mA" not in df_daya.columns:
        raise ValueError(
            f"Kolom daya.csv tidak sesuai harapan: {list(df_daya.columns)}"
        )

    df_pompa = df_daya[df_daya["kanal"].astype(str).str.strip().str.lower() == kanal_target].copy()
    if df_pompa.empty:
        kanal_ada = sorted(df_daya["kanal"].dropna().astype(str).unique().tolist())
        raise ValueError(
            f"Kanal '{kanal_target}' tidak ditemukan pada {jalur_daya}. "
            f"Kanal yang tersedia: {kanal_ada}."
        )

    df_pompa = df_pompa.sort_values("t_host").reset_index(drop=True)
    t_sinyal = df_pompa["t_host"].to_numpy(dtype=np.float64)
    i_sinyal = df_pompa["arus_mA"].to_numpy(dtype=np.float32)

    # ID blok unik gabungan blok + ulangan_blok jika tersedia
    if "blok" in df_label.columns and "ulangan_blok" in df_label.columns:
        blok_ids = (
            df_label["blok"].astype(str) + "_u" + df_label["ulangan_blok"].astype(str)
        )
    elif "blok" in df_label.columns:
        blok_ids = df_label["blok"].astype(str)
    else:
        raise ValueError("Kolom 'blok' tidak ditemukan pada label.csv")

    sampel_per_jendela = int(round(durasi_jendela * fs))
    X_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    g_list: list[np.ndarray] = []

    for idx_row, row in df_label.iterrows():
        t_mulai = float(row["t_mulai_host"]) + buang_awal
        t_selesai = float(row["t_selesai_host"])
        if t_selesai <= t_mulai:
            continue

        mask = (t_sinyal >= t_mulai) & (t_sinyal < t_selesai)
        potongan = i_sinyal[mask]
        if len(potongan) < sampel_per_jendela:
            continue

        # Resampling seragam 200 Hz pada rentang waktu [t_mulai, t_selesai)
        durasi_efektif = t_selesai - t_mulai
        n_jendela = int(durasi_efektif // durasi_jendela)
        if n_jendela <= 0:
            continue

        n_sampel_total = n_jendela * sampel_per_jendela
        grid_t = np.linspace(
            t_mulai,
            t_mulai + n_jendela * durasi_jendela,
            num=n_sampel_total,
            endpoint=False,
            dtype=np.float64,
        )
        sinyal_seragam = np.interp(grid_t, t_sinyal, i_sinyal).astype(np.float32)
        jendela = sinyal_seragam.reshape(n_jendela, sampel_per_jendela, 1)

        label_idx = _normalisasi_label(row["beban_pompa"])
        blok_val = str(blok_ids.iloc[idx_row])

        X_list.append(jendela)
        y_list.append(np.full(n_jendela, label_idx, dtype=np.int64))
        g_list.append(np.full(n_jendela, blok_val, dtype=object))

    if not X_list:
        raise ValueError(
            f"Tidak ada jendela valid yang terbentuk dari {folder_sesi} untuk kanal '{kanal_target}'."
        )

    return (
        np.concatenate(X_list, axis=0),
        np.concatenate(y_list, axis=0),
        np.concatenate(g_list, axis=0),
    )


def _split_berbasis_blok(
    X: np.ndarray,
    y: np.ndarray,
    blok: np.ndarray,
    porsi_uji: float = 1.0 / 6.0,
    porsi_val: float = 1.0 / 6.0,
    seed: int = split.SEED_SPLIT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Membagi data latih, validasi, dan uji berdasarkan ID blok tanpa kebocoran."""
    blok_unik = np.array(sorted(pd.unique(blok).tolist()), dtype=object)
    if len(blok_unik) < 3:
        raise ValueError(f"Minimal butuh 3 blok untuk split latih/val/uji, ditemukan: {blok_unik}")

    rng = np.random.default_rng(seed)
    urutan = rng.permutation(len(blok_unik))
    n_uji = max(1, int(round(len(blok_unik) * porsi_uji)))
    n_val = max(1, int(round(len(blok_unik) * porsi_val)))
    if n_uji + n_val >= len(blok_unik):
        n_uji = 1
        n_val = 1

    set_uji = set(blok_unik[urutan[:n_uji]].tolist())
    set_val = set(blok_unik[urutan[n_uji : n_uji + n_val]].tolist())
    set_latih = set(blok_unik[urutan[n_uji + n_val :]].tolist())

    assert set_latih.isdisjoint(set_val), "Kebocoran blok latih-validasi!"
    assert set_latih.isdisjoint(set_uji), "Kebocoran blok latih-uji!"
    assert set_val.isdisjoint(set_uji), "Kebocoran blok validasi-uji!"

    mask_latih = np.isin(blok, list(set_latih))
    mask_val = np.isin(blok, list(set_val))
    mask_uji = np.isin(blok, list(set_uji))

    X_tr, y_tr = X[mask_latih], y[mask_latih]
    X_va, y_va = X[mask_val], y[mask_val]
    X_te, y_te = X[mask_uji], y[mask_uji]

    # Normalisasi Z-score dihitung HANYA dari data latih
    mean_tr = float(np.mean(X_tr))
    std_tr = float(np.std(X_tr))
    if std_tr < 1e-8:
        std_tr = 1.0

    X_tr = (X_tr - mean_tr) / std_tr
    X_va = (X_va - mean_tr) / std_tr
    X_te = (X_te - mean_tr) / std_tr

    return X_tr, y_tr, X_va, y_va, X_te, y_te


def muat(folder_sesi: str | Path | None = None):
    """Memuat X_train, y_train, X_val, y_val, X_test, y_test."""
    if folder_sesi is not None:
        X, y, blok = _ekstrak_jendela_sesi(Path(folder_sesi))
        return _split_berbasis_blok(X, y, blok)

    m = manifest.baca()
    berkas = m.get("berkas", [])
    if not berkas:
        raise ValueError("MANIFEST.json tidak memiliki daftar 'berkas'.")

    pertama = manifest.AKAR / berkas[0]
    if pertama.is_dir():
        X, y, blok = _ekstrak_jendela_sesi(pertama)
        return _split_berbasis_blok(X, y, blok)
    if pertama.name == "daya.csv":
        X, y, blok = _ekstrak_jendela_sesi(pertama.parent)
        return _split_berbasis_blok(X, y, blok)

    raise NotImplementedError(
        f"Format berkas pada MANIFEST.json ({berkas}) belum didukung otomatis oleh muat(). "
        "Pastikan berkas sesi / daya.csv diarahkan dengan benar."
    )
