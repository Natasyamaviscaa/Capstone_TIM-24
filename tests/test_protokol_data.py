from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.common import manifest
from src.protokol import data


def _buat_sesi_pompa(tmp_path: Path, n_blok: int = 6) -> Path:
    sesi = tmp_path / "sesi_uji"
    sesi.mkdir(parents=True, exist_ok=True)
    fs = data.FS_HZ
    baris_daya = []
    baris_label = []
    t_cursor = 0.0
    kondisi_list = ["selang_lurus", "tekuk_90", "naik_30cm"]
    for b in range(1, n_blok + 1):
        for idx_k, kond in enumerate(kondisi_list):
            dur = 3.2
            t_mulai = t_cursor
            t_selesai = t_mulai + dur
            n_samp = int(round(dur * fs))
            t_grid = np.linspace(t_mulai, t_selesai, n_samp, endpoint=False)
            arus = 100.0 + 10.0 * b + 5.0 * idx_k + np.sin(2 * np.pi * 5.0 * t_grid)
            for th, i_val in zip(t_grid, arus):
                baris_daya.append({"t_host": float(th), "kanal": "pompa", "arus_mA": float(i_val)})
            baris_label.append({
                "blok": f"B{b}",
                "ulangan_blok": 1,
                "beban_pompa": kond,
                "t_mulai_host": t_mulai,
                "t_selesai_host": t_selesai,
            })
            t_cursor = t_selesai + 0.5
    pd.DataFrame(baris_daya).to_csv(sesi / "daya.csv", index=False)
    pd.DataFrame(baris_label).to_csv(sesi / "label.csv", index=False)
    return sesi


def test_ekstrak_jendela_menolak_kanal_bukan_pompa(tmp_path: Path) -> None:
    sesi = tmp_path / "sesi_kipas"
    sesi.mkdir()
    pd.DataFrame([{"t_host": 0.0, "kanal": "kipas", "arus_mA": 12.0}]).to_csv(sesi / "daya.csv", index=False)
    pd.DataFrame([{"blok": "B1", "beban_pompa": "lurus", "t_mulai_host": 0.0, "t_selesai_host": 3.0}]).to_csv(
        sesi / "label.csv", index=False
    )
    with pytest.raises(ValueError, match="pompa"):
        data._ekstrak_jendela_sesi(sesi)


def test_pemotong_dan_split_blok_tanpa_kebocoran(tmp_path: Path) -> None:
    sesi = _buat_sesi_pompa(tmp_path, n_blok=6)
    X, y, blok = data._ekstrak_jendela_sesi(sesi)
    assert X.ndim == 3 and X.shape[1:] == (data.FS_HZ, 1)
    assert len(X) == len(y) == len(blok)
    assert set(np.unique(y).tolist()).issubset({0, 1, 2})

    X_tr, y_tr, X_va, y_va, X_te, y_te = data._split_berbasis_blok(X, y, blok)
    assert len(X_tr) > 0 and len(X_va) > 0 and len(X_te) > 0
    assert len(X_tr) == len(y_tr)
    assert len(X_va) == len(y_va)
    assert len(X_te) == len(y_te)

    set_tr = {tuple(x.ravel().tolist()) for x in X_tr}
    set_va = {tuple(x.ravel().tolist()) for x in X_va}
    set_te = {tuple(x.ravel().tolist()) for x in X_te}
    assert set_tr.isdisjoint(set_va)
    assert set_tr.isdisjoint(set_te)
    assert set_va.isdisjoint(set_te)


def test_manifest_data_hash_konsisten(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sesi = _buat_sesi_pompa(tmp_path, n_blok=3)
    m_file = tmp_path / "MANIFEST.json"
    m_file.write_text(
        '{"sumber": "sesi-uji", "berkas": ["daya.csv", "label.csv"], "catatan": "uji"}',
        encoding="utf-8",
    )
    monkeypatch.setattr(manifest, "AKAR", sesi)
    monkeypatch.setattr(manifest, "MANIFEST", m_file)

    h1 = manifest.data_hash()
    h2 = manifest.data_hash()
    expected = hashlib.sha256(
        b"daya.csv" + (sesi / "daya.csv").read_bytes() + b"label.csv" + (sesi / "label.csv").read_bytes()
    ).hexdigest()[:32]
    assert isinstance(h1, str) and len(h1) == 32
    assert h1 == h2 == expected
