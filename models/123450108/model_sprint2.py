"""Variasi Transformer untuk eksperimen Sprint 2.

model.py tetap menjadi baseline asli Sprint 1.
Eksperimen Sprint 2:
- baseline: patch 20, encoder 2 layer
- patch10: patch 10, encoder 2 layer
- layer1: patch 20, encoder 1 layer
"""
from __future__ import annotations

HIPER_DASAR = {
    "epoch": 30,
    "lr": 1e-3,
    "batch": 64,
    "wd": 1e-2,
    "d": 64,
    "lapis": 2,
    "kepala": 4,
    "ffn": 128,
    "dropout": 0.1,
    "tambalan": 20,
    "maks_token": 256,
}

VARIASI = {
    "baseline": {},
    "patch10": {"tambalan": 10},
    "layer1": {"lapis": 1},
}


def konfigurasi(nama="baseline"):
    if nama not in VARIASI:
        raise ValueError(
            f"Variasi '{nama}' tidak dikenal. Pilih: {list(VARIASI)}"
        )
    h = HIPER_DASAR.copy()
    h.update(VARIASI[nama])
    return h


def buat(n_kelas: int, n_kanal: int, variasi="baseline"):
    import torch
    import torch.nn as nn

    h = konfigurasi(variasi)

    class Trf(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Conv1d(
                n_kanal,
                h["d"],
                kernel_size=h["tambalan"],
                stride=h["tambalan"],
            )
            self.cls = nn.Parameter(torch.zeros(1, 1, h["d"]))
            self.pos = nn.Parameter(
                torch.zeros(1, h["maks_token"] + 1, h["d"])
            )
            nn.init.trunc_normal_(self.pos, std=0.02)

            lapis = nn.TransformerEncoderLayer(
                d_model=h["d"],
                nhead=h["kepala"],
                dim_feedforward=h["ffn"],
                dropout=h["dropout"],
                batch_first=True,
                norm_first=True,
            )
            self.enc = nn.TransformerEncoder(
                lapis,
                h["lapis"],
                enable_nested_tensor=False,
            )
            self.norm = nn.LayerNorm(h["d"])
            self.kepala = nn.Linear(h["d"], n_kelas)

        def forward(self, x):
            x = self.proj(x).transpose(1, 2)
            x = torch.cat(
                [self.cls.expand(len(x), -1, -1), x],
                dim=1,
            )
            x = x + self.pos[:, :x.shape[1]]
            x = self.enc(x)
            return self.kepala(self.norm(x[:, 0]))

    return Trf()


def jalankan(
    Xtr, ytr, Xva, yva, Xte, *,
    seed, latih, cetak="", keluaran=None, kodek=None,
    variasi="baseline",
):
    h = konfigurasi(variasi)
    model = buat(
        keluaran or int(ytr.max()) + 1,
        Xtr.shape[1],
        variasi,
    )

    info = latih.latih(
        model,
        Xtr, ytr,
        Xva, yva,
        seed=seed,
        epoch=h["epoch"],
        lr=h["lr"],
        batch=h["batch"],
        wd=h["wd"],
        cetak=cetak,
        kodek=kodek,
    )

    info["variasi"] = variasi
    info["hiperparameter"] = h
    return model, info
