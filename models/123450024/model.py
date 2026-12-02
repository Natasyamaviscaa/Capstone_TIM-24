"""Jalur Transfer Learning (TL) untuk diagnosis beban pompa dari sinyal listrik 1-D.

Ide: sebuah **backbone 1-D** (tumpukan blok konvolusi residual, dilatih mandiri / *self-supervised* di
domain sinyal 1-D sintetis yang beragam: beberapa frekuensi + derau + tren lambat) menjadi **model
pralatih**. Backbone itu lalu **diadaptasi** ke data meja: seluruh bobot di-*fine-tune* dengan laju
belajar kecil, dan hanya kepala klasifikasi yang baru.

- Masukan model: ``[B, 1, 200]`` (arus/tegangan 1 kanal, 200 Hz, jendela 1 s).
- Keluaran model: ``[B, n_kelas]`` logit → ``n_kelas = 3`` (selang lurus / tertekuk 90° / ujung dinaikkan).

Fungsi ``jalankan`` mengikuti kontrak jalur lain: melatih pada (Xtr, ytr), memilih epoch pada (Xva, yva),
mengembalikan (model, info) dan mencatat rincian pra-latih untuk ``tambahan.json``.
"""
from __future__ import annotations

import numpy as np

HIPER = {"epoch": 20, "lr": 1e-3, "lr_adaptasi": 3e-4, "batch": 64, "wd": 1e-3,
         "kanal": 32, "lapis": 3, "dropout": 0.1,
         "pralatih_epoch": 6, "pralatih_n": 2000, "pralatih_lr": 1e-3}
PRA_LATIH_BAWAAN = "models/tl/pralatih_backbone.pt"


# --------------------------------------------------------------------------------------------------
# Arsitektur backbone 1-D (dipakai untuk pra-latih maupun adaptasi)
# --------------------------------------------------------------------------------------------------
def buat_backbone(n_kanal_masuk: int = 1, kanal: int = 32, lapis: int = 3, dropout: float = 0.1):
    import torch
    import torch.nn as nn

    class Blok(nn.Module):
        def __init__(self, c_in, c_out, stride):
            super().__init__()
            self.c1 = nn.Conv1d(c_in, c_out, 5, stride=stride, padding=2, bias=False)
            self.b1 = nn.BatchNorm1d(c_out)
            self.c2 = nn.Conv1d(c_out, c_out, 5, stride=1, padding=2, bias=False)
            self.b2 = nn.BatchNorm1d(c_out)
            self.act = nn.ReLU(inplace=True)
            self.drop = nn.Dropout(dropout)
            self.pendek = None
            if stride != 1 or c_in != c_out:
                self.pendek = nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False),
                                            nn.BatchNorm1d(c_out))

        def forward(self, x):
            y = self.act(self.b1(self.c1(x)))
            y = self.drop(self.b2(self.c2(y)))
            s = x if self.pendek is None else self.pendek(x)
            return self.act(y + s)

    class Backbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.masuk = nn.Sequential(nn.Conv1d(n_kanal_masuk, kanal, 7, stride=1, padding=3, bias=False),
                                       nn.BatchNorm1d(kanal), nn.ReLU(inplace=True))
            self.blok = nn.Sequential(*[Blok(kanal, kanal, 2 if i == 0 else 2) for i in range(lapis)])
            self.keluar = kanal

        def forward(self, x):                      # x [B, 1, 200]
            return self.blok(self.masuk(x))        # [B, kanal, T']

    return Backbone()


def buat_kepala(kanal: int, n_kelas: int):
    import torch.nn as nn

    class Kepala(nn.Module):
        def __init__(self):
            super().__init__()
            self.pool = nn.AdaptiveAvgPool1d(1)
            self.fc = nn.Linear(kanal, n_kelas)

        def forward(self, z):
            return self.fc(self.pool(z).flatten(1))

    return Kepala()


def buat(n_kelas: int, n_kanal: int = 1):
    import torch.nn as nn

    h = HIPER
    bb = buat_backbone(n_kanal, h["kanal"], h["lapis"], h["dropout"])
    kp = buat_kepala(bb.keluar, n_kelas)

    class TL(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = bb
            self.kepala = kp

        def forward(self, x):
            return self.kepala(self.backbone(x))

    return TL()


# --------------------------------------------------------------------------------------------------
# Pra-latih mandiri (self-supervised) di domain sinyal 1-D sintetis
# --------------------------------------------------------------------------------------------------
def _sinyal_sintetis(n: int, panjang: int, seed: int) -> np.ndarray:
    """Sinyal 1-D beragam: beberapa nada + derau + tren lambat + riak PWM. [n, 1, panjang]."""
    rng = np.random.default_rng(seed)
    t = np.arange(panjang) / 200.0
    x = np.zeros((n, 1, panjang), np.float32)
    for i in range(n):
        f1 = rng.uniform(2, 90)
        f2 = rng.uniform(2, 90)
        amp = rng.uniform(0.2, 1.5)
        fase = rng.uniform(0, 2 * np.pi)
        tren = rng.uniform(-1, 1) * t / t[-1]
        pwm = rng.uniform(0, 1) * np.sin(2 * np.pi * 74.5 * t + fase)
        derau = rng.normal(0, rng.uniform(0.05, 0.3), panjang)
        x[i, 0] = amp * np.sin(2 * np.pi * f1 * t + fase) + 0.6 * np.sin(2 * np.pi * f2 * t) + tren + 0.5 * pwm + derau
    return x


def pralatih(seed: int, cetak: str = "") -> dict:
    """Latih backbone mandiri sebagai autoencoder (mampatkan & rekonstruksi sinyal 1-D sintetis)."""
    import torch
    import torch.nn as nn

    h = HIPER
    torch.manual_seed(seed)
    X = torch.from_numpy(_sinyal_sintetis(h["pralatih_n"], 200, seed))
    backbone = buat_backbone(1, h["kanal"], h["lapis"], h["dropout"])
    # dekoder untuk rekonstruksi (hanya dipakai saat pra-latih)
    dek = nn.Sequential(nn.ConvTranspose1d(h["kanal"], h["kanal"], 4, stride=2, padding=1),
                        nn.ReLU(inplace=True),
                        nn.ConvTranspose1d(h["kanal"], h["kanal"], 4, stride=2, padding=1),
                        nn.ReLU(inplace=True),
                        nn.ConvTranspose1d(h["kanal"], 1, 4, stride=2, padding=1))
    opt = torch.optim.AdamW(list(backbone.parameters()) + list(dek.parameters()), lr=h["pralatih_lr"], weight_decay=1e-4)
    lossf = nn.MSELoss()
    g = torch.Generator().manual_seed(seed)
    riwayat = []
    backbone.train(); dek.train()
    for e in range(1, h["pralatih_epoch"] + 1):
        urut = torch.randperm(len(X), generator=g)
        total = 0.0
        for i in range(0, len(X), 128):
            j = urut[i:i + 128]
            opt.zero_grad()
            z = backbone(X[j])
            xr = dek(z)
            xr = xr[..., :X.shape[-1]]                       # samakan panjang (padding konv transpos)
            if xr.shape[-1] != X.shape[-1]:
                xr = torch.nn.functional.interpolate(xr, size=X.shape[-1])
            loss = lossf(xr, X[j])
            loss.backward(); opt.step()
            total += loss.item() * len(j)
        mse = total / len(X)
        riwayat.append({"epoch": e, "rekon_mse": round(mse, 5)})
        if cetak:
            print(f"[{cetak}] pra-latih epoch {e:2d} rekon_mse {mse:.5f}", flush=True)
    return {"backbone_state": {k: v.clone() for k, v in backbone.state_dict().items()}, "riwayat": riwayat}


# --------------------------------------------------------------------------------------------------
# Kontrak jalur: jalankan(...) dipanggil run.py
# --------------------------------------------------------------------------------------------------
def jalankan(Xtr, ytr, Xva, yva, Xte, *, seed, latih, cetak="", keluaran=None, kodek=None):
    import torch

    h = HIPER
    n_kelas = keluaran or int(np.max(ytr)) + 1
    model = buat(n_kelas, n_kanal=Xtr.shape[1])

    # 1) pra-latih backbone mandiri (atau muat checkpoint bila ada)
    from pathlib import Path
    ckpt = Path(__file__).with_name("pralatih_backbone.pt")
    info_pra = {}
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu")
        model.backbone.load_state_dict(state["backbone"])
        info_pra = {"sumber": "checkpoint", "riwayat": state.get("riwayat", [])}
    else:
        hasil = pralatih(seed, cetak=cetak)
        model.backbone.load_state_dict(hasil["backbone_state"])
        info_pra = {"sumber": "pra-latih-inline", "riwayat": hasil["riwayat"]}
        torch.save({"backbone": hasil["backbone_state"], "riwayat": hasil["riwayat"]}, ckpt)
        info_pra["checkpoint"] = str(ckpt.relative_to(Path(__file__).resolve().parents[2]))

    # 2) adaptasi ke data meja: fine-tune seluruh model dengan lr kecil, pilih epoch di validasi
    hasil_latih = latih.latih(model, Xtr, ytr, Xva, yva, seed=seed, epoch=h["epoch"], lr=h["lr_adaptasi"],
                              batch=h["batch"], wd=h["wd"], cetak=cetak, kodek=kodek)
    info = {"pra_latih": info_pra, **hasil_latih}
    return model, info
