from __future__ import annotations

import argparse
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402

NIM = Path(__file__).resolve().parent.name
JALUR = "rnn"
OUT = AKAR / "results" / NIM
MODEL_DIR = AKAR / "models" / NIM

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--perangkat", default="cpu laptop")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    t0 = time.time()

    try:
        X_train, y_train, X_val, y_val, X_test, y_test = data.muat()
    except (NotImplementedError, ValueError) as exc:
        raise SystemExit(
            f"[Kartu #14 - NIM {NIM}] Pelatihan RNN ditahan pada data sesi saat ini: {exc}"
        )

    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    X_tr = np.asarray(X_train, dtype=np.float32)
    y_tr = np.asarray(y_train, dtype=np.int64).reshape(-1)
    X_va = np.asarray(X_val, dtype=np.float32)
    if X_tr.ndim == 2:
        X_tr = X_tr[:, :, None]
    if X_va.ndim == 2:
        X_va = X_va[:, :, None]

    mean_tr = X_tr.mean(axis=(0, 1), keepdims=True)
    std_tr = X_tr.std(axis=(0, 1), keepdims=True)
    std_tr[std_tr < 1e-8] = 1.0
    X_tr_norm = (X_tr - mean_tr) / std_tr
    X_va_norm = (X_va - mean_tr) / std_tr

    num_classes = int(max(np.max(y_tr), np.max(np.asarray(y_val)))) + 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class GRUModel(nn.Module):
        def __init__(self, in_dim: int, hid_dim: int, out_dim: int):
            super().__init__()
            self.gru = nn.GRU(in_dim, hid_dim, batch_first=True)
            self.drop = nn.Dropout(0.2)
            self.fc = nn.Linear(hid_dim, out_dim)

        def forward(self, x):
            _, h = self.gru(x)
            return self.fc(self.drop(h[-1]))

    model = GRUModel(X_tr_norm.shape[2], 64, num_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(torch.tensor(X_tr_norm), torch.tensor(y_tr)), batch_size=64, shuffle=True)

    for _ in range(25):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred_val = model(torch.tensor(X_va_norm).to(device)).argmax(dim=1).cpu().numpy()
        pred_test = None
        if args.final and X_test is not None:
            X_te = np.asarray(X_test, dtype=np.float32)
            if X_te.ndim == 2:
                X_te = X_te[:, :, None]
            X_te_norm = (X_te - mean_tr) / std_tr
            pred_test = model(torch.tensor(X_te_norm).to(device)).argmax(dim=1).cpu().numpy()

    durasi = round(time.time() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "pred_val.npy", pred_val)
    perintah = [
        sys.executable, "-m", "src.common.evaluate",
        "--nim", NIM, "--model", JALUR, "--seed", str(args.seed),
        "--pred-val", str(OUT / "pred_val.npy"),
        "--durasi", str(durasi), "--perangkat", args.perangkat,
    ]
    if pred_test is not None:
        np.save(OUT / "pred_test.npy", pred_test)
        perintah += ["--pred-test", str(OUT / "pred_test.npy")]
    subprocess.run(perintah, check=True, cwd=AKAR)

if __name__ == "__main__":
    main()
