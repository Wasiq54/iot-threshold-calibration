"""Benign-only detectors used in Steps 3-6 (protocol v2, section 3).

AE: 115-86-58-38-29-38-58-86-115, tanh hidden, linear output, MSE, Adam 1e-3, batch 1024,
<=30 epochs, early stopping patience 3 on validation rows (last 10% in row order of each
training device's training rows), cap 100,000 rows per device (evenly spaced in row order).
Scaler: z-score from training rows only (std floor 1e-6). Score: per-row MSE.
IF: IsolationForest(200 trees, max_samples 256, seed 7); score = -score_samples.
"""
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from common import SEED_MODEL, TRAIN_CAP, VAL_FRAC  # noqa: E402

DIMS = [115, 86, 58, 38, 29]


def cap_rows(X, cap=TRAIN_CAP):
    """Evenly spaced subsample in row order (keeps time order)."""
    if len(X) <= cap:
        return np.asarray(X)
    idx = np.unique(np.linspace(0, len(X) - 1, cap).round().astype(np.int64))
    return np.asarray(X[idx])


def split_blocks(blocks):
    """Cap each device block, then take its last VAL_FRAC rows as validation."""
    tr, va = [], []
    for B in blocks:
        B = cap_rows(B)
        cut = len(B) - max(1, int(round(VAL_FRAC * len(B))))
        tr.append(B[:cut])
        va.append(B[cut:])
    return np.concatenate(tr), np.concatenate(va)


class Scaler:
    def __init__(self, X):
        X64 = np.asarray(X, dtype=np.float64)
        self.mu = X64.mean(0)
        self.sd = np.maximum(X64.std(0), 1e-6)

    def __call__(self, X):
        return ((np.asarray(X, dtype=np.float64) - self.mu) / self.sd).astype(np.float32)


def dims_for(n_in):
    """Meidan et al. layer ratios (75%, 50%, 33%, 25% of the input). dims_for(115) == DIMS."""
    return [n_in] + [int(round(r * n_in)) for r in (0.75, 0.50, 0.33, 0.25)]


class AE(nn.Module):
    def __init__(self, n_in=115):
        super().__init__()
        enc, dec = [], []
        DIMS = dims_for(n_in)
        for a, b in zip(DIMS[:-1], DIMS[1:]):
            enc += [nn.Linear(a, b), nn.Tanh()]
        rev = DIMS[::-1]
        for i, (a, b) in enumerate(zip(rev[:-1], rev[1:])):
            dec += [nn.Linear(a, b)] + ([nn.Tanh()] if i < len(rev) - 2 else [])
        self.net = nn.Sequential(*enc, *dec)

    def forward(self, x):
        return self.net(x)


def _seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def train_ae(train_blocks, seed=SEED_MODEL, max_epochs=30, patience=3, batch=1024, device="cuda"):
    _seed(seed)
    Xtr, Xva = split_blocks(train_blocks)
    sc = Scaler(Xtr)
    tr = torch.from_numpy(sc(Xtr)).to(device)
    va = torch.from_numpy(sc(Xva)).to(device)
    model = AE(Xtr.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    g = torch.Generator(device="cpu").manual_seed(seed)
    best, best_state, bad, hist = np.inf, None, 0, []
    t0 = time.time()
    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(len(tr), generator=g).to(device)
        for i in range(0, len(tr), batch):
            xb = tr[perm[i:i + batch]]
            loss = ((model(xb) - xb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(((model(va) - va) ** 2).mean().item())
        hist.append(vl)
        if vl < best - 1e-9:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    log = {"train_rows": int(len(Xtr)), "val_rows": int(len(Xva)), "epochs": len(hist),
           "best_val_mse": best, "val_hist": hist, "seconds": round(time.time() - t0, 1),
           "finite_val": bool(np.isfinite(best))}
    return model, sc, log


@torch.no_grad()
def score_ae(model, sc, X, batch=65536, device="cuda"):
    out = np.empty(len(X), dtype=np.float64)
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(sc(X[i:i + batch])).to(device)
        out[i:i + batch] = ((model(xb) - xb) ** 2).mean(1).double().cpu().numpy()
    return out


def train_if(train_blocks, seed=SEED_MODEL):
    from sklearn.ensemble import IsolationForest
    Xtr, _ = split_blocks(train_blocks)
    sc = Scaler(Xtr)
    m = IsolationForest(n_estimators=200, max_samples=256, random_state=seed, n_jobs=16).fit(sc(Xtr))
    return m, sc


def score_if(m, sc, X, batch=200000):
    return np.concatenate([-m.score_samples(sc(X[i:i + batch])) for i in range(0, len(X), batch)])
