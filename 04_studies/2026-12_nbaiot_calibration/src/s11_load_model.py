"""Amendment 10: example of how to load one saved autoencoder and score rows (runs on a CPU, no training).

Usage: python -I s11_load_model.py <weights.npz> [rows.npy]
rows.npy: rows x 100 features (feature set F100, order of configs/amendment_01.json); without it, a shape test runs on zeros.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ae import AE, score_ae  # noqa: E402


class SavedScaler:
    def __init__(self, mu, sd):
        self.mu, self.sd = mu, sd

    def __call__(self, X):
        return ((np.asarray(X, dtype=np.float64) - self.mu) / self.sd).astype(np.float32)


def load(path):
    z = np.load(path)
    model = AE(len(z["scaler_mu"]))
    model.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files if not k.startswith("scaler_")})
    return model.eval(), SavedScaler(z["scaler_mu"], z["scaler_sd"])


if __name__ == "__main__":
    m, sc = load(sys.argv[1])
    X = np.load(sys.argv[2]) if len(sys.argv) > 2 else np.zeros((3, len(sc.mu)))
    s = score_ae(m, sc, X, device="cpu")
    print("rows:", len(s), "| anomaly score (mean squared error), first rows:", s[:5])
