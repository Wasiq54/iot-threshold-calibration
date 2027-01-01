"""Shared paths and constants for the N-BaIoT calibration study (see ../protocol.md, v2 frozen)."""
import functools
import hashlib
import json
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
RAW = ROOT / "02_datasets" / "downloads" / "nbaiot" / "extracted"
CACHE = STUDY / "data" / "processed"
CKPT = STUDY / "checkpoints"
RESULTS = STUDY / "results"
RUNS = STUDY / "runs"
INVENTORY = ROOT / "02_datasets" / "inventory" / "nbaiot_out" / "inventory.json"

DEVICES = list(range(1, 10))
FAMILIES = ("gafgyt", "mirai")
RESERVE_FRAC = 0.30          # first 30% of test-device benign rows: arm T only
S2_TRAIN_FRAC = 0.70         # S2: first 70% train, last 30% calibration pool
TRAIN_CAP = 100_000
VAL_FRAC = 0.10
SEED_MODEL = 7
SEED_RECALL = 11
SEED_BOOT = 13
ALPHA = 0.01
N_CAL = 1000


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def load_benign(d, mmap=True):
    return np.load(CACHE / f"dev{d}_benign.npy", mmap_mode="r" if mmap else None)


def load_attack(d, mmap=True):
    X = np.load(CACHE / f"dev{d}_attack.npy", mmap_mode="r" if mmap else None)
    meta = json.loads((CACHE / f"dev{d}_attack_meta.json").read_text())
    return X, meta


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


# --- Amendment 01 (2026-12-14, Step 3b): feature sets and removed rows --------------------------
# Read lazily (S7 fix, 2026-12-15): step2_cache.py writes the manifest and imports this module, so the feature list is
# loaded on first use, not at import. Values are unchanged.
@functools.lru_cache(maxsize=None)
def _features():
    feats = json.loads((CACHE / "manifest.json").read_text())["features"]
    jit = [i for i, f in enumerate(feats) if f.startswith("HH_jit_")]
    return {"FEATURES": feats, "JIT_COLS": jit,
            "FEATURE_SETS": {"F115": list(range(len(feats))),                    # original N-BaIoT input
                             "F100": [i for i in range(len(feats)) if i not in jit]}}  # timestamp artefact removed


def __getattr__(name):  # PEP 562: FEATURES, JIT_COLS, FEATURE_SETS
    if name in ("FEATURES", "JIT_COLS", "FEATURE_SETS"):
        return _features()[name]
    raise AttributeError(f"module 'common' has no attribute {name!r}")


DROP_ROWS_FILE = STUDY / "configs" / "benign_drop_rows.json"


def load_benign_clean(d, fset="F100"):
    """Benign rows of device d in row order, minus Amendment-01 removed rows, restricted to a feature set."""
    X = np.asarray(load_benign(d))
    drop = json.loads(DROP_ROWS_FILE.read_text())["rows"][str(d)]
    keep = np.ones(len(X), bool)
    keep[drop] = False
    return np.ascontiguousarray(X[keep][:, _features()['FEATURE_SETS'][fset]])


def load_attack_fset(d, fset="F100"):
    X, meta = load_attack(d)
    return np.ascontiguousarray(np.asarray(X)[:, _features()['FEATURE_SETS'][fset]]), meta
