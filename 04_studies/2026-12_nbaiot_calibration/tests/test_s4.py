"""Known-answer unit tests for Step 4 tools (written before any fold model is trained).

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/tests/test_s4.py   (exit 0 = all pass)
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import folds as F  # noqa: E402
from ae import AE, Scaler, score_ae, split_blocks, train_ae  # noqa: E402
from common import DEVICES, DROP_ROWS_FILE, FEATURE_SETS, load_benign, load_benign_clean  # noqa: E402

FAILS = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        FAILS.append(name)


# roles
check("roles_ok valid split", F.roles_ok(1, (2, 3, 4, 5), (6, 7, 8, 9)))
check("roles_ok rejects test device in train", not F.roles_ok(1, (1, 3, 4, 5), (2, 6, 7, 8)))
check("roles_ok rejects overlap", not F.roles_ok(1, (2, 3, 4, 5), (5, 6, 7, 8)))
check("roles_ok rejects missing device", not F.roles_ok(1, (2, 3, 4, 5), (6, 7, 8)))

# folds and unique training sets
toy = {"1": [{"train": [2, 3, 4, 5], "calib": [6, 7, 8, 9]}, {"train": [2, 3, 4, 6], "calib": [5, 7, 8, 9]}],
       "9": [{"train": [2, 3, 4, 5], "calib": [1, 6, 7, 8]}]}
fl = F.s1_folds(toy)
check("s1_folds lists 3 folds", len(fl) == 3 and fl[0] == (1, 0, (2, 3, 4, 5), (6, 7, 8, 9)))
check("unique_train_sets dedups shared training set", F.unique_train_sets(toy) == [(2, 3, 4, 5), (2, 3, 4, 6)])
check("model_id", F.model_id((2, 3, 4, 5)) == "T2345")

# benign role ranges (Step 1 definitions)
r = F.benign_roles(49548)
check("benign_roles: reserve/eval/s2 cuts", r["reserve"] == (0, 14864) and r["eval"] == (14864, 49548)
      and r["s2_train"] == (0, 34683) and r["s2_pool"] == (34683, 49548))

# recall index
meta = [{"family": "gafgyt", "attack": "a", "start": 0, "stop": 10},
        {"family": "gafgyt", "attack": "b", "start": 10, "stop": 110},
        {"family": "mirai", "attack": "c", "start": 110, "stop": 115}]
ri = F.recall_index(meta, d=1, cap=30)
g = ri["gafgyt"]
check("recall_index: equal share per type (15 each, capped by size)", len(g) == 25 and (g < 10).sum() == 10 and ((g >= 10) & (g < 110)).sum() == 15)
check("recall_index: within family ranges, no duplicates", len(set(g.tolist())) == len(g) and set(ri["mirai"].tolist()) == set(range(110, 115)))
check("recall_index deterministic", all(np.array_equal(ri[k], F.recall_index(meta, d=1, cap=30)[k]) for k in ri))

# cleaned loader and feature sets on real data (Amendment 01)
drop = json.loads(DROP_ROWS_FILE.read_text())["n_dropped"]
Xc = load_benign_clean(2, "F100")
check("load_benign_clean drops rows and keeps 100 features", Xc.shape == (13113 - drop["2"], 100))
raw = np.asarray(load_benign(2))
keep = np.setdiff1d(np.arange(len(raw)), json.loads(DROP_ROWS_FILE.read_text())["rows"]["2"])
check("load_benign_clean keeps row order and the right columns", np.array_equal(Xc, raw[keep][:, FEATURE_SETS["F100"]]))
check("F100 excludes every HH_jit column", len(FEATURE_SETS["F100"]) == 100)

# AE adapts to input size; training deterministic on CPU; scores per row
rng = np.random.default_rng(0)
blocks = [rng.normal(size=(1500, 100)).astype(np.float32), rng.normal(size=(800, 100)).astype(np.float32)]
m1, s1, l1 = train_ae(blocks, max_epochs=3, patience=10, batch=256, device="cpu")
m2, s2, l2 = train_ae(blocks, max_epochs=3, patience=10, batch=256, device="cpu")
check("AE input layer = 100 features", m1.net[0].in_features == 100 and m1.net[-1].out_features == 100)
check("train_ae deterministic (same seed -> same val history)", l1["val_hist"] == l2["val_hist"])
sc = score_ae(m1, s1, blocks[0][:50], device="cpu")
check("score_ae: one finite score per row", sc.shape == (50,) and np.isfinite(sc).all())
tr, _ = split_blocks(blocks)
check("scaler fitted on training-part rows only", np.allclose(s1.mu, tr.astype(np.float64).mean(0)))
check("train/val rows logged", l1["train_rows"] == len(tr) and l1["val_rows"] == 150 + 80)

print(f"{len(FAILS)} failures")
sys.exit(1 if FAILS else 0)
