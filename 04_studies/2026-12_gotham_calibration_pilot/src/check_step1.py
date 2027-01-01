"""Checks for step 1. Exit code 1 on any failure."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import *
fails, info = [], {}
if FORBIDDEN & set(FEATURES): fails.append("forbidden feature present")
st = json.load(open(os.path.join(CHK, "step1_prepare.json")))
allkeys = []; tot = dict(rows=0, benign_phase=0, attack=0)
for d in sorted(st["dedup_dropped"]):
    z = np.load(os.path.join(PROC, d + ".npz"))
    n = len(z["y"]); p = st["prepare"].get(d) or {}
    if p and n != p["rows"] - p["unknown"] - st["dedup_dropped"][d]: fails.append(f"row count mismatch {d}")
    if not np.isfinite(z["X"]).all(): fails.append(f"non-finite {d}")
    if z["X"].shape[1] != len(FEATURES): fails.append(f"width {d}")
    inv = json.load(open(os.path.join(INV, "per_device", d + ".json")))
    exp_bp = sum(v for k, v in inv["hour_label"].items() if k.startswith("01-14 ") and k.endswith("|Benign") and k[6:8] in ("18", "19", "20"))
    got_bp = int(((z["y"] == 0) & z["benign_phase"]).sum())
    if st["dedup_dropped"][d] == 0 and got_bp != exp_bp: fails.append(f"benign-phase count {d}: {got_bp} vs {exp_bp}")
    allkeys.append(z["rowkey"]); tot["rows"] += n; tot["benign_phase"] += got_bp; tot["attack"] += int(z["y"].sum())
k = np.concatenate(allkeys)
if len(np.unique(k)) != len(k): fails.append("duplicate packets remain across files")
info.update(tot, dedup_dropped={d: v for d, v in st["dedup_dropped"].items() if v}, devices=len(st["dedup_dropped"]))
json.dump(dict(fails=fails, info=info), open(os.path.join(CHK, "step1_checks.json"), "w"), indent=1)
print("FAILS:", fails); print(info); sys.exit(1 if fails else 0)
