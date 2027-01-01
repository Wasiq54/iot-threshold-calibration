"""Step 2 gate. Exit code 1 on any failure.

Checks: counts match the dataset inventory; dtype float32; no NaN/inf; row order kept
(first, middle and last rows equal the CSV after float32 cast); feature names identical;
array hashes match the manifest; float32 cast error is small; environment recorded with a GPU.
"""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import CACHE, CKPT, DEVICES, INVENTORY, RAW, RUNS, sha256, write_json  # noqa: E402


def main():
    fails, out = [], {}
    man = json.loads((CACHE / "manifest.json").read_text())
    inv = json.loads(INVENTORY.read_text())
    inv_rows = {f["file"]: f["rows"] for f in inv["files"]}
    feats = pd.read_csv(RAW / "1.benign.csv", nrows=0).columns.tolist()
    if man["features"] != feats or len(feats) != 115:
        fails.append("feature names differ or count != 115")

    total, max_rel = 0, 0.0
    for d in DEVICES:
        m = man["devices"][str(d)]
        Xb = np.load(CACHE / f"dev{d}_benign.npy")
        Xa = np.load(CACHE / f"dev{d}_attack.npy")
        segs = json.loads((CACHE / f"dev{d}_attack_meta.json").read_text())
        if Xb.dtype != np.float32 or Xa.dtype != np.float32:
            fails.append(f"dev{d}: dtype")
        if not (np.isfinite(Xb).all() and np.isfinite(Xa).all()):
            fails.append(f"dev{d}: NaN/inf")
        if len(Xb) != inv_rows[f"{d}.benign.csv"]:
            fails.append(f"dev{d}: benign count")
        if sum(inv_rows[s["file"]] for s in segs) != len(Xa) or any(
                s["stop"] - s["start"] != inv_rows[s["file"]] for s in segs):
            fails.append(f"dev{d}: attack counts")
        if sha256(CACHE / f"dev{d}_benign.npy") != m["benign_sha256"] or \
                sha256(CACHE / f"dev{d}_attack.npy") != m["attack_sha256"]:
            fails.append(f"dev{d}: hash mismatch")
        # Row order and cast error: benign file and one attack file.
        b = pd.read_csv(RAW / f"{d}.benign.csv").to_numpy(np.float64)
        for i in (0, len(b) // 2, len(b) - 1):
            if not np.array_equal(Xb[i], b[i].astype(np.float32)):
                fails.append(f"dev{d}: benign row {i} order")
        rel = np.abs(Xb.astype(np.float64) - b) / np.maximum(np.abs(b), 1e-12)
        max_rel = max(max_rel, float(rel.max()))
        s0 = segs[0]
        a = pd.read_csv(RAW / s0["file"]).to_numpy(np.float32)
        if not np.array_equal(Xa[s0["start"]:s0["stop"]], a):
            fails.append(f"dev{d}: attack segment {s0['file']} order")
        total += len(Xb) + len(Xa)
        out[d] = {"benign": len(Xb), "attack": len(Xa), "attack_files": len(segs)}

    if total != inv["checks"]["total_rows"]:
        fails.append("total rows differ from inventory")
    if max_rel > 1e-6:
        fails.append(f"float32 cast error too large: {max_rel}")
    env = (RUNS / "environment.txt").read_text()
    if "cuda_available True" not in env:
        fails.append("GPU not available in environment record")

    res = {"per_device": out, "total_rows": total, "max_rel_cast_error": max_rel,
           "failures": fails, "passed": not fails}
    write_json(CKPT / "step2_check.json", res)
    print(json.dumps({k: res[k] for k in ("total_rows", "max_rel_cast_error", "failures", "passed")}))
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
