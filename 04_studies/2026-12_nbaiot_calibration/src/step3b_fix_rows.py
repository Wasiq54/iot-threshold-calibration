"""Amendment 01, fix for audit item D1: list benign rows to remove from all roles.

A benign row is removed if its float32 feature vector (under F115 or F100) occurs in another
device's benign rows. Writes configs/benign_drop_rows.json (row positions in cache order).
Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/src/step3b_fix_rows.py
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_lib as A  # noqa: E402
from common import DEVICES, DROP_ROWS_FILE, FEATURE_SETS, load_benign, write_json  # noqa: E402


def main():
    B = {d: np.asarray(load_benign(d)) for d in DEVICES}
    drop, per_set = {d: set() for d in DEVICES}, {}
    for name, cols in FEATURE_SETS.items():
        rows = {d: A._rows(B[d][:, cols]) for d in DEVICES}
        cnt = Counter()
        for d in DEVICES:
            cnt.update(set(rows[d]))
        shared = {x for x, c in cnt.items() if c > 1}
        per_set[name] = {"shared_unique_values": len(shared),
                         "rows": {d: sum(x in shared for x in rows[d]) for d in DEVICES}}
        for d in DEVICES:
            drop[d] |= {i for i, x in enumerate(rows[d]) if x in shared}
    out = {"rule": "drop benign rows whose float32 vector (F115 or F100) occurs in another device's benign rows",
           "per_feature_set": per_set, "n_dropped": {d: len(drop[d]) for d in DEVICES},
           "rows": {d: sorted(drop[d]) for d in DEVICES}}
    write_json(DROP_ROWS_FILE, out)
    print({k: v for k, v in out.items() if k != "rows"})


if __name__ == "__main__":
    main()
