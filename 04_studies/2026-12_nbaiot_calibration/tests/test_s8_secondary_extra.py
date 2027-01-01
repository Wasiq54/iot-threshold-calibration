"""Extra tests for src/s8_secondary.py (amendment 08), added after S8 review round 3 found the first tests weak.
The first test file (tests/test_s8_secondary.py) is frozen and is not changed. These tests check:
- median vs mean (a toy where they differ), and ties (a zero difference is not "lower");
- the primary-setting filters (9 N-BaIoT / 25 UNSW devices, B = 500 eligible draws per device and arm);
- an independent re-implementation of E_d for all four arms (base1, A4, C4, T1000) and of the worst device;
- an independent re-implementation of the per-family recall summary.

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/tests/test_s8_secondary_extra.py   (exit 0 = all pass)
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY / "src"))
FAILS = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        FAILS.append(name)


import s8_secondary as M  # noqa: E402

# ---- median vs mean, and ties -----------------------------------------------------------------------------------
rows = []
for d, a, c in ((1, 0.50, 0.60), (2, 0.50, 0.60), (3, 0.20, 0.60), (4, 0.70, 0.70)):  # diffs -10, -10, -40, 0 (tie)
    rows += [(d, "A", 4, True, 0.01, a, a), (d, "C", 4, True, 0.01, c, c)]
toy = pd.DataFrame(rows, columns=["d", "arm", "k", "eligible", "fpr", "rec_gafgyt", "rec_mirai"])
R = M.family_recall(toy)
check("median, not mean: diffs -10,-10,-40,0 -> median -10", math.isclose(R["gafgyt"]["median_diff_pp"], -10.0, abs_tol=1e-9))
check("a zero difference is not counted as lower", R["gafgyt"]["n_lower_A4"] == 3)
check("worst_device on errors {1: .2, 2: .7, 3: .4} -> device 2, 70 pp",
      M.worst_device({1: 0.2, 2: 0.7, 3: 0.4}) == {"device": 2, "error_pp": 70.0})

# ---- primary-setting filters ------------------------------------------------------------------------------------
nb, _ = M._primary_nbaiot()
un, _ = M._primary_unsw()
for name, df, n_dev in (("N-BaIoT", nb, 9), ("UNSW", un, 25)):
    sub = df[df["eligible"].astype(bool)]
    counts = sub.groupby(["arm", "k", "d"]).size()
    keys = [("base", 1), ("A", 4), ("C", 4), ("T", 1000)]
    ok = all(sub[(sub.arm == a) & (sub.k == k)]["d"].nunique() == n_dev for a, k in keys)
    check(f"{name}: {n_dev} devices in each of the 4 arms", ok)
    check(f"{name}: 500 eligible draws per device and arm", all(counts.loc[(a, k)].eq(500).all() for a, k in keys))
check("N-BaIoT filter: one setting only", nb[["variant", "model", "scen", "rule", "N", "alpha"]].drop_duplicates().shape[0] == 1)
check("UNSW filter: one setting only", un[["fset", "rule", "N", "alpha"]].drop_duplicates().shape[0] == 1)

# ---- independent re-implementation: E_d and worst device for all arms -----------------------------------------------
out = json.loads((STUDY / "results" / "s8_secondary_outcomes.json").read_text())
names = {"base1": ("base", 1), "A4": ("A", 4), "C4": ("C", 4), "T1000": ("T", 1000)}
for ds, df in (("nbaiot", nb), ("unsw", un)):
    e = df[df["eligible"].astype(bool)].copy()
    e["err"] = (e["fpr"] - 0.01).abs()
    for nm, (a, k) in names.items():
        s = e[(e.arm == a) & (e.k == k)].groupby("d")["err"].mean()
        dmax = s.idxmax()
        w = out["worst_device"][ds][nm]
        check(f"{ds} {nm}: worst device and error match an independent pandas computation",
              str(dmax) == w["device"] and abs(100 * s.max() - w["error_pp"]) < 1e-9)

# ---- independent re-implementation: per-family recall -----------------------------------------------------------
e = nb[nb["eligible"].astype(bool)]
for fam in ("gafgyt", "mirai"):
    a = e[(e.arm == "A") & (e.k == 4)].groupby("d")[f"rec_{fam}"].mean()
    c = e[(e.arm == "C") & (e.k == 4)].groupby("d")[f"rec_{fam}"].mean()
    diff = (100 * (a - c)).dropna()
    r = out["family_recall_A4_minus_C4"][fam]
    check(f"{fam}: n devices, median and n lower match an independent computation",
          r["n_devices"] == len(diff) and abs(r["median_diff_pp"] - float(np.median(diff))) < 1e-9
          and r["n_lower_A4"] == int((diff < 0).sum()))

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED")
sys.exit(1 if FAILS else 0)
