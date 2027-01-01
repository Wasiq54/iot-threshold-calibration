"""Unit tests for src/s8_secondary.py (amendment 08). Written before the code they test. Known answers on toy inputs,
plus replay checks against the frozen primary results.

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/tests/test_s8_secondary.py   (exit 0 = all pass)
"""
import json
import math
import sys
from pathlib import Path

import pandas as pd

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY / "src"))
FAILS = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        FAILS.append(name)


import s8_secondary as M  # noqa: E402

# ---- toy draws: 2 devices x 2 arms, eligible flag, one missing family -------------------------------------------
toy = pd.DataFrame([
    # d, arm, k, eligible, fpr, rec_gafgyt, rec_mirai
    (1, "A", 4, True, 0.02, 0.90, 0.80),
    (1, "A", 4, True, 0.00, 0.70, 0.60),
    (1, "A", 4, False, 0.90, 0.00, 0.00),   # ineligible: must be ignored
    (1, "C", 4, True, 0.05, 0.95, 0.90),
    (1, "C", 4, True, 0.03, 0.85, 0.70),
    (2, "A", 4, True, 0.01, 0.50, float("nan")),  # device 2 has no mirai rows
    (2, "A", 4, True, 0.03, 0.30, float("nan")),
    (2, "C", 4, True, 0.11, 0.60, float("nan")),
    (2, "C", 4, True, 0.07, 0.40, float("nan")),
], columns=["d", "arm", "k", "eligible", "fpr", "rec_gafgyt", "rec_mirai"])

E = M.device_error(toy, alpha=0.01)
# d1 A: |0.01|,|−0.01| -> 0.01 ; d1 C: 0.04, 0.02 -> 0.03 ; d2 A: 0, 0.02 -> 0.01 ; d2 C: 0.10, 0.06 -> 0.08
check("device_error ignores ineligible draws", math.isclose(E[("A", 4)][1], 0.01, abs_tol=1e-15))
check("device_error known answer C d1", math.isclose(E[("C", 4)][1], 0.03, abs_tol=1e-15))
check("device_error known answer C d2", math.isclose(E[("C", 4)][2], 0.08, abs_tol=1e-15))

W = M.worst_device(E[("C", 4)])
check("worst_device picks the largest error", W["device"] == 2 and math.isclose(W["error_pp"], 8.0, abs_tol=1e-12))
check("worst_device ties broken by lowest index", M.worst_device({3: 0.5, 1: 0.5, 2: 0.1})["device"] == 1)

R = M.family_recall(toy)
# gafgyt: d1 A 0.80, C 0.90 -> -10 pp ; d2 A 0.40, C 0.50 -> -10 pp ; median -10, 2 devices, 2 lower
check("family_recall gafgyt devices", R["gafgyt"]["n_devices"] == 2)
check("family_recall gafgyt median pp", math.isclose(R["gafgyt"]["median_diff_pp"], -10.0, abs_tol=1e-9))
check("family_recall gafgyt n lower", R["gafgyt"]["n_lower_A4"] == 2)
# mirai: only d1: A 0.70, C 0.80 -> -10 pp
check("family_recall skips a device without the family", R["mirai"]["n_devices"] == 1)
check("family_recall mirai median pp", math.isclose(R["mirai"]["median_diff_pp"], -10.0, abs_tol=1e-9))

# ---- replay checks against the frozen decisions ----------------------------------------------------------------
out = M.compute()
dec = json.loads((STUDY / "results" / "decision.json").read_text())["D_d"]
decu = json.loads((STUDY / "results" / "decision_unsw.json").read_text())["D_d"]
check("replay N-BaIoT D_d within 1e-12",
      all(abs(out["replay"]["nbaiot"][d] - dec[d]) <= 1e-12 for d in dec) and len(out["replay"]["nbaiot"]) == len(dec))
check("replay UNSW D_d within 1e-12",
      all(abs(out["replay"]["unsw"][d] - decu[d]) <= 1e-12 for d in decu) and len(out["replay"]["unsw"]) == len(decu))
check("worst device reported for 4 arms x 2 datasets",
      all(set(out["worst_device"][ds]) == {"base1", "A4", "C4", "T1000"} for ds in ("nbaiot", "unsw")))
check("family recall for both N-BaIoT families", set(out["family_recall_A4_minus_C4"]) == {"gafgyt", "mirai"})
check("family device counts within 1..9",
      all(1 <= v["n_devices"] <= 9 for v in out["family_recall_A4_minus_C4"].values()))

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED")
sys.exit(1 if FAILS else 0)
