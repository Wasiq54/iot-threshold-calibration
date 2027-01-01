"""Unit tests for src/s6_posthoc.py (amendment 07). Written before the code they test. Known answers on toy inputs,
plus replay checks against the frozen primary results.

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/tests/test_s7_posthoc.py   (exit 0 = all pass)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY / "src"))
FAILS = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        FAILS.append(name)


try:
    import s6_posthoc as P
except ImportError as e:
    print(f"FAIL import s6_posthoc ({e})")
    sys.exit(1)

# 1. capped rule
check("is_capped: epochs >= max_epochs", P.is_capped({"epochs": 400}, 400) and not P.is_capped({"epochs": 399}, 400))

# 2. capped folds map through the training set
fl = [(0, 0, (1, 2, 3, 4), (5, 6, 7, 8)), (0, 1, (1, 2, 3, 5), (4, 6, 7, 8)), (9, 0, (1, 2, 3, 4), (5, 6, 7, 8))]
check("capped_folds: folds whose training set is a capped model", P.capped_folds(fl, {"U01-02-03-04"}) == {(0, 0), (9, 0)})

# 3. per-device D with and without exclusion
toy = pd.DataFrame({"d": [0] * 4, "r": [0, 1, 0, 1], "arm": ["A", "A", "C", "C"], "k": [4] * 4,
                    "fpr": [0.02, 0.01, 0.05, 0.03], "alpha": [0.01] * 4})
D_all, D_ex = P.per_device_D(toy), P.per_device_D(toy, exclude={(0, 0)})
check("per_device_D: mean|FPR-a| A4 - C4", abs(D_all[0] - (-0.025)) < 1e-15)
check("per_device_D: exclusion drops the fold from both arms", abs(D_ex[0] - (-0.02)) < 1e-15)

# 4. FPR profile
pf = pd.DataFrame({"d": [0, 0, 0], "arm": ["A"] * 3, "k": [4] * 3, "fpr": [0.001, 0.004, 0.03], "alpha": [0.01] * 3})
t = P.fpr_profile_table(pf).iloc[0]
check("fpr_profile: mean FPR, share < a/2, share > 2a",
      abs(t.mean_fpr - 0.035 / 3) < 1e-15 and abs(t.under_half_a - 2 / 3) < 1e-15 and abs(t.over_2a - 1 / 3) < 1e-15)
check("fpr_profile: strict inequalities (FPR = a/2 and = 2a not counted)",
      (lambda r: r.under_half_a == 0 and r.over_2a == 0)(P.fpr_profile_table(
          pd.DataFrame({"d": [0, 0], "arm": ["A", "A"], "k": [4, 4], "fpr": [0.005, 0.02], "alpha": [0.01, 0.01]})).iloc[0]))

# 5. nominal stats
r = P.nominal_stats([-1.0, -2.0, -3.0, 0.5])
check("nominal_stats: counts, median, exact one-sided p",
      r["n_negative"] == 3 and r["n"] == 4 and r["median"] == -1.5
      and abs(r["p_exact_nominal"] - wilcoxon([-1.0, -2.0, -3.0, 0.5], alternative="less", method="exact").pvalue) < 1e-15)

# 6. Monte Carlo noise
mc = P.mc_noise({"0": {"D": -0.1, "mc_se": 0.01, "n_part_neg": 20, "n_part": 20},
                 "1": {"D": 0.01, "mc_se": 0.02, "n_part_neg": 5, "n_part": 20}})
check("mc_noise: ratios, count < -2, devices within noise, partitions",
      mc["n_ratio_below_minus2"] == 1 and mc["devices_within_2se"] == ["1"] and mc["negative_partitions"] == 25
      and mc["partitions"] == 40 and abs(mc["ratio"]["0"] + 10.0) < 1e-12)

# 7. tau quantile table
tq = pd.DataFrame({"d": [0] * 3, "arm": ["A"] * 3, "k": [4] * 3, "tau": [1.0, 2.0, 3.0], "fpr": [0.1, 0.2, 0.4]})
row = P.tau_table(tq).iloc[0]
check("tau_table: median tau and median tau_q = 1 - FPR", row.tau == 2.0 and abs(row.tau_q - 0.8) < 1e-15)

# 8. replay checks against frozen primary results (read-only)
dec_u = json.loads((STUDY / "results/decision_unsw.json").read_text())
du = P.unsw_primary()
Du = P.per_device_D(du)
check("replay: UNSW primary D_d equals decision_unsw.json",
      len(Du) == 25 and max(abs(Du[int(k)] - v) for k, v in dec_u["D_d"].items()) <= 1e-12)
dec_n = json.loads((STUDY / "results/decision.json").read_text())
dn = P.nbaiot_primary()
Dn = P.per_device_D(dn)
ref = dec_n["D_d"] if isinstance(dec_n["D_d"], dict) else dict(zip(map(str, range(1, 10)), dec_n["D_d"]))
check("replay: N-BaIoT primary D_d equals decision.json",
      len(Dn) == 9 and max(abs(Dn[int(k)] - v) for k, v in ref.items()) <= 1e-12)
check("primary tables: only eligible draws; arms base/A/C/T present",
      bool(du.eligible.all()) and bool(dn.eligible.all()) and {"base", "A", "C", "T"} <= set(du.arm) and {"base", "A", "C", "T"} <= set(dn.arm))

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
sys.exit(1 if FAILS else 0)
