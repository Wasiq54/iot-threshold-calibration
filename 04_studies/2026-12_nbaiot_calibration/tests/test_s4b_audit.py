"""Known-answer tests for src/s4b_audit_unsw.py (amendment 02 §3 audit). Written before the script.

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/tests/test_s4b_audit.py   (exit 0 = all pass)
"""
import sys
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY / "src"))
FAILS = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        FAILS.append(name)


try:
    import s4b_audit_unsw as U
    import fe_dpkt as FE
except ImportError as e:
    print("FAIL import:", e)
    sys.exit(1)

H = FE.headers()
# feature sets
check("F100 has 100 columns, no HH_jit", len(U.F100) == 100 and not any(H[j].startswith("HH_jit_") for j in U.F100))
check("F65 = F100 without HpHp (65 columns)", len(U.F65) == 65 and set(U.F65) < set(U.F100)
      and not any(H[j].startswith("HpHp_") for j in U.F65))
check("JIT_MEAN = the 5 HH_jit mean columns", len(U.JIT_MEAN) == 5 and all(H[j].startswith("HH_jit_") and H[j].endswith("_mean")
                                                                          for j in U.JIT_MEAN))

# expected rows after thinning
check("thinned rows = ceil(n/s)", U.thinned_rows(10, 3) == 4 and U.thinned_rows(9, 3) == 3 and U.thinned_rows(5, 1) == 5)

# drop rule: union over feature sets of rows shared with another device
rng = np.random.default_rng(0)
B = {0: rng.random((6, 115)).astype(np.float32), 1: rng.random((5, 115)).astype(np.float32)}
B[1][2] = B[0][4]                                  # shared under every feature set
B[1][3, U.F65] = B[0][1, U.F65]                    # shared under F65 only (differs in HpHp)
B[1][3, [j for j in U.F100 if j not in U.F65][0]] = 7.0
drop = U.shared_rows(B, {"F100": U.F100, "F65": U.F65})
check("drop: row shared under all sets", 4 in drop["rows"][0] and 2 in drop["rows"][1])
check("drop: row shared under F65 only (union rule)", 1 in drop["rows"][0] and 3 in drop["rows"][1])
check("drop: nothing else", sorted(drop["rows"][0]) == [1, 4] and sorted(drop["rows"][1]) == [2, 3])
check("drop: per-set counts", drop["per_feature_set"]["F100"]["rows"] == {0: 1, 1: 1}
      and drop["per_feature_set"]["F65"]["rows"] == {0: 2, 1: 2})
B2 = {0: np.zeros((3, 115), np.float32), 1: np.ones((2, 115), np.float32)}
check("drop: duplicates inside one device are not dropped", U.shared_rows(B2, {"F100": U.F100})["rows"] == {0: [], 1: []})
C = {d: np.delete(B[d], drop["rows"][d], axis=0) for d in B}
check("after drop no shared rows remain", U.shared_rows(C, {"F100": U.F100, "F65": U.F65})["n_dropped"] == {0: 0, 1: 0})

# amendment 05 §4: F90 extra rows (shared under F90, not already in the F100/F65 union), dropped in F90 loads only
check("F90 = F100 without the 10 pcc columns", len(getattr(U, "F90", [])) == 90 and set(U.F90) < set(U.F100)
      and not any(H[j].endswith("_pcc") for j in U.F90))
B3 = {0: rng.random((5, 115)).astype(np.float32), 1: rng.random((4, 115)).astype(np.float32)}
B3[1][0] = B3[0][0]                                # shared under every set -> union
pcc0 = [j for j in U.F100 if H[j].endswith("_pcc") and H[j].startswith("HH_")][0]
B3[1][1] = B3[0][2]
B3[1][1, pcc0] = 99.0                              # differs only in an HH pcc column -> shared under F90 only
un = U.shared_rows(B3, {"F100": U.F100, "F65": U.F65})["rows"]
ex = U.f90_extra(B3, un)
check("F90 extra: only the rows shared under F90 and not in the union", ex == {0: [2], 1: [1]} and un == {0: [0], 1: [0]})
C3 = {d: np.delete(B3[d], sorted(set(un[d]) | set(ex[d])), axis=0) for d in B3}
check("F90 extra: none shared under F90 after union + extra drop", U.shared_rows(C3, {"F90": U.F90})["n_dropped"] == {0: 0, 1: 0})

# float32 vs float64 duplicates
X64 = np.array([[1.0, 2.0], [1.0 + 1e-12, 2.0], [3.0, 4.0], [3.0, 4.0]])
r = U.dup_f32_f64(X64)
check("dup f64 counts exact repeats", r["f64"] == 1)
check("dup f32 also counts rows merged by rounding", r["f32"] == 2)

# timestamp-like jitter: an HH_jit mean larger than the capture span is impossible for correct jitter
X = np.zeros((4, 115))
X[:, U.JIT_MEAN] = 5.0
check("jitter within span: 0 rows flagged", U.jitter_over_span(X, span=100.0) == 0)
X[2, U.JIT_MEAN[1]] = 1.47e9
check("timestamp-like jitter flagged", U.jitter_over_span(X, span=100.0) == 1)

# thirds drift: identical halves -> 0, shifted -> > 0
Z = np.tile(np.arange(300.0)[:, None] % 10, (1, 3))
check("drift: same distribution -> 0", U.thirds_ks(Z) == 0.0)
Z2 = np.vstack([np.zeros((100, 3)), np.zeros((100, 3)), np.ones((100, 3))])
check("drift: full shift -> 1", U.thirds_ks(Z2) == 1.0)

# summary comparison
check("count diff", U.count_diff(39107, 0, 39000) == {"frames": 39107, "summary": 39000, "diff": 107, "rel": 0.00274})

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
sys.exit(1 if FAILS else 0)
