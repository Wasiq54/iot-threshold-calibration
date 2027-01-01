"""Known-answer unit tests for the Step 3b audit tools (written before the audit is run).

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/tests/test_s3b.py   (exit 0 = all pass)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import audit_lib as A  # noqa: E402
from ae import Scaler, cap_rows, split_blocks  # noqa: E402

rng = np.random.default_rng(0)
FAILS = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        FAILS.append(name)


# --- exact duplicates -------------------------------------------------------------------------
X = rng.normal(size=(100, 115)).astype(np.float32)
X[10] = X[3]; X[20] = X[3]; X[50] = X[7]                      # 3 exact duplicates
X[9, 5] = 0.0; X[70] = X[9]; X[70, 5] = -0.0                   # +0.0 vs -0.0 must count as equal -> 4
X[80] = X[11]; X[80, 0] = np.nextafter(X[11, 0], np.float32(np.inf))  # 1-ulp difference: not equal
check("dup_within counts exact duplicates (incl. -0.0) = 4", A.dup_within(X) == 4)

Aset = X[:50]
B = np.vstack([X[0:5], X[0:1], rng.normal(size=(10, 115)).astype(np.float32)])
check("cross_overlap counts rows of B present in A = 6", A.cross_overlap(Aset, B) == 6)
check("cross_overlap of disjoint sets = 0", A.cross_overlap(Aset, rng.normal(size=(20, 115)).astype(np.float32)) == 0)
check("overlap_mask marks the right B rows", A.overlap_mask(Aset, B).tolist() == [True] * 6 + [False] * 10)

# --- KS statistic ----------------------------------------------------------------------------
from scipy.stats import ks_2samp  # noqa: E402
a, b = rng.normal(size=3000), rng.normal(0.3, 1.2, size=2000)
check("ks_stat equals scipy on continuous data", abs(A.ks_stat(a, b) - ks_2samp(a, b).statistic) < 1e-12)
ai, bi = rng.integers(0, 5, 3000), rng.integers(1, 7, 2500)
check("ks_stat equals scipy with ties", abs(A.ks_stat(ai, bi) - ks_2samp(ai, bi).statistic) < 1e-12)
check("ks_stat identical samples = 0", A.ks_stat(a, a) == 0.0)
check("ks_stat disjoint samples = 1", A.ks_stat(np.arange(10), np.arange(10) + 100) == 1.0)
big = A.ks_stat(rng.normal(size=200000), rng.normal(1.0, 1.0, size=200000))
check("ks_stat N(0,1) vs N(1,1) ~ 0.3829", abs(big - 0.3829) < 0.01)
M = rng.normal(size=(8000, 6)).astype(np.float32)
check("mean_ks of a matrix with itself = 0", A.mean_ks(M, M, n=5000) == 0.0)

# --- features ---------------------------------------------------------------------------------
F = rng.normal(size=(1000, 10))
F[:, 3] = 7.0
F[:, 7] = 1.0 + 1e-8 * rng.normal(size=1000)
check("constant_features finds cols 3 and 7", A.constant_features(F).tolist() == [3, 7])
G = rng.normal(size=(50, 6)); G[:, 4] = G[:, 1]; G[:, 5] = G[:, 1]
check("identical_columns groups [1,4,5]", A.identical_columns(G) == [[1, 4, 5]])

tr = rng.normal(size=(100000, 4))
te = np.zeros((10, 4)); te[2, 1] = 50.0
z = A.z_stats(tr, te)
check("z_stats frac_entries_gt10 = 1/40", abs(z["frac_entries_gt10"] - 1 / 40) < 1e-12)
check("z_stats frac_rows_any_gt10 = 1/10", abs(z["frac_rows_any_gt10"] - 0.1) < 1e-12)
check("z_stats max_abs_z ~ 50", abs(z["max_abs_z"] - 50) < 1.0)
check("z_stats nonfinite = 0", z["nonfinite"] == 0)
z2 = A.z_stats(np.zeros((10, 2)) + 1.0, np.array([[1.0, 1e35]]))   # floor 1e-6 -> 1e41 overflows float32
check("z_stats detects float32 overflow as nonfinite", z2["nonfinite"] == 1)

# --- splits and partitions ---------------------------------------------------------------------
check("reserve_cut(49548) = 14864 (eval 34684 as in Step 1)", A.reserve_cut(49548) == 14864 and 49548 - A.reserve_cut(49548) == 34684)
check("s2_cut(1000) = 700", A.s2_cut(1000) == 700)
parts = [{"train": [1, 2, 3, 4], "calib": [5, 6, 7, 8]}] * 2 + [{"train": [1, 2, 3, 5], "calib": [4, 6, 7, 8]}]
check("partition_repeats = 1", A.partition_repeats(parts) == 1)
for d in (1, 9):
    P = A.distinct_partitions(d, 20)
    ok = (len(P) == 20 and A.partition_repeats(P) == 0
          and all(len(p["train"]) == 4 and len(p["calib"]) == 4 and d not in p["train"] + p["calib"]
                  and sorted(p["train"] + p["calib"]) == [x for x in range(1, 10) if x != d] for p in P)
          and P == A.distinct_partitions(d, 20))
    check(f"distinct_partitions d={d}: 20 distinct, valid, deterministic", ok)

# --- convergence helpers -------------------------------------------------------------------------
h = [4.0, 3.0, 2.0, 1.5, 1.0]
check("gap_at(h,2) = 2.0", A.gap_at(h, 2) == 2.0)
check("gap_at beyond length = 0", A.gap_at(h, 50) == 0.0)
gaps = {"a": {30: 0.10, 50: 0.01, 100: 0.0}, "b": {30: 0.03, 50: 0.06, 100: 0.0}, "c": {30: 0.0, 50: 0.0, 100: 0.0}}
check("choose_E picks 100 (50 fails max 5%)", A.choose_E(gaps, [30, 50, 100], fallback=400) == 100)
check("choose_E fallback", A.choose_E({"a": {30: 0.5}}, [30], fallback=400) == 400)
check("patience_stop([5,4,4.5,4.6,4.7,3],3) = (5, 4.0)", A.patience_stop([5, 4, 4.5, 4.6, 4.7, 3], 3) == (5, 4.0))
check("patience_stop never stops -> full length", A.patience_stop([5, 4, 3, 2], 3) == (4, 2))

# --- existing training helpers used by S4 (known answers) -----------------------------------------
R = np.arange(1000, dtype=np.float32).reshape(-1, 1).repeat(115, 1)
c = cap_rows(R, cap=100)
check("cap_rows keeps order, endpoints, size", len(c) == 100 and c[0, 0] == 0 and c[-1, 0] == 999 and np.all(np.diff(c[:, 0]) > 0))
tr_, va_ = split_blocks([R[:200], R[500:600]])
check("split_blocks: last 10% of each block is validation", va_[:, 0].tolist() == list(range(180, 200)) + list(range(590, 600)))
s = Scaler(np.array([[1.0], [3.0]]))
check("Scaler uses training mean/std only", np.allclose(s(np.array([[2.0], [5.0]])).ravel(), [0.0, 3.0]))

print(f"{len(FAILS)} failures")
sys.exit(1 if FAILS else 0)
