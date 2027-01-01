"""Step 6 UNSW sweep (amendment 02 §4): calibration draws for every fold and cell, thresholds R1/R2, FPR outcomes.

Arms as step5_plan.md with SCEN code 3: base (k = 1), A_k and C_k (k in {2, 4}) from the fold's 4 calibration devices
(all cleaned rows), T_nt (n_t in {100, 300, 1000}) from the reserve of d (first 30%). FPR on d's evaluation rows (last
70%). 25 draws per (d, r, arm, k, setting); draws do not depend on the model, so units are recorded once (F100).
No attack data exists (benign-only dataset), so there is no recall. Tested by tests/test_s6.py.
Writes results/s6_unsw_draws.csv.gz and results/s6_unsw_units.csv.gz.

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/src/s6_unsw_sweep.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep_lib as W  # noqa: E402
import unsw_common as U  # noqa: E402
from audit_lib import reserve_cut  # noqa: E402
from common import RESULTS  # noqa: E402

SETTINGS = [(1000, 0.01), (5000, 0.01), (1000, 0.001), (5000, 0.001)]
CELLS = [("base", 1), ("A", 2), ("A", 4), ("C", 2), ("C", 4), ("T", 100), ("T", 300), ("T", 1000)]
DRAWS = 25
UNIT_COLS = ["fset", "d", "r", "arm", "k", "N", "alpha", "draw", "unit", "device", "start", "length"]


def sweep_fold(rows, units, fset, Z, d, r, calib, n, record_units):
    b = Z[f"benign_{d}"]
    rc = reserve_cut(n[d])
    ev, res = np.sort(b[rc:]), b[:rc]
    pools = {c: (0, n[c]) for c in calib}
    src = {c: Z[f"benign_{c}"] for c in calib}
    for N, a in SETTINGS:
        for arm, k in CELLS:
            rng = W.rng_for(U.SCEN_U, d, r, W.ARM_CODE[arm], k, N, a, 0)
            for i in range(DRAWS):
                if arm == "T":
                    un, S = W.draw_units(rng, "T", k, k, [d], {d: (0, rc)}), {d: res}
                else:
                    un, S = W.draw_units(rng, arm, k, N, list(calib), pools), src
                key = {"fset": fset, "d": d, "r": r, "arm": arm, "k": k, "N": N, "alpha": a}
                if un is None:
                    rows.append({**key, "rule": "R1", "draw": i, "eligible": False})
                    continue
                parts = [S[c][s:s + m] for c, s, m in un]
                if record_units:
                    units += [(fset, d, r, arm, k, N, a, i, j, c, s, m) for j, (c, s, m) in enumerate(un)]
                rules = [("R1", W.tau_r1(np.concatenate(parts), a))]
                if arm in ("A", "C"):
                    rules.append(("R2", W.tau_r2(parts, a)))
                for rule, tau in rules:
                    rows.append({**key, "rule": rule, "draw": i, "eligible": True, "tau": tau, "fpr": W.rate_above(ev, tau)})


def main():
    t0 = time.time()
    rows, units = [], []
    for fset, R in U.SENS_FSETS:
        n = {i: len(U.load_unsw_clean(i, fset)) for i in U.UDEV}
        for d, r, T, C in U.folds(R):
            Z = np.load(U.SCORES_U / fset / f"AE_S1_{U.model_id(T)}.npz")
            sweep_fold(rows, units, fset, Z, d, r, C, n, fset == "F100")
        print(fset, len(rows), round(time.time() - t0), flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "s6_unsw_draws.csv.gz", index=False)
    pd.DataFrame(units, columns=UNIT_COLS).to_csv(RESULTS / "s6_unsw_units.csv.gz", index=False)
    print("done", len(rows), len(units), round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
