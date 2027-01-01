"""Step 5 independent check: a minimal re-implementation of the primary result, written separately from
sweep_lib/step5_sweep (no import of them). From the stored units and the raw score files it recomputes,
for every primary draw (S1, F100 AE, R1, N=1000, a=0.01, arms A4 and C4), the threshold and FPR, then D_d
and the one-sided Wilcoxon p-value, and compares them with results/decision.json.

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/src/step5_independent.py
Writes checkpoints/step5_independent.json; exit 1 on mismatch.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

STUDY = Path(__file__).resolve().parents[1]
ALPHA, N = 0.01, 1000


def main():
    amd = json.loads((STUDY / "configs/amendment_01.json").read_text())
    parts = json.loads((STUDY / amd["s1_partitions_file"]).read_text())
    drop = json.loads((STUDY / amd["drop_rows_file"]).read_text())["n_dropped"]
    man = json.loads((STUDY / "data/processed/manifest.json").read_text())["devices"]
    n_clean = {int(d): man[d]["benign_rows"] - drop[d] for d in man}
    U = pd.read_csv(STUDY / "results/step5_units.csv.gz")
    U = U[(U.scen == "S1") & (U.N == N) & (U.alpha == ALPHA) & (U.k == 4) & U.arm.isin(["A", "C"])]
    absdev = {}
    for (d, r, arm, draw), g in U.groupby(["d", "r", "arm", "draw"]):
        train = parts[str(d)][r]["train"]
        Z = np.load(STUDY / "data/scores/F100" / ("AE_S1_T" + "".join(map(str, train)) + ".npz"))
        cal = np.concatenate([Z[f"benign_{c}"][s:s + m] for c, s, m in zip(g.device, g.start, g.length)])
        cal.sort()
        kidx = math.ceil((len(cal) + 1) * (1 - ALPHA) - 1e-12)
        tau = cal[kidx - 1] if kidx <= len(cal) else np.inf
        ev = Z[f"benign_{d}"][int(0.3 * n_clean[d]):]
        fpr = float(np.count_nonzero(ev > tau)) / len(ev)
        absdev.setdefault((d, arm), []).append(abs(fpr - ALPHA))
    D = np.array([np.mean(absdev[(d, "A")]) - np.mean(absdev[(d, "C")]) for d in range(1, 10)])
    counts = {f"{d}{a}": len(v) for (d, a), v in absdev.items()}
    dec = json.loads((STUDY / "results/decision.json").read_text())
    Dref = np.array([dec["D_d"][str(d)] for d in range(1, 10)])
    p = float(wilcoxon(D, alternative="less").pvalue)
    maxdiff = float(np.max(np.abs(D - Dref)))
    ok = maxdiff <= 1e-12 and abs(p - dec["wilcoxon_one_sided_p"]) <= 1e-12 and all(v == 500 for v in counts.values())
    res = {"passed": bool(ok), "max_abs_diff_D": maxdiff, "p_independent": p, "p_reported": dec["wilcoxon_one_sided_p"],
           "draws_per_device_arm": counts, "D_independent": D.tolist()}
    (STUDY / "checkpoints/step5_independent.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
