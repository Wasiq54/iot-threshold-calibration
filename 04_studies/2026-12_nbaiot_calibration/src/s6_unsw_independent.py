"""Step 6 UNSW independent check: a minimal re-implementation of the primary replication result (amendment 02 §5),
written separately from unsw_common / s6_unsw_sweep / s6_unsw_decision / sweep_lib (no import of them).

From the amendment text it re-derives the partitions (rng = default_rng((2, i_d)); choice of 8 of the other 24 without
replacement; first 4 train, next 4 calib; repeats redrawn), the cleaned row counts (meta rows - dropped rows), and from the
stored units and raw score files it recomputes every primary draw (F100, AE, R1, N = 1000, a = 0.01, arms A4 and C4):
the threshold, the FPR, then D_d, the exact one-sided Wilcoxon p and the decision rule; it compares them with
results/decision_unsw.json. Writes checkpoints/step6_unsw_independent.json; exit 1 on mismatch.

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/src/s6_unsw_independent.py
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
    cfg = json.loads((STUDY / "configs/amendment_02.json").read_text())
    devs = [d["index"] for d in cfg["devices"]]
    drop = json.loads((STUDY / "configs/unsw_drop_rows.json").read_text())["n_dropped"]
    n_clean = {i: json.loads((STUDY / f"data/processed_unsw/dev{i}_meta.json").read_text())["rows"] - drop[str(i)] for i in devs}
    train_of = {}
    for i in devs:
        others, rng, seen = [x for x in devs if x != i], np.random.default_rng((2, i)), []
        while len(seen) < 20:
            c = rng.choice(others, size=8, replace=False).tolist()
            pr = (sorted(c[:4]), sorted(c[4:]))
            if pr not in seen:
                seen.append(pr)
        train_of[i] = [p[0] for p in seen]
    Udf = pd.read_csv(STUDY / "results/s6_unsw_units.csv.gz")
    Udf = Udf[(Udf.fset == "F100") & (Udf.N == N) & (Udf.alpha == ALPHA) & (Udf.k == 4) & Udf.arm.isin(["A", "C"])]
    absdev, cache = {}, {}
    for (d, r, arm, draw), g in Udf.groupby(["d", "r", "arm", "draw"]):
        name = "AE_S1_U" + "-".join("%02d" % x for x in train_of[d][r]) + ".npz"
        if name not in cache:
            cache.clear()
            cache[name] = np.load(STUDY / "data/scores_unsw/F100" / name)
        Z = cache[name]
        cal = np.sort(np.concatenate([Z["benign_%d" % c][s:s + m] for c, s, m in zip(g.device, g.start, g.length)]))
        kidx = math.ceil((len(cal) + 1) * (1 - ALPHA) - 1e-12)
        tau = cal[kidx - 1] if kidx <= len(cal) else np.inf
        ev = Z["benign_%d" % d][int(0.3 * n_clean[d]):]
        absdev.setdefault((d, arm), []).append(abs(np.count_nonzero(ev > tau) / len(ev) - ALPHA))
    D = np.array([np.mean(absdev[(d, "A")]) - np.mean(absdev[(d, "C")]) for d in devs])
    p = float(wilcoxon(D, alternative="less", method="exact").pvalue)
    neg = int(np.sum(D < 0))
    decision = "replicates" if (p < 0.05 and neg >= 17) else ("does_not_replicate" if neg <= 12 else "inconclusive")
    ref = json.loads((STUDY / "results/decision_unsw.json").read_text())
    Dref = np.array([ref["D_d"][str(d)] for d in devs])
    maxdiff = float(np.max(np.abs(D - Dref)))
    counts = {f"{d}{a}": len(v) for (d, a), v in absdev.items()}
    ok = (maxdiff <= 1e-12 and abs(p - ref["p_exact"]) <= 1e-12 and decision == ref["decision"]
          and neg == ref["n_negative"] and len(counts) == 50 and all(v == 500 for v in counts.values()))
    res = {"passed": bool(ok), "max_abs_diff_D": maxdiff, "p_independent": p, "p_reported": ref["p_exact"],
           "decision_independent": decision, "decision_reported": ref["decision"], "n_negative": neg,
           "draws_per_device_arm": counts, "D_independent": D.tolist()}
    (STUDY / "checkpoints/step6_unsw_independent.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "draws_per_device_arm"}, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
