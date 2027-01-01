"""Step 1 gate: check that every cell of protocol v2 can be filled from the data,
freeze the S1 partitions, and record the row-order evidence.

Run from the workspace root:
  .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/src/step1_feasibility.py \
      02_datasets/downloads/nbaiot/extracted 04_studies/2026-12_nbaiot_calibration
Exit code 1 on any failed check.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DEVICES = list(range(1, 10))
R = 20
NS = [1000, 5000]
ALPHAS = [0.01, 0.001]
NT = [100, 300, 1000]


def s1_partitions():
    parts = {}
    for d in DEVICES:
        others = [x for x in DEVICES if x != d]
        parts[d] = []
        for r in range(R):
            rng = np.random.default_rng(1000 * d + r)
            perm = [int(x) for x in rng.permutation(others)]
            parts[d].append({"train": sorted(perm[:4]), "calib": sorted(perm[4:])})
    return parts


def main(src, study):
    src, study = Path(src), Path(study)
    checks, fails = {}, []

    n = {d: len(pd.read_csv(src / f"{d}.benign.csv", usecols=[0])) for d in DEVICES}
    reserve = {d: int(0.3 * n[d]) for d in DEVICES}
    evalrows = {d: n[d] - reserve[d] for d in DEVICES}
    s2_pool = {d: n[d] - int(0.7 * n[d]) for d in DEVICES}
    checks["benign_rows"] = n
    checks["reserve_rows"] = reserve
    checks["eval_rows"] = evalrows

    # Row-order evidence.
    rng = np.random.default_rng(0)
    ro = {}
    for d in DEVICES:
        x = pd.read_csv(src / f"{d}.benign.csv", usecols=["MI_dir_L0.01_weight"]).iloc[:, 0].to_numpy(float)
        xs = rng.permutation(x)
        ro[d] = {"file_order": round(float(np.corrcoef(x[:-1], x[1:])[0, 1]), 4),
                 "shuffled": round(float(np.corrcoef(xs[:-1], xs[1:])[0, 1]), 4)}
        if ro[d]["file_order"] - abs(ro[d]["shuffled"]) < 0.2:
            fails.append(f"row order not supported for device {d}")
    checks["row_order_lag1_autocorr"] = ro

    # Arm T: reserve must hold the largest n_t.
    if min(reserve.values()) < max(NT):
        fails.append("reserve smaller than max n_t")

    # Expected false alarms on the evaluation rows.
    exp_fa = {str(a): {d: round(evalrows[d] * a, 1) for d in DEVICES} for a in ALPHAS}
    checks["expected_false_alarms_eval"] = exp_fa
    if min(exp_fa["0.01"].values()) < 50:
        fails.append("fewer than 50 expected false alarms at alpha=0.01")
    checks["warn_alpha_0.001_min_expected_fa"] = min(exp_fa["0.001"].values())

    # S1 eligibility.
    parts = s1_partitions()
    s1 = {}
    for N in NS:
        for k in (1, 2, 4):
            bad = 0
            for d in DEVICES:
                for p in parts[d]:
                    pools = [n[c] for c in p["calib"]]
                    eligA = sum(pl >= N // k for pl in pools)
                    eligC = sum(pl >= N for pl in pools)  # each of k parts >= N/k
                    if eligA < k or eligC < 1:
                        bad += 1
            s1[f"N{N}_k{k}"] = {"infeasible_partitions": bad, "of": len(DEVICES) * R}
            if N == 1000 and bad:
                fails.append(f"S1 primary cell infeasible: N={N} k={k}")
    checks["s1_eligibility"] = s1

    # S2 eligibility.
    s2 = {}
    for N in NS:
        for k in (1, 2, 4, 8):
            per_d = {}
            for d in DEVICES:
                pools = [s2_pool[c] for c in DEVICES if c != d]
                per_d[d] = {"A_eligible_devices": sum(pl >= N // k for pl in pools),
                            "C_eligible_devices": sum(pl >= N for pl in pools)}
            missing = [d for d in DEVICES if per_d[d]["A_eligible_devices"] < k or per_d[d]["C_eligible_devices"] < 1]
            s2[f"N{N}_k{k}"] = {"devices_with_missing_cells": missing}
            if N == 1000 and missing:
                fails.append(f"S2 primary cell infeasible: N={N} k={k}")
    checks["s2_eligibility"] = s2

    # Training-row volume per S1 model.
    tr = [sum(min(100000, n[t]) for t in p["train"]) for d in DEVICES for p in parts[d]]
    checks["s1_train_rows_min_max"] = [min(tr), max(tr)]

    (study / "configs").mkdir(exist_ok=True)
    (study / "configs" / "s1_partitions.json").write_text(json.dumps(parts, indent=1))
    checks["partitions_file"] = "configs/s1_partitions.json"
    checks["failures"] = fails
    checks["passed"] = not fails
    (study / "checkpoints").mkdir(exist_ok=True)
    (study / "checkpoints" / "step1_feasibility.json").write_text(json.dumps(checks, indent=1))
    print(json.dumps({k: checks[k] for k in ("eval_rows", "row_order_lag1_autocorr", "s1_eligibility",
                                              "s2_eligibility", "warn_alpha_0.001_min_expected_fa",
                                              "s1_train_rows_min_max", "failures", "passed")}, indent=0))
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
