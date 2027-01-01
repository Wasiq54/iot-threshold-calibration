"""Step 5 exit test: known-answer test, draw counts, arm composition from stored units, finite outcomes,
decision re-applied mechanically.

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/src/step5_check.py
Writes checkpoints/step5_check.json; exit 1 on any failure.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import folds as F  # noqa: E402
import sweep_lib as W  # noqa: E402
from common import CKPT, DEVICES, RESULTS, load_benign_clean, write_json  # noqa: E402
from step5_sweep import DRAWS_S1, DRAWS_S2, SETTINGS, cells  # noqa: E402


def main():
    fails, info = [], {}
    # 1. known-answer: R1 on i.i.d. scores, exact tail, for every setting
    r = np.random.default_rng(99)
    for N, a in SETTINGS:
        f = np.array([norm.sf(W.tau_r1(r.normal(size=N), a)) for _ in range(4000)])
        se = f.std() / math.sqrt(len(f))
        ok = a - 1 / (N + 1) - 3 * se <= f.mean() <= a + 3 * se
        info[f"known_answer_N{N}_a{a}"] = round(float(f.mean()), 6)
        if not ok:
            fails.append(f"known-answer failed N={N} a={a}: mean {f.mean():.6f}")

    df = pd.read_csv(RESULTS / "step5_draws.csv.gz")
    U = pd.read_csv(RESULTS / "step5_units.csv.gz")
    amd, parts = F.amendment(), F.s1_partitions()
    n = {d: len(load_benign_clean(d, "F100")) for d in DEVICES}

    # 2. draw counts per (variant, model, scen, d, arm, k, N, a) for R1
    r1 = df[df.rule == "R1"]
    cnt = r1.groupby(["variant", "model", "scen", "d", "arm", "k", "N", "alpha"]).size()
    exp_n = {"S1": DRAWS_S1 * 20, "S2": DRAWS_S2}
    bad = [k for k, v in cnt.items() if v != exp_n[k[2]]]
    if bad:
        fails.append(f"draw counts wrong in {len(bad)} cells, e.g. {bad[:2]}")
    exp_cells = sum(len(v["models"]) * sum(9 * len(SETTINGS) * len(cells(s)) for s in v["scenarios"]) for v in amd["variants"].values())
    if len(cnt) != exp_cells:
        fails.append(f"cells present {len(cnt)} != expected {exp_cells}")
    info["ineligible_draws"] = int((~df.eligible).sum())
    elig = df[df.eligible]
    num = ["tau", "fpr", "regret_pp"]
    if not np.isfinite(elig[["fpr", "regret_pp"]].to_numpy()).all() or elig.tau.isna().any():
        fails.append("non-finite outcomes")
    if ((elig.fpr < 0) | (elig.fpr > 1)).any():
        fails.append("FPR outside [0,1]")

    # 3. arm composition from stored units
    folds = {(d, r): (T, C) for d, r, T, C in F.s1_folds(parts)}
    viol = 0
    for (scen, d, rr, arm, k, N, a, draw), g in U.groupby(["scen", "d", "r", "arm", "k", "N", "alpha", "draw"]):
        devs, st, ln = g.device.tolist(), g.start.tolist(), g.length.tolist()
        if arm == "T":
            res_hi = F.benign_roles(n[d])["reserve"][1]
            ok = devs == [d] and ln == [k] and st[0] >= 0 and st[0] + k <= res_hi
        else:
            calib = folds[(d, rr)][1] if scen == "S1" else [c for c in DEVICES if c != d]
            pool = (lambda c: (0, n[c])) if scen == "S1" else (lambda c: F.benign_roles(n[c])["s2_pool"])
            kk = 1 if arm == "base" else k
            inside = all(pool(c)[0] <= s and s + m <= pool(c)[1] for c, s, m in zip(devs, st, ln))
            ok = len(devs) == kk and all(c in calib for c in devs) and all(m == N // kk for m in ln) and inside
            if arm in ("A", "base"):
                ok = ok and len(set(devs)) == kk
            if arm == "C":
                lo, hi = pool(devs[0])
                L = hi - lo
                ok = ok and len(set(devs)) == 1 and all(lo + (j * L) // k <= s and s + N // k <= lo + ((j + 1) * L) // k
                                                         for j, s in enumerate(st))
            ok = ok and d not in devs
        viol += not ok
    info["units_checked_draws"] = int(U.groupby(["scen", "d", "r", "arm", "k", "N", "alpha", "draw"]).ngroups)
    if viol:
        fails.append(f"arm composition violated in {viol} draws")

    # 4. decision re-applied mechanically
    dec = json.loads((RESULTS / "decision.json").read_text())
    D = np.array([dec["D_d"][str(d)] for d in DEVICES])
    if W.decide(D, dec["median_regret_diff_pp"]) != dec["decision"]:
        fails.append("decision does not follow the rule")
    info["decision"] = dec["decision"]
    res = {"passed": not fails, "failures": fails, **info}
    write_json(CKPT / "step5_check.json", res)
    print(json.dumps(res, indent=1))
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
