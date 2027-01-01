"""Step 5 decision (protocol section 7, step5_plan.md) and descriptive summaries for every cell.

Writes results/decision.json (primary, applied mechanically) and results/step5_summary.csv
(per device and cell: mean |FPR-a|, signed, P(FPR>2a), macro recall, regret, dedup and unique-row variants).
Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/src/step5_decision.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep_lib as W  # noqa: E402
from common import DEVICES, RESULTS, write_json  # noqa: E402

PRIMARY = {"variant": "F100", "model": "AE", "scen": "S1", "rule": "R1", "N": 1000, "alpha": 0.01}


def per_device(df):
    df = df[df.eligible].copy()
    df["absdev"] = (df.fpr - df.alpha).abs()
    df["signed"] = df.fpr - df.alpha
    df["over2a"] = df.fpr > 2 * df.alpha
    df["rec_macro"] = df[["rec_gafgyt", "rec_mirai"]].mean(axis=1)
    df["absdev_dedup"] = (df.fpr_dedup - df.alpha).abs()
    keys = ["variant", "model", "scen", "rule", "N", "alpha", "arm", "k", "d"]
    return df.groupby(keys).agg(n_draws=("fpr", "size"), mean_absdev=("absdev", "mean"), mean_signed=("signed", "mean"),
                                p_over2a=("over2a", "mean"), mean_fpr=("fpr", "mean"), rec_macro=("rec_macro", "mean"),
                                regret_pp=("regret_pp", "mean"), mean_absdev_dedup=("absdev_dedup", "mean"),
                                recu_gafgyt=("recu_gafgyt", "mean"), recu_mirai=("recu_mirai", "mean")).reset_index()


def contrast(pd_, sel, arm1, k1, arm2, k2):
    s = pd_
    for k, v in sel.items():
        s = s[s[k] == v]
    a = s[(s.arm == arm1) & (s.k == k1)].set_index("d")
    c = s[(s.arm == arm2) & (s.k == k2)].set_index("d")
    devs = sorted(set(a.index) & set(c.index))
    D = np.array([a.loc[d, "mean_absdev"] - c.loc[d, "mean_absdev"] for d in devs])
    R = np.array([a.loc[d, "regret_pp"] - c.loc[d, "regret_pp"] for d in devs])
    return devs, D, R


def main():
    df = pd.read_csv(RESULTS / "step5_draws.csv.gz")
    pdv = per_device(df)
    pdv.to_csv(RESULTS / "step5_summary.csv", index=False)
    devs, D, R = contrast(pdv, PRIMARY, "A", 4, "C", 4)
    if devs != DEVICES:
        raise SystemExit(f"primary cell incomplete: devices {devs}")
    lo, hi = W.boot_median_ci(D, 10000, 13)
    dec = {"setting": {**PRIMARY, "k": 4, "contrast": "A4 - C4"},
           "D_d": dict(zip(map(str, devs), D.tolist())), "regret_diff_pp": dict(zip(map(str, devs), R.tolist())),
           "wilcoxon_one_sided_p": W.wilcoxon_less(D), "median_D": float(np.median(D)), "boot95_CI_median_D": [lo, hi],
           "n_negative": int((D < 0).sum()), "median_regret_diff_pp": float(np.median(R)),
           "decision": W.decide(D, float(np.median(R)))}
    # descriptive secondary contrasts (no decision)
    sec = {}
    for name, sel, c in [("A4_vs_base", PRIMARY, ("A", 4, "base", 1)), ("A4_vs_T1000", PRIMARY, ("A", 4, "T", 1000)),
                         ("A2_vs_C2", PRIMARY, ("A", 2, "C", 2))] + \
            [(f"A4_vs_C4_{v}_{m}_{s}_{ru}_N{N}_a{a}", {"variant": v, "model": m, "scen": s, "rule": ru, "N": N, "alpha": a},
              ("A", 4, "C", 4))
             for v, m, s in [("F100", "AE", "S1"), ("F100", "IF", "S1"), ("F100", "AE", "S2"), ("F100", "IF", "S2"),
                             ("F115", "AE", "S1"), ("F100_E30", "AE", "S1")]
             for ru in ("R1", "R2") for N, a in [(1000, 0.01), (5000, 0.01), (1000, 0.001), (5000, 0.001)]]:
        dv, Dd, Rr = contrast(pdv, sel, *c)
        if len(dv) >= 2:
            sec[name] = {"devices": dv, "n_negative": int((Dd < 0).sum()), "median_D": float(np.median(Dd)),
                         "p_one_sided": W.wilcoxon_less(Dd) if np.any(Dd != 0) else 1.0,
                         "median_regret_diff_pp": float(np.median(Rr))}
    dec["secondary_descriptive"] = sec
    write_json(RESULTS / "decision.json", dec)
    print(json.dumps({k: v for k, v in dec.items() if k != "secondary_descriptive"}, indent=1))


if __name__ == "__main__":
    main()
