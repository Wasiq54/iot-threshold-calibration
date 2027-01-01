"""Amendment 10 section 1: every UNSW-IoTraffic contrast in every setting with a bootstrap interval (saved per-device means only).

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/src/s11_unsw_contrasts.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep_lib as W  # noqa: E402
from common import RESULTS, write_json  # noqa: E402
from s6_unsw_decision import contrast, p_exact  # noqa: E402

PAIRS = [("A", 2, "C", 2), ("A", 4, "C", 4), ("A", 4, "base", 1), ("A", 4, "T", 100), ("A", 4, "T", 300), ("A", 4, "T", 1000)]


def table(pdv):
    rows = []
    for _, g in pdv[["fset", "rule", "N", "alpha"]].drop_duplicates().iterrows():
        s = dict(g)
        for a1, k1, a2, k2 in PAIRS:
            devs, D = contrast(pdv, s, a1, k1, a2, k2)
            if len(devs) < 2:
                continue
            lo, hi = W.boot_median_ci(D, 10000, 13)
            rows.append({**s, "contrast": f"{a1}{k1}-{a2}{k2}", "n": len(devs), "n_negative": int((D < 0).sum()),
                         "median_D": float(np.median(D)), "ci_lo": lo, "ci_hi": hi, "p_exact_nominal": p_exact(D)})
    return pd.DataFrame(rows)


def compare(t, dec):
    """Every value already published in decision_unsw.json must be reproduced exactly."""
    def row(fset, rule, N, alpha, c):
        r = t[(t.fset == fset) & (t.rule == rule) & (t.N == N) & (t.alpha == alpha) & (t.contrast == c)]
        assert len(r) == 1, (fset, rule, N, alpha, c)
        return r.iloc[0]
    out = {}
    p = row("F100", "R1", 1000, 0.01, "A4-C4")
    out["primary_with_ci"] = bool([p.median_D, p.ci_lo, p.ci_hi, p.p_exact_nominal, p.n_negative] ==
                                  [dec["median_D"], *dec["boot95_CI_median_D"], dec["p_exact"], dec["n_negative"]])
    names = {"A4_vs_base": "A4-base1", "A4_vs_T1000": "A4-T1000", "A2_vs_C2": "A2-C2", "A4_vs_T300": "A4-T300", "A4_vs_T100": "A4-T100"}
    for k, v in dec["secondary_descriptive"].items():
        if k in names:
            r = row("F100", "R1", 1000, 0.01, names[k])
        elif k.startswith("A4_vs_C4_F"):
            f, rule, N, a = k[len("A4_vs_C4_"):].split("_")
            r = row(f, rule, int(N[1:]), float(a[1:]), "A4-C4")
        else:
            continue
        out[k] = bool([r.n_negative, r.n, r.median_D, r.p_exact_nominal] == [v["n_negative"], v["n"], v["median_D"], v["p_exact"]])
    return out


if __name__ == "__main__":
    t = table(pd.read_csv(RESULTS / "s6_unsw_summary.csv", float_precision="round_trip"))
    # round_trip: the default CSV parser can change the last digit, which would break the exact check.
    chk = compare(t, json.loads((RESULTS / "decision_unsw.json").read_text()))
    t.to_csv(RESULTS / "s11_unsw_contrasts.csv", index=False)
    write_json(RESULTS / "s11_unsw_contrasts_check.json", {"rows": len(t), "checks": chk, "passed": all(chk.values())})
    print(len(t), "rows;", sum(chk.values()), "of", len(chk), "known values reproduced exactly;",
          "not exact:", [k for k, v in chk.items() if not v])
