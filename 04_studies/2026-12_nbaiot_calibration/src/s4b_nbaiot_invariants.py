"""Step 4b evidence: feature-definition invariants measured on the raw N-BaIoT benign CSVs (all rows, 9 devices).

They define the N-BaIoT-compatible extractor fe_dpkt.py v2 (each one is also a known-answer test in tests/test_s4b.py).
Output: results/s4b_nbaiot_invariants.json (share of rows meeting each invariant, per device and lambda).
Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/src/s4b_nbaiot_invariants.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "02_datasets" / "downloads" / "nbaiot" / "extracted"
OUT = Path(__file__).resolve().parents[1] / "results" / "s4b_nbaiot_invariants.json"
LS = ["L5", "L3", "L1", "L0.1", "L0.01"]


def close(a, b):
    return np.isclose(a, b, rtol=1e-6, atol=1e-9)


def clean(g):
    rc = lambda a, b: np.isclose(a, b, rtol=1e-5, atol=0)  # noqa: E731
    e = rc(g("HH_magnitude"), g("HH_mean")) & (g("HH_std") > 1)  # 2D partner empty (magnitude == mean)
    same = e & rc(g("HH_weight"), g("H_weight")) & rc(g("HH_mean"), g("H_mean"))
    return {"I9b_n_partner_empty": int(e.sum()),
            "I9b_radius_eq_std2_partner_empty": float(rc(g("HH_radius")[e], g("HH_std")[e] ** 2).mean()) if e.any() else None,
            "I9b_radius_eq_std_partner_empty": float(rc(g("HH_radius")[e], g("HH_std")[e]).mean()) if e.any() else None,
            "I7b_n_clean": int(same.sum()),
            "I7b_HHstd_eq_sqrtHvar_clean": float(rc(g("HH_std")[same], np.sqrt(g("H_variance")[same])).mean()) if same.any() else None,
            "I7b_HHstd_eq_Hvar_clean": float(rc(g("HH_std")[same], g("H_variance")[same]).mean()) if same.any() else None}


res = {"source": "N-BaIoT benign CSVs (UCI copy), all rows, float64", "devices": {}}
for dev in range(1, 10):
    d = pd.read_csv(RAW / f"{dev}.benign.csv", dtype=np.float64)
    r = {"rows": len(d)}
    for L in LS:
        g = lambda c: d["{}_{}_{}".format(c.rsplit("_", 1)[0], L, c.rsplit("_", 1)[1])].to_numpy()  # "HH_weight" -> "HH_L5_weight"  # noqa: E731
        same = close(g("HH_weight"), g("H_weight"))  # channel carries all of the source's traffic
        r[L] = {
            "I1_H_eq_MI_all3": float((close(g("H_weight"), g("MI_dir_weight")) & close(g("H_mean"), g("MI_dir_mean"))
                                      & close(g("H_variance"), g("MI_dir_variance"))).mean()),
            "I3_HHw_eq_HHjitw": float(close(g("HH_weight"), g("HH_jit_weight")).mean()),
            "I4_HHw_le_Hw": float((g("HH_weight") <= g("H_weight") * (1 + 1e-9) + 1e-12).mean()),
            "I4_HHw_lt_Hw_strict": float((g("HH_weight") < g("H_weight") * (1 - 1e-6)).mean()),
            "I5_HpHpw_le_HHw": float((g("HpHp_weight") <= g("HH_weight") * (1 + 1e-9) + 1e-12).mean()),
            "I7_rows_channel_eq_source": int(same.sum()),
            "I7_HHstd2_eq_Hvar_on_those": float(close(g("HH_std")[same] ** 2, g("H_variance")[same]).mean()) if same.any() else None,
            "I7_HHmean_eq_Hmean_on_those": float(close(g("HH_mean")[same], g("H_mean")[same]).mean()) if same.any() else None,
            "I8_magnitude_ge_mean": float((g("HH_magnitude") >= g("HH_mean") * (1 - 1e-9) - 1e-9).mean()),
            "I9_radius_ge_std2": float((g("HH_radius") >= g("HH_std") ** 2 * (1 - 1e-6) - 1e-9).mean()),
            # well-conditioned rows (I7 above is ill-conditioned: var = CF2/w - mean^2 cancels): partner empty, spread > 1
            **clean(g),
        }
    res["devices"][str(dev)] = r
    print(dev, r["rows"], {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r["L1"].items()})

keys = [k for k in res["devices"]["1"]["L1"] if "_n_" not in k and not k.startswith("I7_rows")]
res["note"] = "I7 and I9 are ill-conditioned; I7b and I9b use well-conditioned rows. *_eq_std_* / *_eq_Hvar_* are the rejected alternatives (expected ~0)."
res["min_over_devices_and_lambdas"] = {k: min(res["devices"][dv][L][k] for dv in res["devices"] for L in LS
                                             if res["devices"][dv][L][k] is not None) for k in keys}
OUT.write_text(json.dumps(res, indent=1))
print("MIN over devices and lambdas:", json.dumps(res["min_over_devices_and_lambdas"], indent=0))
