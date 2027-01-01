"""Amendment 08 (2026-12-16): two planned secondary outcomes (protocol §1) that were never summarised. Descriptive.

1. Worst device: per dataset and arm (k=1 baseline, A4, C4, T1000), the held-out device with the largest
   E_d = mean over eligible draws of |FPR - alpha|, primary setting.
2. Recall per botnet family (N-BaIoT): per device, mean recall over eligible draws under A4 and C4; per family the
   median over devices of recall(A4) - recall(C4) in pp and the number of devices with lower recall under A4.
3. Replay: E_d(A4) - E_d(C4) must equal D_d of results/decision.json and results/decision_unsw.json (1e-12).

Reads frozen results only (no new draws, models or scores). Writes results/s8_secondary_outcomes.json.
Tested by tests/test_s8_secondary.py (written first).

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/src/s8_secondary.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, sha256, write_json  # noqa: E402

ALPHA, N = 0.01, 1000
ARMS = {"base1": ("base", 1), "A4": ("A", 4), "C4": ("C", 4), "T1000": ("T", 1000)}
FAMILIES = ("gafgyt", "mirai")
OUT = RESULTS / "s8_secondary_outcomes.json"
NOTE = ("Amendment 08: planned secondary outcomes (protocol §1), summarised as fixed in the amendment before computing. "
        "Descriptive; no tests; cannot change the Step 5 or Step 6 decisions. Errors and recall differences in percentage points.")


def device_error(df, alpha=ALPHA):
    """{(arm, k): {d: mean over eligible draws of |fpr - alpha|}} (d keeps its type from the input)."""
    e = df[df["eligible"].astype(bool)]
    out = {}
    for (arm, k, d), g in e.groupby(["arm", "k", "d"], sort=True):
        out.setdefault((arm, int(k)), {})[d] = float(np.mean(np.abs(g["fpr"].to_numpy(dtype=float) - alpha)))
    return out


def worst_device(errs):
    """Device with the largest error; ties go to the lowest index. error_pp = 100 * error."""
    d = sorted(errs, key=lambda x: (-errs[x], x))[0]
    return {"device": d, "error_pp": 100.0 * errs[d]}


def family_recall(df):
    """Per family: devices with rows, median over devices of recall(A4) - recall(C4) in pp, devices lower under A4."""
    e = df[df["eligible"].astype(bool)]
    res = {}
    for fam in FAMILIES:
        col = f"rec_{fam}"
        per = {}
        for arm in ("A", "C"):
            g = e[(e["arm"] == arm) & (e["k"] == 4)].groupby("d")[col].mean()
            per[arm] = g
        diffs = {}
        for d in sorted(set(per["A"].index) & set(per["C"].index)):
            a, c = per["A"][d], per["C"][d]
            if np.isfinite(a) and np.isfinite(c):
                diffs[d] = 100.0 * (float(a) - float(c))
        v = np.array(list(diffs.values()))
        res[fam] = {"n_devices": len(diffs), "median_diff_pp": float(np.median(v)) if len(v) else None,
                    "n_lower_A4": int((v < 0).sum()), "per_device_diff_pp": {str(k): diffs[k] for k in diffs}}
    return res


def _primary_nbaiot():
    p = RESULTS / "step5_draws.csv.gz"
    df = pd.read_csv(p)
    m = ((df.variant == "F100") & (df.model == "AE") & (df.scen == "S1") & (df.rule == "R1")
         & (df.N == N) & (df.alpha == ALPHA))
    return df[m].copy(), p


def _primary_unsw():
    p = RESULTS / "s6_unsw_draws.csv.gz"
    df = pd.read_csv(p)
    m = (df.fset == "F100") & (df.rule == "R1") & (df.N == N) & (df.alpha == ALPHA)
    return df[m].copy(), p


def compute():
    out = {"note": NOTE, "setting": {"variant": "F100", "model": "AE", "scen": "S1", "rule": "R1", "N": N, "alpha": ALPHA},
           "inputs_sha256": {}, "worst_device": {}, "replay": {}}
    for ds, loader in (("nbaiot", _primary_nbaiot), ("unsw", _primary_unsw)):
        df, path = loader()
        out["inputs_sha256"][path.name] = sha256(path)
        E = device_error(df)
        out["worst_device"][ds] = {name: {"device": str(w["device"]), "error_pp": w["error_pp"]}
                                   for name, key in ARMS.items() for w in [worst_device(E[key])]}
        out["replay"][ds] = {str(d): E[("A", 4)][d] - E[("C", 4)][d] for d in E[("A", 4)]}
        if ds == "nbaiot":
            out["family_recall_A4_minus_C4"] = family_recall(df)
    return out


def main():
    if OUT.exists():
        sys.exit(f"{OUT.name} exists: never overwrite; move it to results/_superseded/ first")
    out = compute()
    for ds, dec in (("nbaiot", "decision.json"), ("unsw", "decision_unsw.json")):
        ref = json.loads((RESULTS / dec).read_text())["D_d"]
        bad = [d for d in ref if abs(out["replay"][ds][d] - ref[d]) > 1e-12] + [d for d in out["replay"][ds] if d not in ref]
        if bad:
            sys.exit(f"replay mismatch {ds}: {bad}")
        out["replay"][ds + "_max_abs_diff"] = max(abs(out["replay"][ds][d] - ref[d]) for d in ref)
    write_json(OUT, out)
    print(json.dumps({"worst_device": out["worst_device"],
                      "family": {f: {k: v for k, v in r.items() if k != "per_device_diff_pp"}
                                 for f, r in out["family_recall_A4_minus_C4"].items()}}, indent=1))


if __name__ == "__main__":
    main()
