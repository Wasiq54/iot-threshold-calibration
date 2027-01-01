"""Step 5 sweep (see ../step5_plan.md): calibration draws for every cell, thresholds R1/R2, outcomes.

Writes results/step5_draws.csv.gz (one row per draw x rule x model x variant) and
results/step5_units.csv.gz (the units of every draw; draws do not depend on model or rule).
Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/src/step5_sweep.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_lib as AL  # noqa: E402
import folds as F  # noqa: E402
import sweep_lib as W  # noqa: E402
from common import DEVICES, RESULTS, STUDY, load_attack_fset, load_benign_clean  # noqa: E402

SETTINGS = [(1000, 0.01), (5000, 0.01), (1000, 0.001), (5000, 0.001)]
NT = (100, 300, 1000)
DRAWS_S1, DRAWS_S2 = 25, 500
SCORES = STUDY / "data" / "scores"


def cells(scen):
    ks = (2, 4) if scen == "S1" else (2, 4, 8)
    return [("base", 1)] + [(a, k) for a in ("A", "C") for k in ks] + [("T", n) for n in NT]


def masks(fset):
    """dedup-T eval masks and unique-row recall masks for a feature set."""
    ev_keep, uniq = {}, {}
    for d in DEVICES:
        B = load_benign_clean(d, fset)
        ro = F.benign_roles(len(B))
        ev_keep[d] = ~AL.overlap_mask(B[slice(*ro["reserve"])], B[slice(*ro["eval"])])
        Xa, meta = load_attack_fset(d, fset)
        uniq[d] = {}
        for fam, idx in F.recall_index(meta, d).items():
            rows, seen = AL._rows(Xa[idx]), set()
            m = np.zeros(len(idx), bool)
            for i, x in enumerate(rows):
                if x not in seen:
                    seen.add(x)
                    m[i] = True
            uniq[d][fam] = m
    return ev_keep, uniq


def test_side(Z, d, n_d, ev_keep, uniq):
    ro = F.benign_roles(n_d)
    b = Z[f"benign_{d}"]
    ev = b[slice(*ro["eval"])]
    fams = sorted(k.split("_")[2] for k in Z.files if k.startswith(f"attack_{d}_"))
    t = {"ev": np.sort(ev), "ev_dedup": np.sort(ev[ev_keep[d]]), "reserve": b[slice(*ro["reserve"])], "fams": fams,
         "att": {f: np.sort(Z[f"attack_{d}_{f}"]) for f in fams},
         "att_u": {f: np.sort(Z[f"attack_{d}_{f}"][uniq[d][f]]) for f in fams}, "oracle": {}}
    for _, a in SETTINGS:
        tau = W.tau_oracle(ev, a)
        t["oracle"][a] = (tau, np.mean([W.rate_above(t["att"][f], tau) for f in fams]))
    return t


def outcomes(t, tau, a, arm):
    rec = {f: W.rate_above(t["att"][f], tau) for f in t["fams"]}
    out = {"tau": tau, "fpr": W.rate_above(t["ev"], tau),
           "fpr_dedup": W.rate_above(t["ev_dedup"], tau) if arm == "T" else np.nan,
           "rec_gafgyt": rec.get("gafgyt", np.nan), "rec_mirai": rec.get("mirai", np.nan),
           "recu_gafgyt": W.rate_above(t["att_u"]["gafgyt"], tau) if "gafgyt" in t["fams"] else np.nan,
           "recu_mirai": W.rate_above(t["att_u"]["mirai"], tau) if "mirai" in t["fams"] else np.nan}
    out["regret_pp"] = 100 * (t["oracle"][a][1] - np.mean(list(rec.values())))
    return out


def sweep_fold(rows, units, tag, Z, scen, d, r, calib, pools_rng, n_d, ev_keep, uniq, record_units):
    t = test_side(Z, d, n_d, ev_keep, uniq)
    pool_scores = {c: Z[f"benign_{c}"] for c in calib}
    nreps = DRAWS_S1 if scen == "S1" else DRAWS_S2
    sc = 1 if scen == "S1" else 2
    for N, a in SETTINGS:
        for arm, k in cells(scen):
            rng = W.rng_for(sc, d, r, W.ARM_CODE[arm], k, N, a, 0)
            for i in range(nreps):
                if arm == "T":
                    un = W.draw_units(rng, "T", k, k, [d], {d: (0, len(t["reserve"]))})
                    src = {d: t["reserve"]}
                else:
                    un = W.draw_units(rng, arm, k, N, list(calib), pools_rng)
                    src = pool_scores
                if un is None:
                    rows.append({**tag, "scen": scen, "d": d, "r": r, "arm": arm, "k": k, "N": N, "alpha": a,
                                 "rule": "R1", "draw": i, "eligible": False})
                    continue
                parts = [src[c][s:s + m] for c, s, m in un]
                if record_units:
                    units += [(scen, d, r, arm, k, N, a, i, j, c, s, m) for j, (c, s, m) in enumerate(un)]
                rules = [("R1", W.tau_r1(np.concatenate(parts), a))]
                if arm in ("A", "C"):
                    rules.append(("R2", W.tau_r2(parts, a)))
                for rule, tau in rules:
                    rows.append({**tag, "scen": scen, "d": d, "r": r, "arm": arm, "k": k, "N": N, "alpha": a,
                                 "rule": rule, "draw": i, "eligible": True, **outcomes(t, tau, a, arm)})


def main():
    t0 = time.time()
    amd, parts = F.amendment(), F.s1_partitions()
    rows, units, mask_cache = [], [], {}
    v0 = next(iter(amd["variants"]))
    rec_key = (v0, amd["variants"][v0]["models"][0])   # units recorded once (draws do not depend on model/variant)
    for vname, v in amd["variants"].items():
        if v["fset"] not in mask_cache:
            mask_cache[v["fset"]] = masks(v["fset"])
        ev_keep, uniq = mask_cache[v["fset"]]
        n = {d: len(load_benign_clean(d, v["fset"])) for d in DEVICES}
        for model in v["models"]:
            for scen in v["scenarios"]:
                tag = {"variant": vname, "model": model}
                first = (vname, model) == rec_key
                if scen == "S1":
                    for d, r, T, C in F.s1_folds(parts):
                        Z = np.load(SCORES / vname / f"{model}_S1_{F.model_id(T)}.npz")
                        pools = {c: (0, n[c]) for c in C}
                        sweep_fold(rows, units, tag, Z, "S1", d, r, C, pools, n[d], ev_keep, uniq, first)
                else:
                    for d in DEVICES:
                        Z = np.load(SCORES / vname / f"{model}_S2_d{d}.npz")
                        calib = [c for c in DEVICES if c != d]
                        pools = {c: F.benign_roles(n[c])["s2_pool"] for c in calib}
                        sweep_fold(rows, units, tag, Z, "S2", d, 0, calib, pools, n[d], ev_keep, uniq, first)
                print(vname, model, scen, len(rows), round(time.time() - t0), flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "step5_draws.csv.gz", index=False)
    pd.DataFrame(units, columns=["scen", "d", "r", "arm", "k", "N", "alpha", "draw", "unit", "device", "start", "length"]
                 ).to_csv(RESULTS / "step5_units.csv.gz", index=False)
    print("done", len(rows), len(units), round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
