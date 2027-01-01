"""Amendment 09: Test A (is device diversity better once both arms may set their level?) and Test B (row budget). Post hoc.

Uses saved scores, folds and thresholds only. Primary setting: F100, AE, S1, R1, N = 1,000, alpha = 1%.
Writes results/s10_level.json and results/s10_per_device.csv. Tested by tests/test_s10_level.py.
Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/src/s10_level.py
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep_lib as W  # noqa: E402

ALPHA = 0.01
GRID = np.array([10.0 ** ((i - 20) / 10) for i in range(41)])
ONE = 20
ARMS = {"A4": ("A", 4), "C4": ("C", 4), "k1": ("base", 1)}
NEED = {"N-BaIoT": 7, "UNSW": 17}


def sym(fpr, n_e, alpha=ALPHA):
    return np.abs(np.log10((np.asarray(fpr) + 1.0 / n_e) / alpha))


def fpr_grid(ev_sorted, taus, grid):
    t = np.outer(taus, grid)
    return (len(ev_sorted) - np.searchsorted(ev_sorted, t, side="right")) / len(ev_sorted)


def loo_c(E, grid):
    """Per device: index of the grid value with the lowest mean error over the OTHER devices; ties go to c closest to 1."""
    dist = np.abs(np.log10(grid))
    out = []
    for d in range(len(E)):
        m = np.delete(E, d, axis=0).mean(axis=0)
        cand = np.flatnonzero(m <= m.min() + 1e-12)
        out.append(int(cand[np.argmin(dist[cand])]))
    return np.array(out)


def wq(units, alpha):
    """Smallest score whose cumulative weight is at least 1 - alpha; every unit has the same total weight."""
    s = np.concatenate([np.asarray(u, dtype=np.float64) for u in units])
    w = np.concatenate([np.full(len(u), 1.0 / (len(units) * len(u))) for u in units])
    o = np.argsort(s, kind="stable")
    k = int(np.searchsorted(np.cumsum(w[o]), 1 - alpha - 1e-10, side="left"))
    return float(s[o][min(k, len(s) - 1)])


def decide(D, need):
    D = np.asarray(D)
    if not np.any(D != 0):
        return "not shown"
    if wilcoxon(D, alternative="less").pvalue < 0.05 and (D < 0).sum() >= need:
        return "diversity helps"
    if wilcoxon(D, alternative="greater").pvalue < 0.05 and (D > 0).sum() >= need:
        return "one device is better"
    return "not shown"


def _folds(ds):
    from common import STUDY
    if ds == "N-BaIoT":
        import folds as F
        return [(d, r, C, str(STUDY / "data/scores/F100" / f"AE_S1_{F.model_id(T)}.npz"), None)
                for d, r, T, C in F.s1_folds(F.s1_partitions())]
    import unsw_common as U
    return [(d, r, C, str(U.SCORES_U / "F100" / f"AE_S1_{U.model_id(T)}.npz"), [x for x in U.UDEV if x != d and x not in T])
            for d, r, T, C in U.folds(U.R_MAIN)]


def _draws(ds):
    from common import RESULTS
    if ds == "N-BaIoT":
        x = pd.read_csv(RESULTS / "step5_draws.csv.gz", float_precision="round_trip", low_memory=False)
        x = x[(x.variant == "F100") & (x.model == "AE") & (x.scen == "S1")]
    else:
        x = pd.read_csv(RESULTS / "s6_unsw_draws.csv.gz", float_precision="round_trip", low_memory=False)
        x = x[x.fset == "F100"]
    x = x[(x.N == 1000) & (x.alpha == ALPHA) & (x.rule == "R1") & x.eligible.astype(bool)]
    return {a: x[(x.arm == arm) & (x.k == k)] for a, (arm, k) in ARMS.items()}


def one_fold(job):
    from audit_lib import reserve_cut
    d, r, C, path, wide, taus, saved = job
    Z = np.load(path)
    b = Z[f"benign_{d}"]
    ev = np.sort(b[reserve_cut(len(b)):])
    out = {"d": d, "r": r, "n_e": len(ev), "fpr": {}, "rec": {}, "replay": 0.0}
    att = {f: np.sort(Z[f"attack_{d}_{f}"]) for f in ("gafgyt", "mirai") if f"attack_{d}_{f}" in Z.files}
    for a, t in taus.items():
        out["fpr"][a] = fpr_grid(ev, t, GRID)
        out["replay"] = max(out["replay"], float(np.abs(out["fpr"][a][:, ONE] - saved[a]).max()))
        out["rec"][a] = {f: fpr_grid(v, t, GRID).mean(axis=0) for f, v in att.items()}
    u = {c: Z[f"benign_{c}"] for c in (wide or C)}
    out["B1"] = W.rate_above(ev, wq([u[c] for c in C], ALPHA))
    out["B2"] = [W.rate_above(ev, W.tau_r1(u[c], ALPHA)) for c in C]
    out["B3"] = W.rate_above(ev, wq(list(u.values()), ALPHA)) if wide else None
    return out


def run(ds):
    dr = _draws(ds)
    grp = {a: dict(list(x.groupby(["d", "r"]))) for a, x in dr.items()}
    jobs = []
    for d, r, C, p, wide in _folds(ds):
        g = {a: grp[a][(d, r)] for a in ARMS if (d, r) in grp[a]}
        jobs.append((d, r, C, p, wide, {a: x.tau.to_numpy() for a, x in g.items()}, {a: x.fpr.to_numpy() for a, x in g.items()}))
    with ProcessPoolExecutor(12) as ex:
        R = list(ex.map(one_fold, jobs))
    devs = sorted({x["d"] for x in R})
    rows, res = [], {"dataset": ds, "devices": devs, "replay_max_abs_fpr": max(x["replay"] for x in R), "arms": {}}
    E, F, ne = {}, {}, {d: next(x["n_e"] for x in R if x["d"] == d) for d in devs}
    for a in ARMS:
        F[a] = {d: np.concatenate([x["fpr"][a] for x in R if x["d"] == d and a in x["fpr"]]) for d in devs}
        E[a] = np.array([sym(F[a][d], ne[d]).mean(axis=0) for d in devs])
    c = {a: loo_c(E[a], GRID) for a in ARMS}
    ix = np.arange(len(devs))
    err = {f"{a}_c1": E[a][:, ONE] for a in ARMS} | {f"{a}_own": E[a][ix, c[a]] for a in ARMS}
    fam = sorted({f for x in R for v in x["rec"].values() for f in v})
    for a in ARMS:
        for lab, cc in (("c1", np.full(len(devs), ONE)), ("own", c[a])):
            fs = [F[a][d][:, cc[i]] for i, d in enumerate(devs)]
            s = {"c": GRID[cc].tolist(), "grid_end": int(np.isin(cc, [0, 40]).sum()), "median_error": float(np.median(err[f"{a}_{lab}"])),
                 "median_mean_fpr": float(np.median([f.mean() for f in fs])), "median_share_below_half": float(np.median([(f < ALPHA / 2).mean() for f in fs])),
                 "median_share_above_2a": float(np.median([(f > 2 * ALPHA).mean() for f in fs])), "median_abs_err_pp": float(100 * np.median([np.abs(f - ALPHA).mean() for f in fs]))}
            for q in fam:
                v = [np.mean([x["rec"][a][q][cc[i]] for x in R if x["d"] == d]) for i, d in enumerate(devs) if any(q in x["rec"][a] for x in R if x["d"] == d)]
                s[f"median_recall_{q}"] = float(np.median(v))
            res["arms"][f"{a}_{lab}"] = s
            for i, d in enumerate(devs):
                rows.append(dict(dataset=ds, device=d, arm=a, level=lab, c=GRID[cc[i]], error=err[f"{a}_{lab}"][i], mean_fpr=fs[i].mean()))
    B = {"B1": [np.mean([sym(x["B1"], ne[d]) for x in R if x["d"] == d]) for d in devs], "B2": [np.mean([sym(x["B2"], ne[d]).mean() for x in R if x["d"] == d]) for d in devs]}
    BF = {"B1": [np.mean([x["B1"] for x in R if x["d"] == d]) for d in devs], "B2": [np.mean([x["B2"] for x in R if x["d"] == d]) for d in devs]}
    if R[0]["B3"] is not None:
        B["B3"] = [np.mean([sym(x["B3"], ne[d]) for x in R if x["d"] == d]) for d in devs]
        BF["B3"] = [np.mean([x["B3"] for x in R if x["d"] == d]) for d in devs]
    err["never"] = np.array([sym(0.0, ne[d]) for d in devs])

    def con(x, y):
        D = np.asarray(x) - np.asarray(y)
        lo, hi = W.boot_median_ci(D)
        return {"lower": int((D < 0).sum()), "n": len(D), "ties": int((D == 0).sum()), "median": float(np.median(D)), "ci": [lo, hi],
                "p_less": float(wilcoxon(D, alternative="less").pvalue) if np.any(D != 0) else 1.0, "D": D.tolist()}
    res["A1_A4own_vs_C4own"] = con(err["A4_own"], err["C4_own"]) | {"decision": decide(err["A4_own"] - err["C4_own"], NEED[ds])}
    res["A2_A4c1_vs_C4own"] = con(err["A4_c1"], err["C4_own"])
    res["A3_A4own_vs_k1own"] = con(err["A4_own"], err["k1_own"])
    res["A3_A4c1_vs_k1own"] = con(err["A4_c1"], err["k1_own"])
    res["replay_A4c1_vs_C4c1"] = con(err["A4_c1"], err["C4_c1"])
    res["never_alarm_median_error"] = float(np.median(err["never"]))
    res["never_alarm_lower_abs_error_than_A4"] = int(sum(np.abs(F["A4"][d][:, ONE] - ALPHA).mean() > ALPHA for d in devs))
    for k in B:
        res[k] = {"median_error": float(np.median(B[k])), "median_mean_fpr": float(np.median(BF[k])), "A4_vs": con(err["A4_c1"], B[k])}
        rows += [dict(dataset=ds, device=d, arm=k, level="c1", c=1.0, error=B[k][i], mean_fpr=BF[k][i]) for i, d in enumerate(devs)]
    return res, rows


def main():
    from common import RESULTS, write_json
    t0 = time.time()
    out, rows = {"amendment": "09", "alpha": ALPHA, "grid": GRID.tolist()}, []
    for ds in NEED:
        out[ds], r = run(ds)
        rows += r
        print(ds, round(time.time() - t0), "s", flush=True)
    both = [out[ds]["A1_A4own_vs_C4own"]["decision"] for ds in NEED]
    out["overall"] = "diversity helps beyond the threshold level" if both == ["diversity helps"] * 2 else "not claimed"
    write_json(RESULTS / "s10_level.json", out)
    pd.DataFrame(rows).to_csv(RESULTS / "s10_per_device.csv", index=False)


if __name__ == "__main__":
    main()
