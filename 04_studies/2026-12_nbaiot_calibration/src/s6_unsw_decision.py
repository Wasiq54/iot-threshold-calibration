"""Step 6 UNSW replication decision (amendment 02 §5, applied mechanically) and secondary analyses (§6, descriptive).

Primary: F100, AE, R1, N = 1000, alpha = 0.01, A4 vs C4. D_d = mean|FPR - a| over A4 draws - same over C4 draws.
Replicates: exact one-sided Wilcoxon p < 0.05 and D_d < 0 on >= 17/25. Does not replicate: D_d < 0 on <= 12/25.
Otherwise inconclusive. Ties count as not lower. Effect: median D_d, bootstrap 95% CI (10,000 resamples, seed 13).
Writes results/decision_unsw.json and results/s6_unsw_summary.csv. Tested by tests/test_s6.py.

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/src/s6_unsw_decision.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep_lib as W  # noqa: E402
import unsw_common as U  # noqa: E402
from audit_lib import reserve_cut  # noqa: E402
from common import RESULTS, write_json  # noqa: E402

PRIMARY = {"fset": "F100", "rule": "R1", "N": 1000, "alpha": 0.01}


def p_exact(D):
    D = np.asarray(D, dtype=np.float64)
    return float(wilcoxon(D, alternative="less", method="exact").pvalue) if np.any(D != 0) else 1.0


def decide_unsw(D):
    D = np.asarray(D, dtype=np.float64)
    neg, p = int((D < 0).sum()), p_exact(D)
    dec = "replicates" if (p < 0.05 and neg >= 17) else ("does_not_replicate" if neg <= 12 else "inconclusive")
    return {"n_negative": neg, "n": int(len(D)), "p_exact": p, "decision": dec}


def sym_err(fpr, n_e, alpha):
    return float(abs(np.log10((fpr + 1.0 / n_e) / alpha)))


def partition_stats(df):
    """df: one row per draw with columns d, r, arm (A or C), absdev. Per device: D, partition sign count, MC s.e."""
    m = df.groupby(["d", "r", "arm"]).absdev.mean().unstack("arm")
    diff = (m["A"] - m["C"]).rename("diff").reset_index()
    out = {}
    for d, g in diff.groupby("d"):
        x = g["diff"].to_numpy()
        out[int(d)] = {"D": float(x.mean()), "n_part_neg": int((x < 0).sum()), "n_part": int(len(x)),
                       "mc_se": float(x.std(ddof=1) / np.sqrt(len(x)))}
    return out


def brand_means(D, brands):
    out, used = {}, set()
    for b, devs in brands.items():
        out[b] = float(np.mean([D[i] for i in devs]))
        used |= set(devs)
    out.update({str(i): float(v) for i, v in D.items() if i not in used})
    return out


def outside_cluster(D, cluster):
    """Amendment 04: primary contrast over the test devices outside the dependence cluster (descriptive)."""
    devs = sorted(i for i in D if i not in set(cluster))
    x = np.array([D[i] for i in devs], dtype=np.float64)
    neg = int((x < 0).sum())
    return {"devices": devs, "n": len(devs), "n_negative": neg, "share_negative": neg / len(devs),
            "median_D": float(np.median(x)), "p_exact": p_exact(x)}


def sel(df, **kw):
    for k, v in kw.items():
        df = df[df[k] == v]
    return df


def contrast(pdv, s, arm1, k1, arm2, k2, col="mean_absdev"):
    a = sel(pdv, **s, arm=arm1, k=k1).set_index("d")[col]
    c = sel(pdv, **s, arm=arm2, k=k2).set_index("d")[col]
    devs = sorted(set(a.index) & set(c.index))
    return devs, np.array([a[d] - c[d] for d in devs])


def main():
    df = pd.read_csv(RESULTS / "s6_unsw_draws.csv.gz")
    n_e = {}
    for fset, _ in U.SENS_FSETS:
        for i in U.UDEV:
            n = len(U.load_unsw_clean(i, fset))
            n_e[(fset, i)] = n - reserve_cut(n)
    inel = df[~df.eligible]
    df = df[df.eligible].copy()
    df["absdev"] = (df.fpr - df.alpha).abs()
    df["signed"] = df.fpr - df.alpha
    df["over2a"] = df.fpr > 2 * df.alpha
    df["sym"] = [sym_err(f, n_e[(fs, d)], a) for f, fs, d, a in zip(df.fpr, df.fset, df.d, df.alpha)]
    keys = ["fset", "rule", "N", "alpha", "arm", "k", "d"]
    pdv = df.groupby(keys).agg(n_draws=("fpr", "size"), mean_absdev=("absdev", "mean"), mean_signed=("signed", "mean"),
                               p_over2a=("over2a", "mean"), mean_sym=("sym", "mean"), mean_fpr=("fpr", "mean"),
                               median_tau=("tau", "median")).reset_index()
    pdv.to_csv(RESULTS / "s6_unsw_summary.csv", index=False)

    devs, D = contrast(pdv, PRIMARY, "A", 4, "C", 4)
    if devs != U.UDEV:
        raise SystemExit(f"primary cell incomplete: devices {devs}")
    lo, hi = W.boot_median_ci(D, 10000, 13)
    prim = sel(df, **PRIMARY)
    prim = prim[prim.k == 4]
    ps = partition_stats(prim[prim.arm.isin(["A", "C"])][["d", "r", "arm", "absdev"]])
    dec = {"setting": {**PRIMARY, "model": "AE", "k": 4, "contrast": "A4 - C4", "dataset": "UNSW-IoTraffic"},
           "D_d": {str(d): float(x) for d, x in zip(devs, D)}, "median_D": float(np.median(D)), "boot95_CI_median_D": [lo, hi],
           **decide_unsw(D), "n_ineligible_draws": int(len(inel)),
           "draws_per_device_arm": {f"{d}{a}": int(sel(pdv, **PRIMARY, arm=a, k=4, d=d).n_draws.iloc[0]) for d in devs for a in "AC"}}
    sec = {}
    for fset, R in U.SENS_FSETS:
        for rule in ("R1", "R2"):
            for N, a in [(1000, 0.01), (5000, 0.01), (1000, 0.001), (5000, 0.001)]:
                s = {"fset": fset, "rule": rule, "N": N, "alpha": a}
                dv, Dd = contrast(pdv, s, "A", 4, "C", 4)
                if len(dv) >= 2:
                    sec[f"A4_vs_C4_{fset}_{rule}_N{N}_a{a}"] = {"n_negative": int((Dd < 0).sum()), "n": len(dv),
                                                                "median_D": float(np.median(Dd)), "p_exact": p_exact(Dd)}
    for name, c in [("A4_vs_base", ("A", 4, "base", 1)), ("A4_vs_T1000", ("A", 4, "T", 1000)), ("A2_vs_C2", ("A", 2, "C", 2)),
                    ("A4_vs_T300", ("A", 4, "T", 300)), ("A4_vs_T100", ("A", 4, "T", 100))]:
        dv, Dd = contrast(pdv, PRIMARY, *c)
        sec[name] = {"n_negative": int((Dd < 0).sum()), "n": len(dv), "median_D": float(np.median(Dd)), "p_exact": p_exact(Dd)}
    for col in ("mean_sym", "mean_signed", "p_over2a"):
        dv, Dd = contrast(pdv, PRIMARY, "A", 4, "C", 4, col)
        sec[f"A4_vs_C4_{col}"] = {"n_negative": int((Dd < 0).sum()), "median_diff": float(np.median(Dd)),
                                  "per_device": {str(d): float(x) for d, x in zip(dv, Dd)}}
    dv, Dt = contrast(pdv, PRIMARY, "A", 4, "C", 4, "median_tau")
    sec["mechanism_tau_A4_minus_C4"] = {"n_tau_A4_higher": int((Dt > 0).sum()), "n": len(dv),
                                        "spearman_D_vs_tau_diff": float(spearmanr(D, Dt).statistic)}
    sec["partition_level"] = ps
    sec["mc_se_max"] = max(v["mc_se"] for v in ps.values())
    bm = brand_means(dict(zip(devs, D.tolist())), {b: [i for i in U.UDEV if U.UNAME[i] in names]
                                                   for b, names in U.CFG["brands"].items()})
    Db = np.array(list(bm.values()))
    sec["brand_level"] = {"groups": len(bm), "n_negative": int((Db < 0).sum()), "p_exact": p_exact(Db), "means": bm}
    sec["outside_dependence_cluster"] = {**outside_cluster(dict(zip(devs, D.tolist())), U.CLUSTER),
                                         "cluster": U.CLUSTER, "partner_matrix": "results/s4b_traffic_scan.json"}
    dec["secondary_descriptive"] = sec
    write_json(RESULTS / "decision_unsw.json", dec)
    print(json.dumps({k: v for k, v in dec.items() if k not in ("secondary_descriptive", "draws_per_device_arm")}, indent=1))


if __name__ == "__main__":
    main()
