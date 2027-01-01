"""Step 6 N-BaIoT analyses (amendment 03 §§1-3). Descriptive; none changes the Step 5 primary decision.

§1 pre-planned secondary contrasts (from step5_summary.csv); §2 R3 seed replay (same draws, new score files), R5 device
descriptors, capped-model exclusion; §3 post-hoc items (b)-(g), labelled exploratory.
Writes results/s6_nbaiot.json and results/s6_nbaiot_contrasts.csv. Tested by tests/test_s6.py.

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/src/s6_nbaiot.py [--skip-seeds]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import folds as F  # noqa: E402
import sweep_lib as W  # noqa: E402
from audit_lib import reserve_cut  # noqa: E402
from common import DEVICES, FEATURE_SETS, FEATURES, RESULTS, STUDY, load_benign_clean, write_json  # noqa: E402

DEVICE_INFO = {1: ("doorbell", "Danmini"), 2: ("thermostat", "Ecobee"), 3: ("doorbell", "Ennio"), 4: ("monitor", "Philips"),
               5: ("camera", "Provision"), 6: ("camera", "Provision"), 7: ("camera", "Samsung"), 8: ("camera", "SimpleHome"),
               9: ("camera", "SimpleHome")}
PRIMARY = {"variant": "F100", "model": "AE", "scen": "S1", "rule": "R1", "N": 1000, "alpha": 0.01}
GKEYS = ["variant", "model", "scen", "rule", "N", "alpha"]


def contrast_stats(D, R=None):
    D = np.asarray(D, dtype=np.float64)
    lo, hi = W.boot_median_ci(D, 10000, 13)
    out = {"n": int(len(D)), "n_negative": int((D < 0).sum()), "median_D": float(np.median(D)), "ci95": [lo, hi],
           "p_nominal": W.wilcoxon_less(D) if np.any(D != 0) else 1.0}
    if R is not None:
        out["median_regret_diff_pp"] = float(np.median(R))
    return out


def vendor_subsets():
    return [[d for d in DEVICES if d not in (a, b)] for a in (5, 6) for b in (8, 9)]


def capped_models(variant="F100"):
    out = []
    for p in sorted((STUDY / "data" / "scores" / variant).glob("AE_S1_*.json")):
        j = json.loads(p.read_text())
        if j["log"]["epochs"] >= j["job"]["max_epochs"]:
            out.append(p.name[len("AE_S1_"):-len(".json")])
    return out


def paired_eligible_D(df):
    """S2 draws (r = 0): per device, D over draw indices eligible in both arms A and C."""
    out = {}
    for d, g in df.groupby("d"):
        a = g[(g.arm == "A") & g.eligible].set_index("draw").absdev
        c = g[(g.arm == "C") & g.eligible].set_index("draw").absdev
        both = sorted(set(a.index) & set(c.index))
        if both:
            out[int(d)] = float(a[both].mean() - c[both].mean())
    return out


def paired_groups(part):
    """(e) groups for the eligible-only A-vs-C subset: S2 partial cells of arms A/C only (k = 1 has only the base arm,
    so it has no A-vs-C contrast), one row per (group, k)."""
    p = part[(part.scen == "S2") & part.arm.isin(["A", "C"])]
    return p[GKEYS + ["k"]].drop_duplicates().reset_index(drop=True)


def sel(df, s):
    for k, v in s.items():
        df = df[df[k] == v]
    return df


def per_dev(summ, s, arm, k, col):
    return sel(summ, {**s, "arm": arm, "k": k}).set_index("d")[col]


def diff(summ, s, a1, k1, a2, k2, col1="mean_absdev", col2="mean_absdev"):
    x, y = per_dev(summ, s, a1, k1, col1), per_dev(summ, s, a2, k2, col2)
    rx, ry = per_dev(summ, s, a1, k1, "regret_pp"), per_dev(summ, s, a2, k2, "regret_pp")
    devs = sorted(set(x.dropna().index) & set(y.dropna().index))
    return devs, np.array([x[d] - y[d] for d in devs]), np.array([rx[d] - ry[d] for d in devs])


def replay_primary(variant):
    """Primary-cell draws (S1, AE, R1, N = 1000, a = 0.01; A4 and C4) recomputed from the stored units with `variant` scores."""
    import step5_sweep as S5
    parts = F.s1_partitions()
    u = pd.read_csv(RESULTS / "step5_units.csv.gz")
    u = u[(u.scen == "S1") & (u.N == 1000) & (u.alpha == 0.01) & (u.k == 4) & u.arm.isin(["A", "C"])]
    ev_keep, uniq = S5.masks("F100")
    n = {d: len(load_benign_clean(d, "F100")) for d in DEVICES}
    rows, cache = [], {}
    for (d, r, arm, draw), g in u.groupby(["d", "r", "arm", "draw"]):
        T = tuple(parts[str(d)][r]["train"])
        if (T, d) not in cache:
            cache.clear()
            Z = np.load(STUDY / "data" / "scores" / variant / f"AE_S1_{F.model_id(T)}.npz")
            cache[(T, d)] = (Z, S5.test_side(Z, d, n[d], ev_keep, uniq))
        Z, t = cache[(T, d)]
        tau = W.tau_r1(np.concatenate([Z[f"benign_{c}"][s:s + m] for c, s, m in zip(g.device, g.start, g.length)]), 0.01)
        rows.append({"d": d, "r": r, "arm": arm, "draw": draw, **S5.outcomes(t, tau, 0.01, arm)})
    df = pd.DataFrame(rows)
    df["absdev"] = (df.fpr - 0.01).abs()
    m = df.groupby(["d", "arm"]).agg(absdev=("absdev", "mean"), regret=("regret_pp", "mean"), n=("fpr", "size"))
    D = np.array([m.loc[(d, "A"), "absdev"] - m.loc[(d, "C"), "absdev"] for d in DEVICES])
    R = np.array([m.loc[(d, "A"), "regret"] - m.loc[(d, "C"), "regret"] for d in DEVICES])
    return D, R, int(m.n.min())


def main(skip_seeds=False):
    df = pd.read_csv(RESULTS / "step5_draws.csv.gz")
    summ = pd.read_csv(RESULTS / "step5_summary.csv")
    dec5 = json.loads((RESULTS / "decision.json").read_text())
    D0 = np.array([dec5["D_d"][str(d)] for d in DEVICES])
    out = {"note": "Descriptive. Post-hoc items (b)-(g) are exploratory (amendment 03 §3). p-values are nominal."}

    # §1 contrasts in every group of cells
    rows = []
    for _, gk in summ[GKEYS].drop_duplicates().iterrows():
        s = dict(gk)
        ks = (2, 4) if s["scen"] == "S1" else (2, 4, 8)
        pairs = [("A", k, "C", k) for k in ks] + [("A", 4, "base", 1)] + [("A", 4, "T", nt) for nt in (100, 300, 1000)]
        for a1, k1, a2, k2 in pairs:
            devs, D, R = diff(summ, s, a1, k1, a2, k2)
            if len(devs) >= 2:
                st = contrast_stats(D, R)
                rows.append({**s, "contrast": f"{a1}{k1}-{a2}{k2}", **{k: v for k, v in st.items() if k != "ci95"},
                             "ci_lo": st["ci95"][0], "ci_hi": st["ci95"][1]})
        for nt in (100, 300, 1000):   # dedup-T sensitivity: T's FPR on eval rows not duplicated in the reserve
            devs, D, R = diff(summ, s, "A", 4, "T", nt, "mean_absdev", "mean_absdev_dedup")
            if len(devs) >= 2:
                st = contrast_stats(D, R)
                rows.append({**s, "contrast": f"A4-T{nt}_dedup", **{k: v for k, v in st.items() if k != "ci95"},
                             "ci_lo": st["ci95"][0], "ci_hi": st["ci95"][1]})
    pd.DataFrame(rows).to_csv(RESULTS / "s6_nbaiot_contrasts.csv", index=False)
    out["n_contrast_rows"] = len(rows)
    out["unique_row_recall_A4_minus_C4_primary"] = {
        str(d): float(np.nanmean([per_dev(summ, PRIMARY, "A", 4, c)[d] - per_dev(summ, PRIMARY, "C", 4, c)[d]
                                  for c in ("recu_gafgyt", "recu_mirai")])) for d in DEVICES}

    # §2 R3 seed replay (same draws)
    if not skip_seeds:
        Dr, Rr, nmin = replay_primary("F100")
        out["R3_replay_check_seed0"] = {"max_abs_diff_vs_step5": float(np.max(np.abs(Dr - D0))), "min_draws": nmin}
        seeds = {"seed0 (Step 5)": (D0, np.array([dec5["regret_diff_pp"][str(d)] for d in DEVICES]))}
        for s in (1, 2):
            D, R, _ = replay_primary(f"F100_seed{s}")
            seeds[f"seed{s}"] = (D, R)
        out["R3_seeds"] = {k: {"D_d": D.tolist(), **contrast_stats(D, R), "decision": W.decide(D, float(np.median(R)))}
                           for k, (D, R) in seeds.items()}
        meds = [v["median_D"] for v in out["R3_seeds"].values()]
        out["R3_median_D_range"] = [min(meds), max(meds)]

    # §2 R5 descriptors (n = 9, descriptive)
    j = [FEATURES[i] for i in FEATURE_SETS["F100"]].index("MI_dir_L0.01_weight")
    B = {d: load_benign_clean(d, "F100") for d in DEVICES}
    desc = {d: {"rows_clean": len(B[d]), "rate_proxy_MI_dir_L0.01_weight": float(B[d][:, j].mean()),
                "type": DEVICE_INFO[d][0], "vendor": DEVICE_INFO[d][1]} for d in DEVICES}
    out["R5_descriptors"] = desc
    out["R5_spearman"] = {k: float(spearmanr(D0, [desc[d][k] for d in DEVICES]).statistic)
                          for k in ("rows_clean", "rate_proxy_MI_dir_L0.01_weight")}
    out["R5_D_by_type"] = {t: float(np.median([D0[d - 1] for d in DEVICES if DEVICE_INFO[d][0] == t]))
                           for t in sorted({v[0] for v in DEVICE_INFO.values()})}

    # §2 capped-model exclusion
    capped, parts = set(capped_models()), F.s1_partitions()
    prim = sel(df[df.eligible], PRIMARY)
    prim = prim[(prim.k == 4) & prim.arm.isin(["A", "C"])].copy()
    prim["absdev"] = (prim.fpr - prim.alpha).abs()
    prim["capped"] = [F.model_id(parts[str(d)][r]["train"]) in capped for d, r in zip(prim.d, prim.r)]
    keep = prim[~prim.capped]
    m = keep.groupby(["d", "arm"]).agg(a=("absdev", "mean"), g=("regret_pp", "mean"))
    Dk = np.array([m.loc[(d, "A"), "a"] - m.loc[(d, "C"), "a"] for d in DEVICES])
    Rk = np.array([m.loc[(d, "A"), "g"] - m.loc[(d, "C"), "g"] for d in DEVICES])
    out["capped_exclusion"] = {"models": sorted(capped), "folds_excluded": int(prim[prim.capped][["d", "r"]].drop_duplicates().shape[0]),
                               "D_d": Dk.tolist(), **contrast_stats(Dk, Rk), "decision_rule_applied": W.decide(Dk, float(np.median(Rk)))}

    # §3 (b) symmetric error, signed, P(FPR > 2a) per arm and device (primary setting) - exploratory
    n_e = {d: len(B[d]) - reserve_cut(len(B[d])) for d in DEVICES}
    pa = sel(df[df.eligible], PRIMARY).copy()
    pa["sym"] = np.abs(np.log10((pa.fpr + 1.0 / pa.d.map(n_e)) / pa.alpha))
    pa["signed"] = pa.fpr - pa.alpha
    pa["over2a"] = pa.fpr > 2 * pa.alpha
    pa["absdev"] = (pa.fpr - pa.alpha).abs()
    pa["tau_q"] = 1.0 - pa.fpr
    tb = pa.groupby(["arm", "k", "d"]).agg(sym=("sym", "mean"), signed=("signed", "mean"), over2a=("over2a", "mean"),
                                           tau=("tau", "median"), tau_q=("tau_q", "median")).reset_index()
    out["b_per_arm_device"] = tb.to_dict(orient="records")
    A4, C4 = tb[(tb.arm == "A") & (tb.k == 4)].set_index("d"), tb[(tb.arm == "C") & (tb.k == 4)].set_index("d")
    out["b_A4_minus_C4"] = {c: {"per_device": {str(d): float(A4.loc[d, c] - C4.loc[d, c]) for d in DEVICES},
                                "n_negative": int(sum(A4.loc[d, c] - C4.loc[d, c] < 0 for d in DEVICES))}
                            for c in ("sym", "signed", "over2a")}
    # (c) mechanism: thresholds
    dq = np.array([A4.loc[d, "tau_q"] - C4.loc[d, "tau_q"] for d in DEVICES])
    out["c_tau"] = {"n_tau_A4_higher": int(sum(A4.loc[d, "tau"] > C4.loc[d, "tau"] for d in DEVICES)),
                    "tau_quantile_diff_A4_minus_C4": dq.tolist(), "spearman_D_vs_quantile_diff": float(spearmanr(D0, dq).statistic)}
    # (d) recall-FPR trade-off for IF and F115
    out["d_tradeoff"] = {}
    for name, s in (("IF", {**PRIMARY, "model": "IF"}), ("F115", {**PRIMARY, "variant": "F115"})):
        devs, D, R = diff(summ, s, "A", 4, "C", 4)
        out["d_tradeoff"][name] = {"D_d": dict(zip(map(str, devs), D.tolist())), "regret_diff_pp": dict(zip(map(str, devs), R.tolist()))}
    # (e) partial cells and eligible-only paired subset (S2)
    part = summ[summ.n_draws < 500]
    out["e_partial_cells"] = part[GKEYS + ["arm", "k", "d", "n_draws"]].to_dict(orient="records")
    out["e_paired_eligible"] = {}
    for _, gk in paired_groups(part).iterrows():
        s = dict(gk)
        k = s.pop("k")
        g = sel(df, s)
        g = g[(g.k == k) & g.arm.isin(["A", "C"])].copy()
        g["absdev"] = (g.fpr - g.alpha).abs()
        Dp = paired_eligible_D(g)
        key = "_".join(str(v) for v in s.values()) + f"_k{k}"
        out["e_paired_eligible"][key] = {"D_d": Dp, **contrast_stats(list(Dp.values()))}
    # (f) dependence: partition-level signs, vendor-pair subsets; (g) MC s.e.
    pm = prim.groupby(["d", "r", "arm"]).absdev.mean().unstack("arm")
    pdiff = (pm["A"] - pm["C"]).reset_index(name="diff")
    out["f_partition_signs"] = {str(d): {"n_neg": int((g["diff"] < 0).sum()), "n": int(len(g))} for d, g in pdiff.groupby("d")}
    out["f_vendor_subsets"] = [{"devices": v, **contrast_stats([D0[d - 1] for d in v])} for v in vendor_subsets()]
    out["g_mc_se"] = {str(d): float(g["diff"].std(ddof=1) / np.sqrt(len(g))) for d, g in pdiff.groupby("d")}
    out["g_D_over_se_min"] = float(min(abs(D0[d - 1]) / out["g_mc_se"][str(d)] for d in DEVICES))
    write_json(RESULTS / "s6_nbaiot.json", out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("b_per_arm_device", "e_partial_cells", "R5_descriptors")},
                     default=str)[:4000])


if __name__ == "__main__":
    main("--skip-seeds" in sys.argv)
