"""Amendment 07 (2026-12-15): post-hoc reporting items from the Step 6 review. Descriptive; every p-value is nominal.

Reads frozen results only (no new draws, models or scores): results/s6_unsw_draws.csv.gz, results/decision_unsw.json,
data/scores_unsw/F100/AE_S1_*.json, results/step5_draws.csv.gz, results/s6_nbaiot.json.
Writes results/s6_posthoc.json. Tested by tests/test_s7_posthoc.py (written first).

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/src/s6_posthoc.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import unsw_common as U  # noqa: E402
from common import RESULTS, STUDY, write_json  # noqa: E402
from s6_unsw_decision import decide_unsw  # noqa: E402

ALPHA, N = 0.01, 1000
ARMS = [("base", 1), ("A", 4), ("C", 4), ("T", 100), ("T", 300), ("T", 1000)]
NOTE = ("Amendment 07: post hoc, descriptive. Every p-value here, and every p-value in decision_unsw.json "
        "secondary_descriptive, is nominal (devices share models and calibration pools). The only confirmatory p-values are "
        "the pre-registered primary ones in decision.json and decision_unsw.json.")


def is_capped(log, max_epochs):
    return int(log["epochs"]) >= int(max_epochs)


def capped_folds(fold_list, capped_ids):
    """fold_list: (d, r, train, calib) tuples. Folds whose training set is a capped model."""
    return {(int(d), int(r)) for d, r, train, _ in fold_list if U.model_id(train) in capped_ids}


def per_device_D(df, exclude=frozenset()):
    """Mean |FPR - a| over A4 draws minus the same over C4 draws, per device, without the excluded (d, r) folds."""
    g = df[(df.k == 4) & df.arm.isin(["A", "C"])]
    if exclude:
        g = g[[(int(d), int(r)) not in exclude for d, r in zip(g.d, g.r)]]
    m = (g.fpr - g.alpha).abs().groupby([g.d, g.arm]).mean().unstack("arm")
    return {int(d): float(m.loc[d, "A"] - m.loc[d, "C"]) for d in m.index}


def fpr_profile_table(df):
    x = df.assign(under=df.fpr < df.alpha / 2, over=df.fpr > 2 * df.alpha)
    return x.groupby(["arm", "k", "d"]).agg(mean_fpr=("fpr", "mean"), under_half_a=("under", "mean"),
                                            over_2a=("over", "mean")).reset_index()


def tau_table(df):
    return df.assign(tau_q=1.0 - df.fpr).groupby(["arm", "k", "d"]).agg(tau=("tau", "median"), tau_q=("tau_q", "median")).reset_index()


def nominal_stats(D):
    D = np.asarray(D, dtype=np.float64)
    p = float(wilcoxon(D, alternative="less", method="exact").pvalue) if np.any(D != 0) else 1.0
    return {"n_negative": int((D < 0).sum()), "n": int(len(D)), "median": float(np.median(D)), "p_exact_nominal": p}


def mc_noise(partition_level):
    ratio = {k: v["D"] / v["mc_se"] for k, v in partition_level.items()}
    return {"ratio": ratio, "n_ratio_below_minus2": int(sum(x < -2 for x in ratio.values())),
            "devices_within_2se": sorted((k for k, x in ratio.items() if abs(x) <= 2), key=int),
            "negative_partitions": int(sum(v["n_part_neg"] for v in partition_level.values())),
            "partitions": int(sum(v["n_part"] for v in partition_level.values()))}


def unsw_primary():
    df = pd.read_csv(RESULTS / "s6_unsw_draws.csv.gz")
    return df[(df.fset == "F100") & (df.rule == "R1") & (df.N == N) & (df.alpha == ALPHA) & df.eligible].copy()


def nbaiot_primary():
    df = pd.read_csv(RESULTS / "step5_draws.csv.gz", usecols=["variant", "model", "scen", "d", "r", "arm", "k", "N", "alpha",
                                                             "rule", "draw", "eligible", "tau", "fpr"])
    return df[(df.variant == "F100") & (df.model == "AE") & (df.scen == "S1") & (df.rule == "R1") & (df.N == N)
              & (df.alpha == ALPHA) & df.eligible].copy()


def profile_summary(df):
    t = fpr_profile_table(df)
    med = {f"{a}{k}": {c: float(t[(t.arm == a) & (t.k == k)][c].median()) for c in ("mean_fpr", "under_half_a", "over_2a")}
           for a, k in ARMS}
    return {"median_over_devices": med, "per_device": t.to_dict(orient="records")}


def main():
    dec_u = json.loads((RESULTS / "decision_unsw.json").read_text())
    nb = json.loads((RESULTS / "s6_nbaiot.json").read_text())
    du, dn = unsw_primary(), nbaiot_primary()
    out = {"note": NOTE, "amendment": "amendments/amendment_07_2026-12-15.md", "unsw": {}, "nbaiot": {}}

    # 1. capped-fold exclusion (UNSW, F100 primary)
    capped, capped_all = [], {}
    for fset, _ in U.SENS_FSETS:
        ids = []
        for p in sorted((STUDY / "data/scores_unsw" / fset).glob("AE_S1_*.json")):
            j = json.loads(p.read_text())
            if is_capped(j["log"], j["job"]["max_epochs"]):
                ids.append(p.name[len("AE_S1_"):-len(".json")])
        capped_all[fset] = len(ids)
        if fset == "F100":
            capped = ids
    excl = capped_folds(U.folds(U.R_MAIN), set(capped))
    Dk = per_device_D(du, excl)
    vals = [Dk[d] for d in sorted(Dk)]
    out["unsw"]["capped_exclusion"] = {"capped_models_F100": capped, "n_capped_by_fset": capped_all,
                                       "folds_excluded": len(excl), "folds_total": len(U.folds(U.R_MAIN)),
                                       "D_d": {str(d): Dk[d] for d in sorted(Dk)}, **nominal_stats(vals),
                                       "amendment02_rule_descriptive": decide_unsw(vals)["decision"]}

    # 2. symmetric measure, exact nominal p
    for name, per in (("unsw", dec_u["secondary_descriptive"]["A4_vs_C4_mean_sym"]["per_device"]),
                      ("nbaiot", nb["b_A4_minus_C4"]["sym"]["per_device"])):
        out[name]["symmetric_A4_minus_C4"] = {"per_device": per, **nominal_stats([per[k] for k in sorted(per, key=int)])}

    # 3. FPR profile per arm
    out["unsw"]["fpr_profile"] = profile_summary(du)
    out["nbaiot"]["fpr_profile"] = profile_summary(dn)

    # 4. threshold quantile (UNSW)
    tt = tau_table(du)
    A4 = tt[(tt.arm == "A") & (tt.k == 4)].set_index("d")
    C4 = tt[(tt.arm == "C") & (tt.k == 4)].set_index("d")
    devs = sorted(A4.index)
    D0 = np.array([dec_u["D_d"][str(d)] for d in devs])
    dq = np.array([A4.loc[d, "tau_q"] - C4.loc[d, "tau_q"] for d in devs])
    dt = np.array([A4.loc[d, "tau"] - C4.loc[d, "tau"] for d in devs])
    out["unsw"]["tau"] = {"n_tau_A4_higher": int((dt > 0).sum()), "n": len(devs),
                          "tau_quantile_diff_A4_minus_C4": {str(d): float(x) for d, x in zip(devs, dq)},
                          "spearman_D_vs_tau_quantile_diff": float(spearmanr(D0, dq).statistic),
                          "spearman_D_vs_tau_diff": float(spearmanr(D0, dt).statistic)}

    # 5. Monte Carlo noise (UNSW)
    out["unsw"]["mc_noise"] = mc_noise(dec_u["secondary_descriptive"]["partition_level"])

    # guard: the primary tables replay the frozen decisions
    Du, Dn = per_device_D(du), per_device_D(dn)
    out["replay_max_abs_diff"] = {"unsw": max(abs(Du[int(k)] - v) for k, v in dec_u["D_d"].items()),
                                  "nbaiot": max(abs(Dn[int(k)] - v) for k, v in
                                                json.loads((RESULTS / "decision.json").read_text())["D_d"].items())}
    assert max(out["replay_max_abs_diff"].values()) <= 1e-12, out["replay_max_abs_diff"]
    write_json(RESULTS / "s6_posthoc.json", out)
    print(json.dumps({"capped": out["unsw"]["capped_exclusion"]["n_negative"], "replay": out["replay_max_abs_diff"]}))


if __name__ == "__main__":
    main()
