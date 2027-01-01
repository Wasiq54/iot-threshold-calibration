"""Step 3b data audit (CPU): items D1-D5, P1, F1-F4, I1, T1-T2 of ../step3b_plan.md.

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/src/step3b_audit.py [FSET]
No argument: original data (results/step3b_audit.json). FSET = F100 or F115: post-fix re-audit on
Amendment-01 cleaned rows, that feature set and the v2 partitions (results/step3b_audit_<FSET>_clean.json).
Uses no test-device outcome.
"""
import itertools
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import skew

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_lib as A  # noqa: E402
from ae import split_blocks  # noqa: E402
from common import (DEVICES, FEATURE_SETS, FEATURES, RESULTS, STUDY, load_attack, load_attack_fset,  # noqa: E402
                    load_benign, load_benign_clean, write_json)

ALPHAS = (0.01, 0.001)


def main(fset=None):
    t0 = time.time()
    if fset:
        B = {d: load_benign_clean(d, fset) for d in DEVICES}
        feats = [FEATURES[i] for i in FEATURE_SETS[fset]]
    else:
        B = {d: np.asarray(load_benign(d)) for d in DEVICES}
        feats = json.loads((STUDY / "data/processed/manifest.json").read_text())["features"]
    n = {d: len(B[d]) for d in DEVICES}
    out = {"benign_rows": n}

    # D1 cross-device benign overlap
    sets = {d: set(A._rows(B[d])) for d in DEVICES}
    d1 = {f"{i}-{j}": len(sets[i] & sets[j]) for i, j in itertools.combinations(DEVICES, 2)}
    out["D1_cross_device_benign_shared_unique_rows"] = d1
    print("D1 done", flush=True)

    # D3 within-device benign duplicates
    out["D3_benign_within_dup_rows"] = {d: n[d] - len(sets[d]) for d in DEVICES}
    out["D3_benign_within_dup_frac"] = {d: round((n[d] - len(sets[d])) / n[d], 5) for d in DEVICES}

    # D2 + D5 attack rows
    atk_dev_count = Counter()
    atk_sets, atk_n, atk_dup = {}, {}, {}
    for d in DEVICES:
        Xa, _ = load_attack_fset(d, fset) if fset else load_attack(d)
        r = A._rows(np.asarray(Xa))
        atk_n[d], atk_sets[d] = len(r), set(r)
        atk_dup[d] = len(r) - len(atk_sets[d])
        atk_dev_count.update(atk_sets[d])
        del r
    all_attack = set(atk_dev_count)
    out["D2_benign_rows_equal_to_attack_same_device"] = {d: sum(1 for x in A._rows(B[d]) if x in atk_sets[d]) for d in DEVICES}
    out["D2_benign_rows_equal_to_attack_any_device"] = {d: sum(1 for x in A._rows(B[d]) if x in all_attack) for d in DEVICES}
    out["D5_attack_rows"] = atk_n
    out["D5_attack_within_dup_rows"] = atk_dup
    out["D5_attack_unique_rows_shared_with_other_devices_frac"] = {
        d: round(sum(1 for x in atk_sets[d] if atk_dev_count[x] > 1) / len(atk_sets[d]), 4) for d in DEVICES}
    del atk_sets, all_attack, atk_dev_count
    print("D2/D5 done", flush=True)

    # D4 same-device role boundaries (rows of the later part found in the earlier part)
    d4 = {}
    for d in DEVICES:
        rc, sc2 = A.reserve_cut(n[d]), A.s2_cut(n[d])
        tr1, va1 = split_blocks([B[d]])                    # S1 training device: all rows, capped
        tr2, va2 = split_blocks([B[d][:sc2]])              # S2 training part
        d4[d] = {"eval_in_reserve_frac": round(A.cross_overlap(B[d][:rc], B[d][rc:]) / (n[d] - rc), 5),
                 "s2pool_in_s2train_frac": round(A.cross_overlap(B[d][:sc2], B[d][sc2:]) / (n[d] - sc2), 5),
                 "val_in_train_frac_S1": round(A.cross_overlap(tr1, va1) / len(va1), 5),
                 "val_in_train_frac_S2": round(A.cross_overlap(tr2, va2) / len(va2), 5)}
    out["D4_role_boundary_overlap"] = d4
    print("D4 done", flush=True)

    # P1 partitions
    parts = json.loads((STUDY / ("configs/s1_partitions_v2.json" if fset else "configs/s1_partitions.json")).read_text())
    out["P1_repeated_partitions"] = {d: A.partition_repeats(parts[str(d)]) for d in DEVICES}

    # F1-F3 over every possible S1 training set (all 4-subsets of the 8 other devices), S2 and per-device baselines
    trpart = {d: split_blocks([B[d]])[0] for d in DEVICES}
    evalrows = {d: B[d][A.reserve_cut(n[d]):] for d in DEVICES}
    f1_s1, worst = {}, {"max_abs_z": 0.0}
    z_rows, nonfinite = [], 0
    for d in DEVICES:
        others = [x for x in DEVICES if x != d]
        for T in itertools.combinations(others, 4):
            Xtr = np.concatenate([trpart[x] for x in T])
            c = A.constant_features(Xtr).tolist()
            if c:
                f1_s1[f"test{d}_train{T}"] = c
            z = A.z_stats(Xtr, evalrows[d])
            nonfinite += z["nonfinite"]
            z_rows.append({"test": d, "train": list(T), **z})
            if z["max_abs_z"] > worst["max_abs_z"]:
                worst = {"test": d, "train": list(T), **z}
    f1_s2, f1_base = {}, {}
    for d in DEVICES:
        Xtr = np.concatenate(split_blocks([B[x][:A.s2_cut(n[x])] for x in DEVICES if x != d])[:1])
        if (c := A.constant_features(Xtr).tolist()):
            f1_s2[d] = c
        if (c := A.constant_features(split_blocks([B[d][:(2 * n[d]) // 3]])[0]).tolist()):
            f1_base[d] = c
    out["F1_constant_features"] = {"S1_all_630_folds": f1_s1, "S2": f1_s2, "per_device_baseline": f1_base}
    out["F2_nonfinite_z_entries_all_630_S1_folds"] = nonfinite
    zs = {k: [r[k] for r in z_rows] for k in ("max_abs_z", "frac_entries_gt10", "frac_rows_any_gt10")}
    out["F3_z_extremes_over_630_S1_folds"] = {k: {"median": float(np.median(v)), "max": float(np.max(v))} for k, v in zs.items()}
    out["F3_worst_fold"] = worst
    out["F3_per_test_device_median_frac_rows_any_gt10"] = {
        d: float(np.median([r["frac_rows_any_gt10"] for r in z_rows if r["test"] == d])) for d in DEVICES}
    allb = np.concatenate([B[d] for d in DEVICES])
    sk = skew(allb.astype(np.float64), axis=0)
    out["F3_skew_pooled_benign"] = {"n_features_abs_skew_gt10": int((np.abs(sk) > 10).sum()),
                                     "median_abs_skew": float(np.median(np.abs(sk))),
                                     "top5": sorted(zip(feats, np.round(sk, 1).tolist()), key=lambda t: -abs(t[1]))[:5]}
    out["F4_identical_columns"] = [[feats[j] for j in g] for g in A.identical_columns(allb)]
    del allb
    print("F done", flush=True)

    # I1 imbalance and power
    shares = []
    for d in DEVICES:
        for p in parts[str(d)]:
            m = np.array([len(trpart[x]) for x in p["train"]], float)
            shares.append(m.max() / m.min())
    out["I1_train_rows_capped_per_device"] = {d: len(trpart[d]) for d in DEVICES}
    out["I1_S1_fold_max_over_min_device_rows"] = {"median": float(np.median(shares)), "max": float(np.max(shares))}
    out["I1_eval_rows"] = {d: len(evalrows[d]) for d in DEVICES}
    out["I1_expected_false_alarms"] = {str(a): {d: round(a * len(evalrows[d]), 1) for d in DEVICES} for a in ALPHAS}

    # T1/T2 drift and device distances
    out["T1_within_device_meanKS"] = {d: {"reserve_vs_eval": round(A.mean_ks(B[d][:A.reserve_cut(n[d])], evalrows[d]), 4),
                                          "s2train_vs_pool": round(A.mean_ks(B[d][:A.s2_cut(n[d])], B[d][A.s2_cut(n[d]):]), 4)}
                                      for d in DEVICES}
    T2 = np.zeros((9, 9))
    for i, j in itertools.combinations(range(9), 2):
        T2[i, j] = T2[j, i] = A.mean_ks(B[i + 1], B[j + 1])
    out["T2_between_device_meanKS"] = np.round(T2, 4).tolist()
    med_between = float(np.median(T2[np.triu_indices(9, 1)]))
    out["T2_median_between"] = round(med_between, 4)
    out["T2_min_between"] = {"value": round(float(T2[np.triu_indices(9, 1)].min()), 4),
                             "pair": [int(x) + 1 for x in np.unravel_index(np.argmin(T2 + np.eye(9) * 9), T2.shape)]}
    out["T1_flag_drift_gt_median_between"] = [d for d in DEVICES if out["T1_within_device_meanKS"][d]["reserve_vs_eval"] > med_between]
    out["seconds"] = round(time.time() - t0, 1)
    out["feature_set"], out["clean"] = fset or "F115", bool(fset)
    write_json(RESULTS / (f"step3b_audit_{fset}_clean.json" if fset else "step3b_audit.json"), out)
    print(json.dumps({k: v for k, v in out.items() if not k.startswith(("D1", "T2_between"))}, default=str)[:6000])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
