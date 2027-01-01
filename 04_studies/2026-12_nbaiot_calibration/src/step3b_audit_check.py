"""Step 3b exit test: every audit item measured; every limit met or handled by the frozen Amendment 01,
and the fixes verified by the post-fix re-audits (F100 and F115 cleaned).

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/src/step3b_audit_check.py
Writes checkpoints/step3b_audit_check.json; exit 1 on any failure.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_lib as A  # noqa: E402
from common import CKPT, DEVICES, RESULTS, STUDY, sha256, write_json  # noqa: E402

REQ = ["D1_cross_device_benign_shared_unique_rows", "D2_benign_rows_equal_to_attack_same_device",
       "D2_benign_rows_equal_to_attack_any_device", "D3_benign_within_dup_rows", "D4_role_boundary_overlap",
       "D5_attack_within_dup_rows", "D5_attack_unique_rows_shared_with_other_devices_frac", "P1_repeated_partitions",
       "F1_constant_features", "F2_nonfinite_z_entries_all_630_S1_folds", "F3_z_extremes_over_630_S1_folds",
       "F3_skew_pooled_benign", "F4_identical_columns", "I1_expected_false_alarms", "T1_within_device_meanKS",
       "T2_between_device_meanKS"]


def main():
    fails, notes = [], []
    frozen = json.loads((STUDY / "configs/frozen_hashes.json").read_text())["sha256"]

    def frozen_ok(rel):
        return rel in frozen and (STUDY / rel).exists() and sha256(STUDY / rel) == frozen[rel]

    amd = json.loads((STUDY / "configs/amendment_01.json").read_text())
    for rel in ("configs/amendment_01.json", amd["document"], amd["s1_partitions_file"], amd["drop_rows_file"], "step3b_plan.md"):
        if not frozen_ok(rel):
            fails.append(f"not frozen or changed: {rel}")

    orig = json.loads((RESULTS / "step3b_audit.json").read_text())
    clean = {f: json.loads((RESULTS / f"step3b_audit_{f}_clean.json").read_text()) for f in ("F100", "F115")}
    for name, au in [("original", orig)] + [(f"{k}_clean", v) for k, v in clean.items()]:
        miss = [k for k in REQ if k not in au]
        if miss:
            fails.append(f"{name}: items not measured: {miss}")

    # D1: original non-zero -> removed rows (Amendment 01 section 3); cleaned data must be 0
    if any(orig["D1_cross_device_benign_shared_unique_rows"].values()):
        notes.append("D1 original non-zero -> rows removed by Amendment 01")
    for f, au in clean.items():
        if any(au["D1_cross_device_benign_shared_unique_rows"].values()):
            fails.append(f"D1 {f} cleaned: rows still shared across devices")

    # P1: v2 partitions valid, distinct, deterministic; cleaned re-audit 0 repeats
    P = json.loads((STUDY / amd["s1_partitions_file"]).read_text())
    for d in DEVICES:
        p = P[str(d)]
        if not (len(p) == 20 and A.partition_repeats(p) == 0 and p == A.distinct_partitions(d, 20)
                and all(sorted(x["train"] + x["calib"]) == [y for y in DEVICES if y != d] for x in p)):
            fails.append(f"P1: v2 partitions invalid for device {d}")
    for f, au in clean.items():
        if any(au["P1_repeated_partitions"].values()):
            fails.append(f"P1 {f}: repeats remain")

    # F1, F2 on cleaned data (both feature sets)
    for f, au in clean.items():
        if any(au["F1_constant_features"][k] for k in au["F1_constant_features"]):
            fails.append(f"F1 {f}: constant training features")
        if au["F2_nonfinite_z_entries_all_630_S1_folds"] != 0:
            fails.append(f"F2 {f}: non-finite standardised values")
    if clean["F100"]["F4_identical_columns"]:
        fails.append("F4: identical columns remain in F100")

    # D2 flag (report only), D4 -> dedup-T sensitivity, I1 power
    nb = clean["F100"]["benign_rows"]
    flag = [d for d, v in clean["F100"]["D2_benign_rows_equal_to_attack_any_device"].items() if v / nb[d] > 0.001]
    notes.append(f"D2 F100 conflicts {clean['F100']['D2_benign_rows_equal_to_attack_any_device']} (flag >0.1%: {flag})")
    big = [d for d, v in clean["F100"]["D4_role_boundary_overlap"].items() if v["eval_in_reserve_frac"] > 0.05]
    if big and not amd.get("dedup_T_sensitivity"):
        fails.append(f"D4: reserve/eval overlap > 5% on {big} without dedup-T sensitivity")
    low = [d for d, v in clean["F100"]["I1_expected_false_alarms"]["0.01"].items() if v < 50]
    if low:
        fails.append(f"I1: expected false alarms < 50 at alpha 0.01 on devices {low}")

    # C1 / C2 on the primary (F100 cleaned) convergence run, amended C2 gate
    cv = json.loads((STUDY / amd["convergence_file_primary"]).read_text())
    if (cv["E_star"], cv["P_star"]) != (amd["max_epochs"], amd["patience"]):
        fails.append(f"C1: amendment epochs/patience differ from rule result {cv['E_star']}/{cv['P_star']}")
    if (amd["variants"]["F100"]["max_epochs"], amd["variants"]["F100"]["patience"]) != (cv["E_star"], cv["P_star"]):
        fails.append("C1: primary variant does not use E*/P*")
    g = amd["c2_gate"]
    n_ok = sum(v["auc"] >= g["min_auc"] for v in cv["C2"].values())
    if n_ok < g["min_devices"] or not all(v["finite"] for v in cv["C2"].values()):
        fails.append(f"C2 (amended gate): {n_ok}/9 devices AUC >= {g['min_auc']}")
    notes.append(f"C2 original gate (>=0.99 on >=7/9) failed: {sum(v['auc'] >= 0.99 for v in cv['C2'].values())}/9; "
                 "deviation approved by the user 2026-12-14")

    res = {"passed": not fails, "failures": fails, "notes": notes, "E_star": cv["E_star"], "P_star": cv["P_star"],
           "C2_auc_F100": {d: round(v["auc"], 5) for d, v in cv["C2"].items()}}
    write_json(CKPT / "step3b_audit_check.json", res)
    print(json.dumps(res, indent=1))
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
