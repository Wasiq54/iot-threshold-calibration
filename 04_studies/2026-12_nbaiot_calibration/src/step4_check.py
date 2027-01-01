"""Step 4 exit test: models complete, roles and leakage, scaler, convergence logs, scores, determinism.

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/src/step4_check.py
Writes checkpoints/step4_check.json; exit 1 on any failure.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import folds as F  # noqa: E402
import step4_models as S4  # noqa: E402
from ae import score_ae, split_blocks, train_ae  # noqa: E402
from audit_lib import s2_cut  # noqa: E402
from common import CKPT, DEVICES, load_attack_fset, load_benign_clean, write_json  # noqa: E402


def main():
    fails, info = [], {}
    J = S4.jobs()
    parts = F.s1_partitions()
    info["jobs"] = len(J)
    missing = [str(S4.job_path(j).name) for j in J if not Path(str(S4.job_path(j)) + ".json").exists()
               or not Path(str(S4.job_path(j)) + ".npz").exists()]
    if missing:
        fails.append(f"{len(missing)} models missing, e.g. {missing[:3]}")
    bad_roles = [f for f in F.s1_folds(parts) if not F.roles_ok(*f[:1], *f[2:])]
    if bad_roles:
        fails.append(f"invalid S1 roles: {bad_roles[:3]}")
    info["s1_folds"], info["s1_unique_models"] = len(F.s1_folds(parts)), len(F.unique_train_sets(parts))

    nB, nA = {}, {}
    for fset in sorted({j["fset"] for j in J}):
        nB[fset] = {d: len(load_benign_clean(d, fset)) for d in DEVICES}
    for d in DEVICES:
        _, meta = load_attack_fset(d, "F100")
        nA[d] = {fam: len(idx) for fam, idx in F.recall_index(meta, d).items()}

    secs, epochs_hit_max = [], 0
    for j in J:
        if str(S4.job_path(j).name) in missing:
            continue
        m = json.loads(Path(str(S4.job_path(j)) + ".json").read_text())
        tag = S4.job_path(j).name
        if not m["finite"]:
            fails.append(f"{tag}: non-finite scores")
        tr = m["train_devices"]
        if j["scenario"] == "S1" and (tuple(tr) != tuple(int(c) for c in j["key"][1:]) or set(tr) & set(m["test_devices"])):
            fails.append(f"{tag}: training/test device roles wrong")
        if j["scenario"] == "S2" and (int(j["key"][1:]) in tr or m["test_devices"] != [int(j["key"][1:])]):
            fails.append(f"{tag}: S2 roles wrong")
        exp = {f"benign_{d}": nB[j["fset"]][d] for d in DEVICES}
        exp.update({f"attack_{d}_{fam}": n for d in m["test_devices"] for fam, n in nA[d].items()})
        if m["n_rows"] != exp:
            fails.append(f"{tag}: scored row counts differ from expected")
        if j["model"] == "AE":
            h = m["log"]["val_hist"]
            if not (np.isfinite(h).all() and min(h) < h[0] and m["log"]["epochs"] <= j["max_epochs"]):
                fails.append(f"{tag}: convergence log invalid")
            epochs_hit_max += m["log"]["epochs"] == j["max_epochs"]
        secs.append(m["seconds_total"])
    info["epochs_hit_max"] = epochs_hit_max
    info["model_seconds"] = {"total": round(sum(secs)), "max": max(secs) if secs else None}

    # scaler recomputed from training rows only, for first / middle / last job of each variant and model type
    checked = 0
    for key in sorted({(j["variant"], j["model"]) for j in J}):
        sub = [j for j in J if (j["variant"], j["model"]) == key]
        for j in (sub[0], sub[len(sub) // 2], sub[-1]):
            if str(S4.job_path(j).name) in missing:
                continue
            Z = np.load(str(S4.job_path(j)) + ".npz")
            B = {d: load_benign_clean(d, j["fset"]) for d in DEVICES}
            tr = [int(c) for c in j["key"][1:]] if j["scenario"] == "S1" else None
            blocks = [B[x] for x in tr] if tr else [B[x][:s2_cut(len(B[x]))] for x in DEVICES if x != int(j["key"][1:])]
            Xtr = split_blocks(blocks)[0].astype(np.float64)
            if not (np.allclose(Z["scaler_mu"], Xtr.mean(0), rtol=1e-10, atol=0)
                    and np.allclose(Z["scaler_sd"], np.maximum(Xtr.std(0), 1e-6), rtol=1e-10, atol=0)):
                fails.append(f"{S4.job_path(j).name}: scaler not equal to training-row statistics")
            checked += 1
    info["scaler_checked"] = checked

    # determinism: retrain the smallest primary S1 AE model and compare
    prim = [j for j in J if j["variant"] == "F100" and j["model"] == "AE" and j["scenario"] == "S1"]
    B = {d: load_benign_clean(d, "F100") for d in DEVICES}
    j = min(prim, key=lambda j: sum(len(B[int(c)]) for c in j["key"][1:]))
    if str(S4.job_path(j).name) not in missing:
        blocks = [B[int(c)] for c in j["key"][1:]]
        model, sc, log = train_ae(blocks, max_epochs=j["max_epochs"], patience=j["patience"])
        test = [d for d in DEVICES if str(d) not in j["key"][1:]][0]
        old = np.load(str(S4.job_path(j)) + ".npz")[f"benign_{test}"]
        new = score_ae(model, sc, B[test])
        rel = float(np.max(np.abs(new - old) / np.maximum(np.abs(old), 1e-12)))
        info["determinism"] = {"job": S4.job_path(j).name, "max_rel_diff": rel}
        if rel > 1e-6:
            fails.append(f"determinism: retrained scores differ (max rel {rel:.2e})")

    res = {"passed": not fails, "failures": fails, **info}
    write_json(CKPT / "step4_check.json", res)
    print(json.dumps(res, indent=1))
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
