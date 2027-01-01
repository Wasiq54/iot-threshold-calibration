"""Step 3b items C1 and C2 (GPU): AE convergence and the pipeline re-check with the chosen epochs.

C1 configurations (fixed in ../step3b_plan.md): the 9 per-device baselines (Step 3 design); the S1
training sets (4 of the other 8 devices) with the fewest, median and most training rows over all
possible sets; the S2 fold for d = 1. Long runs: max 400 epochs, patience 20. Only validation loss
on training-role rows is used. The rule for E* and patience is applied mechanically.
C2: per-device baseline (Step 3 design) with E* and patience P*; gate ROC-AUC >= 0.99 on >= 7/9.

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/src/step3b_convergence.py [FSET]
No argument: original 115 features, uncleaned (results/step3b_convergence.json). FSET (F100/F115):
Amendment-01 cleaned rows and that feature set (results/step3b_convergence_<FSET>.json).
"""
import itertools
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_lib as A  # noqa: E402
from ae import score_ae, split_blocks, train_ae  # noqa: E402
from common import DEVICES, RESULTS, load_attack, load_attack_fset, load_benign, load_benign_clean, write_json  # noqa: E402

CANDS = [30, 50, 100, 150, 200, 300]
MAXE, PAT_LONG = 400, 20


def main(fset=None):
    t0 = time.time()
    B = {d: (load_benign_clean(d, fset) if fset else np.asarray(load_benign(d))) for d in DEVICES}
    n = {d: len(B[d]) for d in DEVICES}
    cfgs = {f"base{d}": [B[d][:(2 * n[d]) // 3]] for d in DEVICES}
    rows = {}
    for d in DEVICES:
        for T in itertools.combinations([x for x in DEVICES if x != d], 4):
            rows.setdefault(T, sum(len(split_blocks([B[x]])[0]) for x in T))
    order = sorted(rows, key=lambda T: (rows[T], T))
    pick = {"S1_fewest": order[0], "S1_median": order[len(order) // 2], "S1_most": order[-1]}
    for name, T in pick.items():
        cfgs[f"{name}_{''.join(map(str, T))}"] = [B[x] for x in T]
    cfgs["S2_d1"] = [B[x][:A.s2_cut(n[x])] for x in DEVICES if x != 1]

    runs = {}
    for name, blocks in cfgs.items():
        _, _, log = train_ae(blocks, max_epochs=MAXE, patience=PAT_LONG)
        h = log["val_hist"]
        p3_ep, p3_best = A.patience_stop(h, 3)
        runs[name] = {"train_rows": log["train_rows"], "epochs_run": log["epochs"], "seconds": log["seconds"],
                      "best": min(h), "best_epoch": int(np.argmin(h)) + 1,
                      "gaps": {E: A.gap_at(h, E) for E in CANDS},
                      "patience3_stop_epoch": p3_ep, "patience3_gap": float((p3_best - min(h)) / min(h)),
                      "val_hist": h}
        print(name, log["train_rows"], log["epochs"], round(log["seconds"]), "best_ep", runs[name]["best_epoch"],
              {E: round(g, 3) for E, g in runs[name]["gaps"].items()}, "p3", p3_ep, round(runs[name]["patience3_gap"], 3), flush=True)

    E_star = A.choose_E({k: r["gaps"] for k, r in runs.items()}, CANDS, fallback=MAXE)
    P_star = 10 if any(r["patience3_gap"] > 0.05 for r in runs.values()) else 3
    print("E*", E_star, "P*", P_star, flush=True)

    c2 = {}
    for d in DEVICES:
        Xb, (Xa, _) = B[d], (load_attack_fset(d, fset) if fset else load_attack(d))
        cut = (2 * n[d]) // 3
        model, sc, log = train_ae([Xb[:cut]], max_epochs=E_star, patience=P_star)
        sb, sa = score_ae(model, sc, Xb[cut:]), score_ae(model, sc, np.asarray(Xa))
        auc = float(roc_auc_score(np.r_[np.zeros(len(sb)), np.ones(len(sa))], np.r_[sb, sa]))
        c2[d] = {"auc": auc, "epochs": log["epochs"], "best_val_mse": log["best_val_mse"],
                 "finite": bool(np.isfinite(sb).all() and np.isfinite(sa).all())}
        print("C2", d, round(auc, 5), log["epochs"], flush=True)
    c2_pass = sum(v["auc"] >= 0.99 for v in c2.values()) >= 7 and all(v["finite"] for v in c2.values())
    write_json(RESULTS / (f"step3b_convergence_{fset}.json" if fset else "step3b_convergence.json"),
               {"candidates": CANDS, "max_epochs_long": MAXE, "patience_long": PAT_LONG, "configs_picked": pick,
                "runs": runs, "E_star": E_star, "P_star": P_star, "C2": c2, "C2_pass": c2_pass,
                "seconds": round(time.time() - t0, 1)})


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
