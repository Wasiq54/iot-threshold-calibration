"""Step 3: per-device AE baseline (pipeline check, not evidence for H1).

Per device (Meidan-style): train on the first 2/3 of benign rows (same AE, cap, validation and
scaler rules as protocol section 3); test on the last 1/3 of benign rows plus all attack rows.
Reports ROC-AUC, plus FPR/TPR at the 99th percentile of validation scores (informative only).

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/src/step3_baseline.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ae import score_ae, split_blocks, train_ae  # noqa: E402
from common import DEVICES, RESULTS, load_attack, load_benign, write_json  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402


def main():
    out = {}
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for d in DEVICES:
        Xb = np.asarray(load_benign(d))
        Xa, segs = load_attack(d)
        cut = (2 * len(Xb)) // 3
        model, sc, log = train_ae([Xb[:cut]])
        _, Xva = split_blocks([Xb[:cut]])
        thr = float(np.quantile(score_ae(model, sc, Xva), 0.99))
        sb = score_ae(model, sc, Xb[cut:])
        sa = score_ae(model, sc, np.asarray(Xa))
        y = np.r_[np.zeros(len(sb)), np.ones(len(sa))]
        auc = float(roc_auc_score(y, np.r_[sb, sa]))
        fam = {}
        for f in ("gafgyt", "mirai"):
            idx = np.concatenate([np.arange(s["start"], s["stop"]) for s in segs if s["family"] == f] or [np.array([], int)])
            if len(idx):
                fam[f] = round(float((sa[idx] > thr).mean()), 4)
        out[d] = {"auc": auc, "fpr_at_val_q99": round(float((sb > thr).mean()), 4),
                  "tpr_at_val_q99": round(float((sa > thr).mean()), 4), "tpr_by_family": fam,
                  "test_benign": int(len(sb)), "test_attack": int(len(sa)),
                  "scores_finite": bool(np.isfinite(sb).all() and np.isfinite(sa).all()), **log}
        print(d, round(auc, 5), out[d]["fpr_at_val_q99"], out[d]["tpr_at_val_q99"], log["epochs"], log["seconds"], flush=True)
    res = {"per_device": out, "wall_seconds": round(time.time() - t0, 1),
           "gpu_peak_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1)}
    write_json(RESULTS / "step3_baseline.json", res)


if __name__ == "__main__":
    main()
