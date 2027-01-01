"""Step 3b diagnostic after the C2 failure (post hoc, labelled as such): per-device baseline AUC on
F100 cleaned data with the original training rule (30 epochs, patience 3), to separate the effect of
removing the timestamp artefact from the effect of longer training. Pipeline check only (no study outcome).
Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/src/step3b_c2_diag.py
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ae import score_ae, train_ae  # noqa: E402
from common import DEVICES, RESULTS, load_attack_fset, load_benign_clean, write_json  # noqa: E402

out = {}
for d in DEVICES:
    Xb = load_benign_clean(d, "F100")
    Xa, _ = load_attack_fset(d, "F100")
    cut = (2 * len(Xb)) // 3
    model, sc, log = train_ae([Xb[:cut]], max_epochs=30, patience=3)
    sb, sa = score_ae(model, sc, Xb[cut:]), score_ae(model, sc, Xa)
    out[d] = {"auc": float(roc_auc_score(np.r_[np.zeros(len(sb)), np.ones(len(sa))], np.r_[sb, sa])), "epochs": log["epochs"]}
    print(d, round(out[d]["auc"], 5), log["epochs"], flush=True)
write_json(RESULTS / "step3b_c2_diag_F100_E30.json", {"post_hoc": True, "C2_F100_E30": out})
