"""Checks for step 2 (roles, leakage, score validity). Exit 1 on failure."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import *
fails, info = [], {}
G = groups()
for f in ATTACK_GROUPS:
    R = roles(f)
    sets = {k: set(v) for k, v in R.items()}
    if sets["train"] & sets["test"] or sets["train"] & sets["cal"] or sets["test"] & sets["cal"]: fails.append(f"fold {f}: device in two roles")
    gr = {k: {G[d] for d in v} for k, v in R.items()}
    if gr["train"] & gr["test"] or gr["train"] & gr["cal"] or gr["test"] & gr["cal"]: fails.append(f"fold {f}: group in two roles")
    keys = {k: np.concatenate([np.load(os.path.join(PROC, d + ".npz"))["rowkey"] for d in v]) for k, v in R.items()}
    for a, b in (("train", "test"), ("train", "cal"), ("test", "cal")):
        if np.intersect1d(keys[a], keys[b]).size: fails.append(f"fold {f}: exact packets shared {a}/{b}")
    # descriptive: identical identifier-free vectors between test benign and training benign
    def vecs(devs, benign_phase_only):
        out = []
        for d in devs:
            z = np.load(os.path.join(PROC, d + ".npz")); m = z["y"] == 0
            if benign_phase_only: m &= z["benign_phase"]
            out.append(np.ascontiguousarray(z["X"][m]).view(np.dtype((np.void, z["X"].shape[1] * 4))).ravel())
        return np.concatenate(out)
    tv, trv = vecs(R["test"], True), vecs(R["train"], False)
    for model in ("rf", "mlp"):
        p = os.path.join(RES, "scores", f"fold{f}_{model}.npz")
        if not os.path.exists(p): fails.append(f"missing {p}"); continue
        z = np.load(p); m = json.load(open(p.replace(".npz", ".json")))
        for k in z.files:
            if z[k].dtype.kind == "f" and not k.endswith("_t") and not k.startswith("calt_"):
                if not (np.isfinite(z[k]).all() and z[k].min() >= 0 and z[k].max() <= 1): fails.append(f"{p}:{k} invalid scores")
        if len(z["test_benign"]) != m["n_test_benign"]: fails.append(f"{p} test size")
        if m["holdout_auc"] < 0.95: fails.append(f"{p} holdout AUC {m['holdout_auc']:.3f} < 0.95")
        elig = [d for d in R["cal"] if len(z[f"cal_{d}"]) >= N_CAL]
        info[f"fold{f}_{model}"] = dict(auc=round(m["holdout_auc"], 4), n_test_benign=m["n_test_benign"], n_test_attack=m["n_test_attack"],
            eligible_cal_devices=len(elig), eligible_cal_groups=len({G[d] for d in elig}),
            test_fpr_at_0_5=round(float((z["test_benign"] > 0.5).mean()), 4), test_recall_at_0_5=round(float((z["test_attack"] > 0.5).mean()), 4),
            seconds=m["seconds"], gpu_peak_mb=m.get("gpu_peak_mb"))
    info[f"fold{f}_test_vectors_seen_in_train_benign"] = round(float(np.isin(tv, trv).mean()), 4)
json.dump(dict(fails=fails, info=info), open(os.path.join(CHK, "step2_checks.json"), "w"), indent=1)
print("FAILS:", fails)
for k, v in info.items(): print(k, v)
sys.exit(1 if fails else 0)
