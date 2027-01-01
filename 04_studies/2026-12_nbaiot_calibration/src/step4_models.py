"""Step 4: train fold models and score every row later steps need (protocol v2 + Amendment 01).

Jobs (from configs/amendment_01.json "variants"): for each variant, model type (AE/IF) and scenario:
  S1: one model per unique 4-device training set in the v2 partitions (all its devices' cleaned benign rows);
  S2: one model per test device d (first 70% of each other device's cleaned benign rows).
Each model scores: cleaned benign rows of all 9 devices; recall subsets (folds.recall_index) of the attack
rows of every device it can be tested on (S1: devices not in training; S2: d).
Output: data/scores/<variant>/<MODEL>_<scenario>_<key>.npz + .json (atomic write; existing jobs are skipped).

Run (K parallel workers): for k in 0..K-1:
  .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/src/step4_models.py <k> <K>
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import folds as F  # noqa: E402
from ae import score_ae, score_if, train_ae, train_if  # noqa: E402
from audit_lib import s2_cut  # noqa: E402
from common import DEVICES, STUDY, load_attack_fset, load_benign_clean  # noqa: E402

SCORES = STUDY / "data" / "scores"


def jobs():
    amd, parts = F.amendment(), F.s1_partitions()
    out = []
    for vname, v in amd["variants"].items():
        for model in v["models"]:
            for sc in v["scenarios"]:
                keys = [F.model_id(T) for T in F.unique_train_sets(parts)] if sc == "S1" else [f"d{d}" for d in DEVICES]
                out += [{"variant": vname, "model": model, "scenario": sc, "key": k, **v} for k in keys]
    return out


def job_path(j):
    return SCORES / j["variant"] / f"{j['model']}_{j['scenario']}_{j['key']}"


_cache = {}


def data(fset):
    if fset not in _cache:
        B = {d: load_benign_clean(d, fset) for d in DEVICES}
        A = {}
        for d in DEVICES:
            Xa, meta = load_attack_fset(d, fset)
            A[d] = {fam: Xa[idx] for fam, idx in F.recall_index(meta, d).items()}
        _cache.clear()
        _cache[fset] = (B, A)
    return _cache[fset]


def run(j):
    B, A = data(j["fset"])
    if j["scenario"] == "S1":
        train = tuple(int(c) for c in j["key"][1:])
        blocks, test_devs = [B[x] for x in train], [d for d in DEVICES if d not in train]
    else:
        d = int(j["key"][1:])
        train = tuple(x for x in DEVICES if x != d)
        blocks, test_devs = [B[x][:s2_cut(len(B[x]))] for x in train], [d]
    t0 = time.time()
    if j["model"] == "AE":
        model, sc, log = train_ae(blocks, max_epochs=j["max_epochs"], patience=j["patience"])
        score = lambda X: score_ae(model, sc, X)  # noqa: E731
    else:
        model, sc = train_if(blocks)
        log = {}
        score = lambda X: score_if(model, sc, X)  # noqa: E731
    arrays = {f"benign_{d}": score(B[d]) for d in DEVICES}
    for d in test_devs:
        for fam, X in A[d].items():
            arrays[f"attack_{d}_{fam}"] = score(X)
    arrays["scaler_mu"], arrays["scaler_sd"] = sc.mu, sc.sd
    p = job_path(j)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(p) + ".tmp.npz", **arrays)
    os.replace(str(p) + ".tmp.npz", str(p) + ".npz")
    meta = {"job": j, "train_devices": list(train), "test_devices": test_devs, "log": log,
            "seconds_total": round(time.time() - t0, 1),
            "finite": bool(all(np.isfinite(v).all() for k, v in arrays.items() if not k.startswith("scaler"))),
            "n_rows": {k: int(len(v)) for k, v in arrays.items() if not k.startswith("scaler")}}
    Path(str(p) + ".json").write_text(json.dumps(meta, indent=1))
    return meta


def main(k, K):
    todo = [j for i, j in enumerate(jobs()) if i % K == k]
    for j in todo:
        if Path(str(job_path(j)) + ".json").exists():
            continue
        m = run(j)
        print(j["variant"], j["model"], j["scenario"], j["key"], m["log"].get("epochs"), m["seconds_total"], m["finite"], flush=True)
    print(f"worker {k} done", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    main(int(sys.argv[1]), int(sys.argv[2]))
