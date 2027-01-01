"""Step 6 R3 (amendment 03 §2): retrain the 98 primary F100 AE S1 models with seeds SEED_MODEL + 1 and + 2.

Everything else is as Step 4 (amendment 01 F100 variant: E = 400, patience 10, v2 partitions, cleaned rows, scaler rule)
and each model scores the same rows as its Step 4 twin (cleaned benign rows of all 9 devices; recall subsets of the attack
rows of its test devices). Output: data/scores/F100_seed{1,2}/AE_S1_<T....>.npz + .json; the frozen F100 dir is never
written. Tested by tests/test_s6.py.

Run (K parallel workers): .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/src/s6_seed_models.py <k> <K>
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
import step4_models as S4  # noqa: E402
from ae import score_ae, train_ae  # noqa: E402
from common import DEVICES, SEED_MODEL  # noqa: E402


def jobs():
    v = F.amendment()["variants"]["F100"]
    keys = [F.model_id(T) for T in F.unique_train_sets(F.s1_partitions())]
    return [{"variant": f"F100_seed{s}", "model": "AE", "scenario": "S1", "key": k, "seed": SEED_MODEL + s, "fset": "F100",
             "max_epochs": v["max_epochs"], "patience": v["patience"]} for s in (1, 2) for k in keys]


def job_path(j):
    return S4.SCORES / j["variant"] / f"AE_S1_{j['key']}"


def run(j):
    B, A = S4.data(j["fset"])
    train = tuple(int(c) for c in j["key"][1:])
    test_devs = [d for d in DEVICES if d not in train]
    t0 = time.time()
    model, sc, log = train_ae([B[x] for x in train], seed=j["seed"], max_epochs=j["max_epochs"], patience=j["patience"])
    arrays = {f"benign_{d}": score_ae(model, sc, B[d]) for d in DEVICES}
    for d in test_devs:
        for fam, X in A[d].items():
            arrays[f"attack_{d}_{fam}"] = score_ae(model, sc, X)
    arrays["scaler_mu"], arrays["scaler_sd"] = sc.mu, sc.sd
    p = job_path(j)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(p) + ".tmp.npz", **arrays)
    os.replace(str(p) + ".tmp.npz", str(p) + ".npz")
    meta = {"job": j, "train_devices": list(train), "test_devices": test_devs, "log": log,
            "seconds_total": round(time.time() - t0, 1),
            "finite": bool(all(np.isfinite(v).all() for k, v in arrays.items() if not k.startswith("scaler"))),
            "n_rows": {k: int(len(v)) for k, v in arrays.items() if not k.startswith("scaler")}}
    tmp = Path(str(p) + ".json.tmp")
    tmp.write_text(json.dumps(meta, indent=1))
    os.replace(tmp, str(p) + ".json")
    return meta


def main(k, K):
    for i, j in enumerate(jobs()):
        if i % K != k or Path(str(job_path(j)) + ".json").exists():
            continue
        m = run(j)
        print(j["variant"], j["key"], m["log"]["epochs"], m["seconds_total"], m["finite"], flush=True)
    print(f"worker {k} done", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    main(int(sys.argv[1]), int(sys.argv[2]))
