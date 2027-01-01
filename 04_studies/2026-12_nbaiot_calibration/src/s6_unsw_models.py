"""Step 6 (amendment 02 §4; amendment 04): UNSW-IoTraffic AE models. One model per unique 4-device training set (U.SENS_FSETS:
F100 R = 20 partitions; F65 and F90 R = 5, the first partitions; F90 loads also drop rows_F90_extra), trained on the cleaned rows of its devices (training-row cap and validation rule of protocol §3,
scaler on training rows, E = 400, patience 10, seed SEED_MODEL). Each model scores the cleaned rows of all 25 devices.
Output: data/scores_unsw/<fset>/AE_S1_<U..>.npz + .json (atomic; existing jobs are skipped). Tested by tests/test_s6.py.

Run (K parallel workers): .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/src/s6_unsw_models.py <k> <K>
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
import unsw_common as U  # noqa: E402
from ae import score_ae, train_ae  # noqa: E402

E, PATIENCE = 400, 10


def jobs():
    out = []
    for fset, R in U.SENS_FSETS:
        out += [{"fset": fset, "key": U.model_id(T), "train": list(T), "max_epochs": E, "patience": PATIENCE}
                for T in sorted({f[2] for f in U.folds(R)})]
    return out


def job_path(j):
    return U.SCORES_U / j["fset"] / f"AE_S1_{j['key']}"


def fit_and_score(train, B, max_epochs=E, patience=PATIENCE):
    t0 = time.time()
    model, sc, log = train_ae([B[x] for x in train], max_epochs=max_epochs, patience=patience)
    arrays = {f"benign_{i}": score_ae(model, sc, B[i]) for i in sorted(B)}
    arrays["scaler_mu"], arrays["scaler_sd"] = sc.mu, sc.sd
    meta = {"train_devices": list(train), "log": log, "seconds_total": round(time.time() - t0, 1),
            "finite": bool(all(np.isfinite(v).all() for k, v in arrays.items() if k.startswith("benign_"))),
            "n_rows": {k: int(len(v)) for k, v in arrays.items() if k.startswith("benign_")}}
    return arrays, meta


_cache = {}


def data(fset):
    if fset not in _cache:
        _cache.clear()
        _cache[fset] = {i: U.load_unsw_clean(i, fset) for i in U.UDEV}
    return _cache[fset]


def main(k, K):
    for i, j in enumerate(jobs()):
        p = job_path(j)
        if i % K != k or Path(str(p) + ".json").exists():
            continue
        arrays, meta = fit_and_score(tuple(j["train"]), data(j["fset"]), j["max_epochs"], j["patience"])
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(str(p) + ".tmp.npz", **arrays)
        os.replace(str(p) + ".tmp.npz", str(p) + ".npz")
        tmp = Path(str(p) + ".json.tmp")
        tmp.write_text(json.dumps({"job": j, **meta}, indent=1))
        os.replace(tmp, str(p) + ".json")
        print(j["fset"], j["key"], meta["log"]["epochs"], meta["seconds_total"], meta["finite"], flush=True)
    print(f"worker {k} done", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    main(int(sys.argv[1]), int(sys.argv[2]))
