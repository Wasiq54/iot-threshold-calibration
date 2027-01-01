"""Amendment 10 section 2: retrain the 594 main autoencoders with the unchanged code, save weights + scaler, compare with saved scores.

Output: model_weights/<nbaiot|unsw>/<job>.npz + .json (atomic; finished jobs are skipped). Never writes to data/.
Run (K workers): .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/src/s11_save_weights.py <k> <K>
Test one model per dataset: ... s11_save_weights.py --test
Summary after all workers: ... s11_save_weights.py --summary
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s6_unsw_models as SU  # noqa: E402
import step4_models as SN  # noqa: E402
from ae import score_ae, train_ae  # noqa: E402
from common import DEVICES, STUDY  # noqa: E402

OUT = STUDY / "model_weights"


def jobs():
    n = [("nbaiot", j) for j in SN.jobs() if (j["variant"], j["model"], j["scenario"]) == ("F100", "AE", "S1")]
    u = [("unsw", j) for j in SU.jobs() if j["fset"] == "F100"]
    return n + u


def saved_path(ds, j):
    return SN.job_path(j) if ds == "nbaiot" else SU.job_path(j)


def out_path(ds, j):
    return OUT / ds / saved_path(ds, j).name


def run(ds, j):
    t0 = time.time()
    old = np.load(str(saved_path(ds, j)) + ".npz")
    old_log = json.loads(Path(str(saved_path(ds, j)) + ".json").read_text())["log"]
    if ds == "nbaiot":
        B, A = SN.data(j["fset"])
        train = [int(c) for c in j["key"][1:]]
        todo = {f"benign_{d}": B[d] for d in DEVICES}
        todo.update({f"attack_{d}_{fam}": X for d in DEVICES if d not in train for fam, X in A[d].items()})
    else:
        B = SU.data(j["fset"])
        train = list(j["train"])
        todo = {f"benign_{i}": B[i] for i in sorted(B)}
    model, sc, log = train_ae([B[x] for x in train], max_epochs=j["max_epochs"], patience=j["patience"])
    diff = {k: float(np.max(np.abs(score_ae(model, sc, X) - old[k]))) for k, X in todo.items()}
    diff["scaler_mu"] = float(np.max(np.abs(sc.mu - old["scaler_mu"])))
    diff["scaler_sd"] = float(np.max(np.abs(sc.sd - old["scaler_sd"])))
    same_keys = set(diff) == set(old.files)
    exact = same_keys and all(v == 0.0 for v in diff.values()) and log["val_hist"] == old_log["val_hist"]
    p = out_path(ds, j)
    p.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    np.savez(str(p) + ".tmp.npz", **arrays, scaler_mu=sc.mu, scaler_sd=sc.sd)
    os.replace(str(p) + ".tmp.npz", str(p) + ".npz")
    meta = {"dataset": ds, "feature_set": "F100", "train_devices": train, "epochs": log["epochs"], "best_val_mse": log["best_val_mse"],
            "exact": bool(exact), "same_keys": same_keys, "max_abs_score_diff": max(diff.values()),
            "n_arrays_compared": len(diff), "weights_sha256": hashlib.sha256(Path(str(p) + ".npz").read_bytes()).hexdigest(),
            "seconds_total": round(time.time() - t0, 1)}
    tmp = Path(str(p) + ".json.tmp")
    tmp.write_text(json.dumps(meta, indent=1))
    os.replace(tmp, str(p) + ".json")
    print(ds, p.name, "exact" if exact else f"DIFF {meta['max_abs_score_diff']}", log["epochs"], meta["seconds_total"], flush=True)


def summary():
    J = jobs()
    m = [json.loads(q.read_text()) for q in (Path(str(out_path(*x)) + ".json") for x in J) if q.exists()]
    s = {"expected": len(J), "done": len(m), "exact": sum(x["exact"] for x in m),
         "not_exact": sorted(x["dataset"] + str(x["train_devices"]) for x in m if not x["exact"]),
         "max_abs_score_diff": max((x["max_abs_score_diff"] for x in m), default=None)}
    s["passed"] = s["done"] == s["expected"] == s["exact"]
    if s["done"] == s["expected"]:
        (STUDY / "checkpoints" / "s11_weights_check.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s))


if __name__ == "__main__":
    torch.set_num_threads(4)
    if sys.argv[1] == "--summary":
        summary()
    elif sys.argv[1] == "--test":
        J = jobs()
        print(len([1 for d, _ in J if d == "nbaiot"]), len([1 for d, _ in J if d == "unsw"]))
        for ds in ("nbaiot", "unsw"):       # quickest saved model of each dataset
            c = [j for d, j in J if d == ds]
            run(ds, min(c, key=lambda j: json.loads(Path(str(saved_path(ds, j)) + ".json").read_text())["seconds_total"]))
    else:
        k, K = int(sys.argv[1]), int(sys.argv[2])
        for i, (ds, j) in enumerate(jobs()):
            if i % K == k and not Path(str(out_path(ds, j)) + ".json").exists():
                run(ds, j)
        print(f"worker {k} done", flush=True)
