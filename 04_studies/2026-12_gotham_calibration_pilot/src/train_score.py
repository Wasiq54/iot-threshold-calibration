"""Step 2: per fold, train RF (CPU) and MLP (GPU) once; score calibration pool and test group.
Run: .venv/bin/python -I src/train_score.py [fold ...]"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from common import *

def load(d): return np.load(os.path.join(PROC, d + ".npz"))

def training_set(devs, rng):
    Xb, Xa, la = [], [], []
    for d in devs:
        z = load(d); b = np.flatnonzero(z["y"] == 0)
        if len(b) > 300_000: b = rng.choice(b, 300_000, replace=False)
        Xb.append(z["X"][b]); a = np.flatnonzero(z["y"] == 1); Xa.append(z["X"][a]); la.append(z["label"][a])
    Xa, la = np.concatenate(Xa), np.concatenate(la)
    labs = np.unique(la); cap = 400_000 // len(labs); idx = []
    for l in labs:
        i = np.flatnonzero(la == l); idx.append(rng.choice(i, min(cap, len(i)), replace=False))
    idx = np.concatenate(idx)
    X = np.concatenate(Xb + [Xa[idx]]); y = np.r_[np.zeros(sum(len(x) for x in Xb), np.int8), np.ones(len(idx), np.int8)]
    return X, y, {l: int(min(cap, (la == l).sum())) for l in labs}

class MLP(torch.nn.Module):
    def __init__(s, f):
        super().__init__(); s.n = torch.nn.Sequential(torch.nn.Linear(f, 128), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                                                       torch.nn.Linear(128, 64), torch.nn.ReLU(), torch.nn.Dropout(0.1), torch.nn.Linear(64, 1))
    def forward(s, x): return s.n(x).squeeze(-1)

def fit_mlp(X, y, seed=7):
    torch.manual_seed(seed); dev = "cuda"
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32, device=dev); yt = torch.tensor(y, dtype=torch.float32, device=dev)
    m = MLP(X.shape[1]).to(dev); opt = torch.optim.Adam(m.parameters(), 1e-3)
    pw = torch.tensor((y == 0).sum() / max(1, (y == 1).sum()), device=dev)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pw); g = torch.Generator(device=dev).manual_seed(seed)
    for ep in range(8):
        m.train(); perm = torch.randperm(len(yt), device=dev, generator=g)
        for i in range(0, len(perm), 4096):
            b = perm[i:i + 4096]; opt.zero_grad(); lossf(m(Xt[b]), yt[b]).backward(); opt.step()
    m.eval()
    def score(Z):
        out = []
        with torch.no_grad():
            for i in range(0, len(Z), 1 << 20):
                out.append(torch.sigmoid(m(torch.tensor((Z[i:i + (1 << 20)] - mu) / sd, dtype=torch.float32, device=dev))).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0, np.float32)
    return score

def fit_rf(X, y):
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, max_features="sqrt", class_weight="balanced_subsample",
                                n_jobs=72, random_state=7).fit(X, y)
    return lambda Z: rf.predict_proba(Z)[:, 1].astype(np.float32) if len(Z) else np.zeros(0, np.float32)

def run_fold(f):
    R = roles(f); rng = np.random.default_rng(7)
    X, y, att_counts = training_set(R["train"], rng)
    ho = rng.random(len(y)) < 0.10
    # calibration pool: benign-phase benign packets, time order per device
    cal = {}
    for d in R["cal"]:
        z = load(d); m = (z["y"] == 0) & z["benign_phase"]; o = np.argsort(z["t"][m], kind="stable")
        cal[d] = (z["X"][m][o], z["t"][m][o])
    # test group
    tb, tbt, tbd, ta, tal = [], [], [], [], []
    for d in R["test"]:
        z = load(d); m = (z["y"] == 0) & z["benign_phase"]
        tb.append(z["X"][m]); tbt.append(z["t"][m]); tbd += [d] * int(m.sum())
        a = np.flatnonzero(z["y"] == 1); ta.append(z["X"][a]); tal.append(z["label"][a])
    tb, tbt, ta, tal = np.concatenate(tb), np.concatenate(tbt), np.concatenate(ta), np.concatenate(tal)
    r2 = np.random.default_rng(11); labs = np.unique(tal); cap = 300_000 // max(1, len(labs)); keep = []
    for l in labs:
        i = np.flatnonzero(tal == l); keep.append(r2.choice(i, min(cap, len(i)), replace=False))
    keep = np.concatenate(keep) if keep else np.zeros(0, int); ta, tal = ta[keep], tal[keep]
    meta = dict(fold=f, train_devices=R["train"], test_devices=R["test"], cal_devices=R["cal"], n_train=int(len(y)),
                n_train_attack=int(y.sum()), attack_counts=att_counts, n_test_benign=int(len(tb)), n_test_attack=int(len(ta)))
    for name, fit in (("rf", fit_rf), ("mlp", fit_mlp)):
        out = os.path.join(RES, "scores", f"fold{f}_{name}.npz")
        if os.path.exists(out): continue
        t0 = time.time(); score = fit(X[~ho], y[~ho]); auc = roc_auc_score(y[ho], score(X[ho]))
        arr = dict(test_benign=score(tb), test_benign_t=tbt, test_benign_dev=np.array(tbd), test_attack=score(ta), test_attack_label=tal)
        for i, d in enumerate(R["cal"]):
            arr[f"cal_{d}"] = score(cal[d][0]); arr[f"calt_{d}"] = cal[d][1]
        np.savez(out, **arr)
        m2 = dict(meta, model=name, holdout_auc=float(auc), seconds=round(time.time() - t0),
                  gpu_peak_mb=round(torch.cuda.max_memory_allocated() / 2**20) if name == "mlp" else None)
        json.dump(m2, open(out.replace(".npz", ".json"), "w"), indent=1)
        print(f"fold {f} {name} auc={auc:.4f} {m2['seconds']}s", flush=True)

if __name__ == "__main__":
    os.makedirs(os.path.join(RES, "scores"), exist_ok=True)
    for f in ([int(a) for a in sys.argv[1:]] or ATTACK_GROUPS): run_fold(f)
