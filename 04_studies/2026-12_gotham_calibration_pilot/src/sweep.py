"""Step 3: calibration sweep (arms A/B/C, k in KS, DRAWS per cell) and test evaluation.
Run: .venv/bin/python -I src/sweep.py"""
import os, sys, json, math, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from common import *
G = groups()
RANK = math.ceil((N_CAL + 1) * (1 - ALPHA))  # 1-indexed order statistic

def tail(sorted_s, tau):  # fraction strictly above tau
    return (len(sorted_s) - np.searchsorted(sorted_s, tau, side="right")) / max(1, len(sorted_s))

def runs_for(rng, n, k, L, spread):
    if spread:  # k equal consecutive parts, one run of L in each
        edges = np.linspace(0, n, k + 1).astype(int)
        return [rng.integers(edges[i], edges[i + 1] - L + 1) for i in range(k)]
    return [rng.integers(0, n - L + 1)]

def draw(rng, arm, k, cal, elig_by_group):
    L = N_CAL // k; units = []
    if k == 1 or arm == "base":
        g = rng.choice(sorted(elig_by_group)); d = rng.choice(elig_by_group[g]); s = runs_for(rng, len(cal[d]), 1, N_CAL, False)[0]
        return cal[d][s:s + N_CAL], [d]
    if arm == "A":
        gs = rng.choice(sorted(elig_by_group), k, replace=False)
        devs = [rng.choice(elig_by_group[g]) for g in gs]
        parts = [cal[d][s:s + L] for d in devs for s in runs_for(rng, len(cal[d]), 1, L, False)]
    elif arm == "B":
        ok = sorted(g for g, v in elig_by_group.items() if len(v) >= k)
        g = rng.choice(ok); devs = list(rng.choice(elig_by_group[g], k, replace=False))
        parts = [cal[d][s:s + L] for d in devs for s in runs_for(rng, len(cal[d]), 1, L, False)]
    else:  # C
        g = rng.choice(sorted(elig_by_group)); d = rng.choice(elig_by_group[g]); devs = [d]
        parts = [cal[d][s:s + L] for s in runs_for(rng, len(cal[d]), k, L, True)]
    return np.concatenate(parts), devs

if __name__ == "__main__":
    rows = []
    for f in ATTACK_GROUPS:
        for model in ("rf", "mlp"):
            z = np.load(os.path.join(RES, "scores", f"fold{f}_{model}.npz"))
            cal = {}
            for k in z.files:
                if k.startswith("cal_"):
                    d = k[4:]; s, t = z[k], z["calt_" + d]
                    if len(s) >= N_CAL: cal[d] = s[np.argsort(t, kind="stable")]
            elig_by_group = {}
            for d in cal: elig_by_group.setdefault(G[d], []).append(d)
            tb = np.sort(z["test_benign"]); ta = np.sort(z["test_attack"])
            w = pd.DataFrame(dict(s=z["test_benign"], d=z["test_benign_dev"], w=np.floor(z["test_benign_t"] / 10)))
            wmax = np.sort(w.groupby(["d", "w"])["s"].max().to_numpy())
            for arm in ("base", "A", "B", "C"):
                for k in ([1] if arm == "base" else [x for x in KS if x > 1]):
                    if arm == "A" and len(elig_by_group) < k: continue
                    if arm == "B" and not any(len(v) >= k for v in elig_by_group.values()): continue
                    seed = zlib.crc32(f"{f}|{model}|{arm}|{k}".encode())
                    rng = np.random.default_rng(seed)
                    for i in range(DRAWS):
                        c, devs = draw(rng, arm, k, cal, elig_by_group)
                        assert len(c) == N_CAL
                        tau = np.sort(c)[RANK - 1]
                        rows.append(dict(fold=f, model=model, arm=arm, k=k, draw=i, tau=float(tau),
                                         fpr=tail(tb, tau), fpr_win=tail(wmax, tau), recall=tail(ta, tau),
                                         n_units=len(set(devs)), n_groups=len({G[d] for d in devs})))
            print("fold", f, model, "eligible devices", len(cal), "groups", len(elig_by_group), flush=True)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(RES, "sweep_draws.csv.gz"), index=False)
    print("rows", len(df))
