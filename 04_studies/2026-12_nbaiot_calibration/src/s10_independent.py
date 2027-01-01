"""Independent check of Test A and Test B (amendment 09). Shares no code with s10_level.py or the study modules.

Rebuilds every threshold from the recorded calibration units and saved scores (not from the saved thresholds), derives the
UNSW partitions again, counts alarms directly on unsorted scores, and compares with results/s10_level.json (1e-9).
Usage: s10_independent.py compute <N-BaIoT|UNSW> <part> <parts>   then   s10_independent.py compare
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

S = Path(__file__).resolve().parents[1]
TMP = S / "runs" / "s10_ind"
LEV = [0.0] * 41
for j in range(41):
    LEV[j] = math.pow(10, (j - 20) / 10)
KEY = {("A", 4): "A4", ("C", 4): "C4", ("base", 1): "k1"}


def unsw_parts():
    names = [x["index"] for x in json.loads((S / "configs/amendment_02.json").read_text())["devices"]]
    out = {}
    for d in names:
        g, seen, r = np.random.default_rng((2, d)), [], 0
        while r < 20:
            p = g.choice([x for x in names if x != d], size=8, replace=False).tolist()
            q = (sorted(p[:4]), sorted(p[4:]))
            if q not in seen:
                seen.append(q)
                out[(d, r)] = q
                r += 1
    return out, names


def compute(ds, part, parts):
    nb = ds == "N-BaIoT"
    if nb:
        f = json.loads((S / "configs/amendment_01.json").read_text())["s1_partitions_file"]
        P = {(int(d), r): (sorted(p["train"]), sorted(p["calib"])) for d, v in json.loads((S / f).read_text()).items() for r, p in enumerate(v)}
        names = list(range(1, 10))
        U = pd.read_csv(S / "results/step5_units.csv.gz", low_memory=False)
        U = U[U.scen == "S1"]
        if "fset" in U: U = U[U.fset == "F100"]
        if "variant" in U: U = U[U.variant == "F100"]
    else:
        P, names = unsw_parts()
        U = pd.read_csv(S / "results/s6_unsw_units.csv.gz", low_memory=False)
        U = U[U.fset == "F100"]
    U = U[(U.N == 1000) & (U.alpha == 0.01) & (U.arm != "T")]
    G = {k: v for k, v in U.groupby(["d", "r"])}
    out = []
    for i, ((d, r), (tr, ca)) in enumerate(sorted(P.items())):
        if i % parts != part:
            continue
        fn = S / (f"data/scores/F100/AE_S1_T{''.join(map(str, tr))}.npz" if nb else "data/scores_unsw/F100/AE_S1_U" + "-".join("%02d" % x for x in tr) + ".npz")
        Z = np.load(fn)
        sc = {c: Z[f"benign_{c}"].astype(float) for c in names if c not in tr}
        e = sc[d][int(math.floor(0.3 * len(sc[d]))):]
        n = len(e)
        for (arm, k), g in G[(d, r)].groupby(["arm", "k"]):
            if (arm, k) not in KEY:
                continue
            tot, cnt = np.zeros(41), 0
            for _, h in g.groupby("draw"):
                v = np.concatenate([sc[int(c)][int(a):int(a + m)] for c, a, m in zip(h.device, h.start, h.length)])
                assert len(v) == 1000
                t = np.partition(v, 990)[990]          # rank ceil(1001 * .99) = 991
                bins = np.array([(t * c) for c in LEV])
                hist = np.bincount(np.digitize(e, bins, right=True), minlength=42)
                above = hist[::-1].cumsum()[::-1][1:]
                tot += np.array([abs(math.log10((a / n + 1 / n) / .01)) for a in above])
                cnt += 1
            out.append([d, r, KEY[(arm, k)], cnt] + tot.tolist())

        def pooled(cs):
            v = np.concatenate([sc[c] for c in cs]); w = np.concatenate([np.ones(len(sc[c])) / len(sc[c]) for c in cs]) / len(cs)
            z = pd.DataFrame({"v": v, "w": w}).groupby("v").w.sum().sort_index()
            return z.index[np.argmax(z.cumsum().to_numpy() >= 0.99 - 1e-10)]
        er = lambda t: abs(math.log10(((e > t).sum() / n + 1 / n) / .01))
        b2 = np.mean([er(np.sort(sc[c])[math.ceil((len(sc[c]) + 1) * .99 - 1e-12) - 1]) for c in ca])
        out.append([d, r, "B", 1, er(pooled(ca)), b2] + ([er(pooled([c for c in sc if c != d]))] if not nb else [np.nan]) + [np.nan] * 38)
    TMP.mkdir(exist_ok=True)
    pd.DataFrame(out).to_csv(TMP / f"{ds}_{part}.csv", index=False)


def signed_rank_less(D):
    """Exact one-sided p by dynamic programming over doubled ranks (no zeros expected)."""
    D = np.asarray(D); D = D[D != 0]
    R = (2 * rankdata(np.abs(D))).astype(int); w = int(R[D > 0].sum())
    c = {0: 1}
    for x in R:
        q = dict(c)
        for s, m in c.items():
            q[s + x] = q.get(s + x, 0) + m
        c = q
    return sum(m for s, m in c.items() if s <= w) / 2 ** len(D)


def compare():
    J = json.loads((S / "results/s10_level.json").read_text()); worst = 0
    for ds in ("N-BaIoT", "UNSW"):
        X = pd.concat([pd.read_csv(f) for f in sorted(TMP.glob(f"{ds}_*.csv"))]); X.columns = ["d", "r", "arm", "cnt"] + list(range(41))
        dv = sorted(X.d.unique()); M = {}
        for a in ("A4", "C4", "k1"):
            x = X[X.arm == a].groupby("d"); M[a] = (x[list(range(41))].sum().div(x.cnt.sum(), axis=0)).loc[dv].to_numpy()
        own = {}
        for a, E in M.items():
            own[a] = []
            for i in range(len(dv)):
                m = [np.mean([E[k][j] for k in range(len(dv)) if k != i]) for j in range(41)]
                j = sorted(range(41), key=lambda j: (round(m[j] - min(m), 12), abs(j - 20)))[0]
                own[a].append(E[i][j]); worst = max(worst, abs(LEV[j] - J[ds]["arms"][a + "_own"]["c"][i]))
        c1 = {a: M[a][:, 20] for a in M}
        B = X[X.arm == "B"].groupby("d")[[0, 1, 2]].mean().loc[dv]
        T = {"A1_A4own_vs_C4own": np.subtract(own["A4"], own["C4"]), "A2_A4c1_vs_C4own": c1["A4"] - own["C4"], "A3_A4own_vs_k1own": np.subtract(own["A4"], own["k1"]),
             "A3_A4c1_vs_k1own": c1["A4"] - own["k1"], "replay_A4c1_vs_C4c1": c1["A4"] - c1["C4"]}
        for q, D in T.items():
            g = J[ds][q]; dm = float(np.max(np.abs(D - np.array(g["D"])))); p = signed_rank_less(D); worst = max(worst, dm, abs(p - g["p_less"]))
            print(ds, q, "max diff", f"{dm:.1e}", "p", round(p, 6), round(g["p_less"], 6))
        for j, b in enumerate(["B1", "B2"] + (["B3"] if ds == "UNSW" else [])):
            dm = float(np.max(np.abs((c1["A4"] - B[j].to_numpy()) - np.array(J[ds][b]["A4_vs"]["D"])))); worst = max(worst, dm); print(ds, b, f"{dm:.1e}")
    print("WORST", worst, "PASS" if worst < 1e-9 else "FAIL")


if __name__ == "__main__":
    compute(sys.argv[2], int(sys.argv[3]), int(sys.argv[4])) if sys.argv[1] == "compute" else compare()
