"""Step 4: summaries, pre-registered decision, figure. Run: .venv/bin/python -I src/report.py"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
df = pd.read_csv(os.path.join(RES, "sweep_draws.csv.gz"))
df["exceed"] = df.fpr > 2 * ALPHA
# k=1 baseline is shared by all arms
base = df[df.arm == "base"]
full = pd.concat([df[df.arm != "base"]] + [base.assign(arm=a) for a in "ABC"])
summ = full.groupby(["fold", "model", "arm", "k"]).agg(p_exceed=("exceed", "mean"), fpr_mean=("fpr", "mean"),
        fpr_p90=("fpr", lambda x: np.quantile(x, 0.9)), fpr_win_mean=("fpr_win", "mean"),
        recall_median=("recall", "median"), recall_mean=("recall", "mean"), draws=("fpr", "size")).reset_index()
summ.to_csv(os.path.join(RES, "summary_by_fold.csv"), index=False)
pooled = summ.groupby(["model", "arm", "k"])[["p_exceed", "fpr_mean", "fpr_p90", "fpr_win_mean", "recall_median"]].mean().reset_index()
pooled.to_csv(os.path.join(RES, "summary_pooled.csv"), index=False)

def boot_diff(a, b, B=1000, seed=3):  # Monte Carlo uncertainty over draws only
    r = np.random.default_rng(seed); a, b = np.asarray(a, float), np.asarray(b, float)
    d = [r.choice(a, len(a)).mean() - r.choice(b, len(b)).mean() for _ in range(B)]
    return [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]

dec = {}; supports_all = True; against_combos = 0
for model in ("rf", "mlp"):
    for k in (4, 8):
        s = summ[(summ.model == model) & (summ.k == k)].pivot(index="fold", columns="arm")
        pA, pB, pC = s["p_exceed"]["A"], s["p_exceed"].get("B"), s["p_exceed"]["C"]
        rA, rC = s["recall_median"]["A"], s["recall_median"]["C"]
        beats = int(((pA < pB) & (pA < pC) & (rA >= rC - 0.02)).sum()) if pB is not None else 0
        not_lower = int((pA >= pC).sum())
        cis = {int(f): dict(A_minus_C=boot_diff(df[(df.fold == f) & (df.model == model) & (df.arm == "A") & (df.k == k)].exceed,
                                                  df[(df.fold == f) & (df.model == model) & (df.arm == "C") & (df.k == k)].exceed))
               for f in s.index}
        dec[f"{model}_k{k}"] = dict(folds_A_beats_B_and_C_with_recall_ok=beats, folds_A_not_lower_than_C=not_lower,
                                     p_exceed=s["p_exceed"].round(4).to_dict(), recall_median=s["recall_median"].round(4).to_dict(), mc_ci=cis)
        supports_all &= beats >= 4; against_combos += not_lower >= 3
verdict = "supports H1" if supports_all else ("against H1" if against_combos >= 3 else "inconclusive")
json.dump(dict(verdict=verdict, rule="see protocol.md decision rule and deviations", details=dec), open(os.path.join(RES, "decision.json"), "w"), indent=1, default=str)
# figure: P(FPR > 2 alpha) vs k per arm, per fold, both models
fig, ax = plt.subplots(2, len(ATTACK_GROUPS), figsize=(4 * len(ATTACK_GROUPS), 7), sharey=True)
for i, model in enumerate(("rf", "mlp")):
    for j, f in enumerate(ATTACK_GROUPS):
        a = ax[i, j]
        for arm, c in (("A", "#1f77b4"), ("B", "#ff7f0e"), ("C", "#2ca02c")):
            q = summ[(summ.model == model) & (summ.fold == f) & (summ.arm == arm)].sort_values("k")
            a.plot(q.k, q.p_exceed, marker="o", color=c, label={"A": "A: k groups", "B": "B: k replicas", "C": "C: k time runs"}[arm])
        a.set_xscale("log", base=2); a.set_xticks(KS); a.set_xticklabels(KS); a.set_title(f"{model.upper()} — held-out G{f}")
        if j == 0: a.set_ylabel("P(test FPR > 2%)")
        if i == 1: a.set_xlabel("k calibration units (N = 1,000 fixed)")
ax[0, 0].legend(fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(RES, "p_exceed_vs_k.png"), dpi=130)
print("verdict:", verdict)
print(pooled.round(4).to_string(index=False))
