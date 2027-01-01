"""EXPLORATORY (not pre-registered): compare each arm with an oracle threshold set on the test group's own benign scores at alpha.
Run: .venv/bin/python -I src/exploratory_oracle.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from common import *
df = pd.read_csv(os.path.join(RES, "sweep_draws.csv.gz")); rows = []
for f in ATTACK_GROUPS:
    for model in ("rf", "mlp"):
        z = np.load(os.path.join(RES, "scores", f"fold{f}_{model}.npz"))
        tb, ta = np.sort(z["test_benign"]), np.sort(z["test_attack"])
        tau = np.quantile(tb, 1 - ALPHA, method="higher")
        rec_or = (len(ta) - np.searchsorted(ta, tau, side="right")) / len(ta)
        fpr_or = (len(tb) - np.searchsorted(tb, tau, side="right")) / len(tb)
        q = df[(df.fold == f) & (df.model == model)]
        for (arm, k), g in q.groupby(["arm", "k"]):
            rows.append(dict(fold=f, model=model, arm=arm, k=k, oracle_fpr=fpr_or, oracle_recall=rec_or,
                             mean_abs_fpr_error=float((g.fpr - ALPHA).abs().mean()), p_fpr_below_half_alpha=float((g.fpr < ALPHA / 2).mean()),
                             mean_recall_regret=float((rec_or - g.recall).mean())))
o = pd.DataFrame(rows); o.to_csv(os.path.join(RES, "exploratory_oracle.csv"), index=False)
print(o[o.k.isin([1, 8])].pivot_table(index=["model", "fold"], columns=["arm", "k"], values="mean_recall_regret").round(3).to_string())
print(o.groupby(["model", "fold"])[["oracle_fpr", "oracle_recall"]].first().round(4).to_string())
print(o.groupby(["model", "arm", "k"])[["mean_abs_fpr_error", "mean_recall_regret"]].mean().round(4).to_string())
