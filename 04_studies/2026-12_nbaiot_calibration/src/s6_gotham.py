"""Step 6 Gotham mechanism study (amendment 03 §4; secondary, descriptive, no p-values for inference).

Re-analysis of the frozen Gotham pilot (read-only): its fixed RF and MLP models, folds, arms (A: k behaviour groups;
B: k replicas of one type; C: k periods of one device) and draws (results/sweep_draws.csv.gz). Outcomes in Paper 1's
terms per fold, model, arm and k: mean |FPR - a|, signed FPR - a, P(FPR > 2a), mean recall regret against the pilot's
oracle threshold (results/exploratory_oracle.csv), median tau. Contrasts A-B, A-C, B-C per k. Headline: the largest k
at which all three arms exist in every fold. The pilot's own pre-registered decision is reported unchanged.
Writes results/s6_gotham.json and results/s6_gotham_cells.csv. Tested by tests/test_s6.py.

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/src/s6_gotham.py
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, ROOT, write_json  # noqa: E402

PILOT = ROOT / "04_studies" / "2026-12_gotham_calibration_pilot"
ALPHA = 0.01   # pilot common.py: N_CAL, ALPHA = 1000, 0.01


def cell_metrics(draws, oracle, alpha=ALPHA):
    d = draws.copy()
    d["absdev"] = (d.fpr - alpha).abs()
    d["signed"] = d.fpr - alpha
    d["over2a"] = d.fpr > 2 * alpha
    g = d.groupby(["fold", "model", "arm", "k"]).agg(n_draws=("fpr", "size"), absdev=("absdev", "mean"), signed=("signed", "mean"),
                                                     p_over2a=("over2a", "mean"), median_tau=("tau", "median"),
                                                     recall=("recall", "mean")).reset_index()
    orc = oracle.groupby(["fold", "model"]).oracle_recall.first().reset_index()
    g = g.merge(orc, on=["fold", "model"], how="left")
    g["regret"] = g.oracle_recall - g.recall
    return g


def headline_k(cells):
    ks = []
    for _, g in cells.groupby("fold"):
        full = [k for k, h in g.groupby("k") if {"A", "B", "C"} <= set(h.arm)]
        ks.append(max(full) if full else 0)
    return int(min(ks))


def pilot_verdict(doc):
    """The pilot's pre-registered decision, stored under 'verdict' in its results/decision.json (strict: KeyError if absent)."""
    return doc["verdict"]


def main():
    files = {p: PILOT / "results" / p for p in ("sweep_draws.csv.gz", "exploratory_oracle.csv", "decision.json")}
    draws, oracle = pd.read_csv(files["sweep_draws.csv.gz"]), pd.read_csv(files["exploratory_oracle.csv"])
    cells = cell_metrics(draws, oracle)
    cells.to_csv(RESULTS / "s6_gotham_cells.csv", index=False)
    kh = headline_k(cells)
    out = {"note": "Secondary, descriptive (amendment 03 §4). Simulated traffic, one 2-hour window, 5 folds.",
           "inputs_sha256": {p: hashlib.sha256(f.read_bytes()).hexdigest() for p, f in files.items()},
           "pilot_preregistered_decision": pilot_verdict(json.loads(files["decision.json"].read_text())),
           "alpha": ALPHA, "headline_k": kh, "contrasts": {}}
    for model in sorted(cells.model.unique()):
        for k in sorted(cells[cells.arm.isin(["A", "B", "C"])].k.unique()):
            c = cells[(cells.model == model) & (cells.k == k)].set_index(["arm", "fold"])
            for a1, a2 in (("A", "B"), ("A", "C"), ("B", "C")):
                folds = sorted(set(c.loc[a1].index) & set(c.loc[a2].index))
                res = {}
                for col in ("absdev", "signed", "p_over2a", "regret", "median_tau"):
                    x = np.array([c.loc[(a1, f), col] - c.loc[(a2, f), col] for f in folds])
                    res[col] = {"per_fold": dict(zip(map(str, folds), x.tolist())), "median": float(np.median(x)),
                                "n_negative": int((x < 0).sum())}
                out["contrasts"][f"{model}_k{k}_{a1}-{a2}"] = {"folds": len(folds), **res}
    hl = cells[cells.k == kh].groupby(["model", "arm"])[["absdev", "signed", "p_over2a", "regret"]].median()
    out["headline_medians_over_folds"] = {f"{m}_{a}": v for (m, a), v in hl.to_dict(orient="index").items()}
    base = cells[cells.arm == "base"].groupby("model")[["absdev", "regret"]].median()
    out["base_k1_medians_over_folds"] = base.to_dict(orient="index")
    write_json(RESULTS / "s6_gotham.json", out)
    print(json.dumps({k: v for k, v in out.items() if k != "contrasts"}, indent=1, default=str))


if __name__ == "__main__":
    main()
