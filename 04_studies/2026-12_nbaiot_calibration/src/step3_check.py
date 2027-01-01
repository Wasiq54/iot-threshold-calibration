"""Step 3 gate (protocol v2, section 8). Exit code 1 on failure.

Gate: ROC-AUC >= 0.99 on at least 7 of 9 devices. Also: all scores finite, every model
converged to a finite validation loss, and a known-answer test of the AE scorer (an AE must
score shuffled-feature noise higher than its own training distribution).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ae import score_ae, train_ae  # noqa: E402
from common import CKPT, DEVICES, RESULTS, load_benign, write_json  # noqa: E402


def main():
    r = json.loads((RESULTS / "step3_baseline.json").read_text())["per_device"]
    fails = []
    aucs = {d: r[str(d)]["auc"] for d in DEVICES}
    n_ok = sum(a >= 0.99 for a in aucs.values())
    if n_ok < 7:
        fails.append(f"AUC >= 0.99 on only {n_ok}/9 devices")
    for d in DEVICES:
        if not r[str(d)]["scores_finite"] or not r[str(d)]["finite_val"]:
            fails.append(f"dev{d}: non-finite scores or validation loss")
    # Known-answer test: column-shuffled rows break feature correlations -> higher MSE.
    X = np.asarray(load_benign(9))[:20000]
    model, sc, _ = train_ae([X])
    rng = np.random.default_rng(0)
    Xs = np.column_stack([rng.permutation(X[:, j]) for j in range(X.shape[1])])
    ka = float(np.median(score_ae(model, sc, Xs)) / np.median(score_ae(model, sc, X)))
    if ka <= 2:
        fails.append(f"known-answer test failed: shuffled/real median MSE ratio {ka:.2f}")
    res = {"auc": aucs, "devices_auc_ge_0.99": n_ok, "known_answer_ratio": ka,
           "failures": fails, "passed": not fails}
    write_json(CKPT / "step3_check.json", res)
    print(json.dumps(res))
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
