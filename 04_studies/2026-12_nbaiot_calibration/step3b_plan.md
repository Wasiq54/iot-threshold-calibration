# Step 3b plan: pre-training data audit (written 2026-12-14, before any audit is run)

- **Purpose:** before any fold model is trained, show that the data and the training set-up cannot make the study wrong. Check for:
  - leakage
  - duplicate artefacts
  - label conflicts
  - imbalance
  - numerical pathologies
  - drift
  - undertraining
- **Blindness rule:** every decision here uses only data properties and training-role validation loss. No calibration threshold, FPR or recall on a test device is computed in Step 3b, so the fixes cannot be tuned towards the hypothesis.
- **Tools:** `src/audit_lib.py`, unit-tested by `tests/test_s3b.py` on synthetic known answers before any real data is touched.
- **Runs:** `src/step3b_audit.py` (CPU) and `src/step3b_convergence.py` (GPU).
- **Check:** `src/step3b_audit_check.py`.

| ID | What is measured | Limit / pre-stated rule | Fix if limit broken |
|---|---|---|---|
| D1 | Exact benign-row overlap between any two devices | Must be 0 | Amendment: remove shared rows from both roles |
| D2 | Benign rows identical to any attack row (same device, and any device) | Report counts. Flag if > 0.1% of any device's benign rows | Report as irreducible label conflict; no relabelling |
| D3 | Within-device benign duplicate rows | Report | None by design: these are real repeated network states at different times. Removing them would change the time structure and the FPR estimand (share of benign windows that alarm). Cross-role effects are covered by D1 and D4 |
| D4 | Exact overlap across same-device role boundaries: reserve ↔ evaluation (arm T); S2 train ↔ S2 pool; train ↔ validation (early stopping) | Report percentages | If reserve ↔ evaluation overlap > 5% on any device: add a pre-registered "deduplicated T" sensitivity (amendment). No change to primary arms (A and C use other devices; D1 = 0) |
| D5 | Attack rows: within-device duplicates and cross-device copies | Report (known issue) | None. Benign-only training means no leakage; recall is never independent evidence (protocol §2); unique-row recall is already a sensitivity check |
| P1 | Repeated S1 partitions (the same train/calib split drawn twice for one test device) | Must be 0 repeats | Amendment: redraw 20 **distinct** partitions per device without replacement (seed 1000·d); v1 file moved to `_superseded/` |
| F1 | Features with std < 1e-6 in training rows (scaler floor active), per S1 fold (180), S2 fold (9) and per-device baseline | Must be 0 | Amendment: drop the affected features from all models |
| F2 | Non-finite standardised values on test-device evaluation rows (all 180 S1 folds) | Must be 0 | Amendment required |
| F3 | Extremes and heavy tails: max \|z\|, share of entries with \|z\| > 10 on held-out devices; per-feature skew | Report only. Shift to unseen devices is the studied effect, and the per-device baseline passed (AUC ≥ 0.99 on 9/9), so the protocol's one-time preprocessing change is not triggered | None |
| F4 | Exactly identical feature columns | Report | None (harmless for AE and IF) |
| I1 | Benign rows per device; per-device share of capped training rows in each S1 fold; evaluation rows per device | Report. Expected false alarms at α = 0.01 must be ≥ 50 per device | If < 50: the device is reported as underpowered (none expected; the minimum is 91.8) |
| T1 | Within-device drift: mean KS over 115 features, reserve vs evaluation and S2 train vs pool (evenly spaced subsample of 5,000 rows per part) | Report | Flag devices whose drift exceeds the median between-device distance. Interpret T and C for them with care |
| T2 | Between-device distance: mean KS, 9 × 9 | Report (later used as a device descriptor for confounds) | None |
| C1 | **AE convergence (the S3 reviewer's finding).** Long runs (max 400 epochs, patience 20) on the 9 per-device baselines, the S1 folds with the fewest, median and most training rows, and S2 fold d = 1. gap(E) = (best validation MSE within E epochs − best overall) / best overall, for E ∈ {30, 50, 100, 150, 200, 300} | E* = the smallest E with median gap ≤ 2% **and** max gap ≤ 5% over configurations. If none qualifies, E* = 400 | Amendment: max_epochs = E*. Patience is raised from 3 to 10 if patience 3 would have stopped any configuration with gap > 5% |
| C2 | Pipeline re-check with E* (Step 3 design, per-device) | ROC-AUC ≥ 0.99 on ≥ 7/9; scores finite | Stop and review |

**Exit:** `checkpoints/step3b_audit_check.json` must show `passed: true`. It checks:
- every item above is measured
- every "must" limit is met, or the named amendment is written, frozen and listed in `configs/frozen_hashes.json`
- C2 passes

The supervisor review (`checkpoints/step3b_review.md`) must end with `GATE: PASS`.
