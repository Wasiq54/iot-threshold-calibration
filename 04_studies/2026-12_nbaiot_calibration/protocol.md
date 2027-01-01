# Evaluation protocol v2: N-BaIoT calibration-diversity study (Paper 1)

- **v1:** written 2026-12-14 (`_superseded/protocol_v1_2026-12-14.md`).
- **v2:** written 2026-12-14 after the Step 1 red-team review (`step1_protocol_review.md`), before any model was trained or scored.
- **Frozen:** the sha256 of this file is recorded in `experiment_log.md` at freeze. Any later change goes under **Deviations**, dated and explained, and is written before the results it affects exist.

## 1. Question, hypothesis and outcomes

- **Question (Q003):** the detector is fixed and every threshold uses the same number N of benign calibration rows. Does drawing those rows from k distinct devices give a false-alarm rate on an unseen device closer to the target α than drawing them from k time segments of one device?
- **H1:** in the primary setting at k = 4, arm A (distinct devices) has a lower mean |FPR_test − α| than arm C (time segments of one device).
- **Primary outcome:** for each held-out test device d, the mean over all draws of |FPR_test − α|.
- **Secondary outcomes:**
  - signed FPR_test − α, P(FPR_test > 2α), and the worst device
  - recall at the same threshold, per botnet family
  - recall regret = recall at τ*_d − recall at τ, where τ*_d is the (1−α) quantile of d's evaluation benign scores. Regret is negative when τ < τ*_d.

## 2. Data

- **Source:** UCI N-BaIoT (doi:10.24432/C5RC8J, CC BY 4.0), downloaded by the user from UCI.
  - Archive `02_datasets/downloads/nbaiot/N-BaIoT.zip`, sha256 3f133992eeefe5fc1c1ffcfcf09ce45e33eb3931b6523dd5b199f75acbbb2f00.
  - Inventory: `02_datasets/records/nbaiot_inventory.md`.
- **Contents:** 9 devices, 115 damped-window features with no identifiers or timestamps, and 7,062,606 rows.
  - Benign rows: 13,113–175,240 per device, with zero exact overlap between devices.
  - Devices 3 and 7 have no Mirai rows.
- **Row order:** file row order is time order. Supported by Step 1: the lag-1 autocorrelation of `MI_dir_L0.01_weight` is 0.28–1.00 in file order versus about 0 when shuffled. "First/last x%" and "contiguous run" refer to this order.
- **Labels:** benign = 0; any Gafgyt or Mirai row = 1.
- **Known issue:** 93–100% of attack rows are block-copied across devices (Gafgyt across all 9; Mirai within {1,4}, {2,8,9} and {5,6}).
  - Detectors are trained on benign rows only, so these copies cannot leak.
  - Recall values across test devices are not independent and are never used as independent evidence.

## 3. Models

Trained on benign rows of training-role devices only. Hyperparameters are fixed and never tuned on calibration or test data.

- **Preprocessing:** z-score using training-row mean and standard deviation, with a standard-deviation floor of 1e-6.
  - Step 3 may change this once (for example, by adding log1p for heavy-tailed features), using only the per-device baseline and before any fold model exists. Any change is recorded as a deviation.
- **AE (primary):**
  - Layers: 115 → 86 → 58 → 38 → 29 → 38 → 58 → 86 → 115, with tanh hidden layers and a linear output.
  - Training: MSE loss, Adam (learning rate 1e-3), batch 1,024, at most 30 epochs, seed 7, on the GPU.
  - Early stopping: patience 3 on validation rows, which are the last 10% in row order of each training device's training rows.
  - Training rows: capped at 100,000 per device, as an evenly spaced subsample in row order.
  - Score: per-row mean squared reconstruction error.
- **IF (secondary):** IsolationForest with 200 trees, max_samples 256 and seed 7, fitted on the same standardised training rows. Score: −score_samples.

## 4. Roles and splits

- **Test device:** each d ∈ {1,…,9} is held out (9 folds).
  - Its benign rows split in row order into a **reserve** (first 30%, used only by arm T) and an **evaluation** set (last 70%, used for FPR in every arm).
  - All of d's attack rows are used for recall.
- **S1 (primary): disjoint calibration devices.**
  - For each d, use R = 20 random partitions of the other 8 devices into 4 training and 4 calibration devices (seed 1000·d + r).
  - The calibration pool is all benign rows of the calibration devices.
  - k ∈ {1, 2, 4}.
- **S2 (secondary): calibrate on held-out time of the training devices.**
  - Per d, one model is trained on the first 70% of the benign rows of all 8 other devices (cap and validation rules apply within this part).
  - The calibration pool is the last 30% of each of those devices.
  - k ∈ {1, 2, 4, 8}.
- **Checks for every fold:**
  - No device has two roles (S1).
  - The test device is never used in training or calibration.
  - No exact row is shared across roles.
  - The scaler and early stopping use training-role rows only.

## 5. Calibration arms and threshold rules

- **Budget and target:** N = 1,000 rows and α = 0.01 (primary). Sensitivity settings: N = 5,000 and α = 0.001.
- **Unit:** a contiguous run with a random start.
- **Eligibility:** a unit is eligible only if its pool (or part) holds the rows required. Ineligible cells are reported as missing.
- **Arms:**
  - **k = 1 baseline:** one run of N rows from one calibration device chosen uniformly.
  - **A:** k distinct calibration devices chosen uniformly, one run of N/k rows each.
  - **C:** one calibration device chosen uniformly; its pool is cut into k equal consecutive parts, with one run of N/k rows per part.
  - **T (reference):** one run of n_t ∈ {100, 300, 1,000} rows from the test device's reserve.
- **Rules:**
  - **R1 (primary):** τ is the ⌈(n+1)(1−α)⌉-th smallest calibration score; a row alarms if its score > τ.
  - **R2:** τ is the maximum, over units, of each unit's empirical (1−α) quantile.
  - Notes: with equal per-unit counts, the group-balanced quantile of Lee et al. equals R1. The one-draw-per-group rule of Dunn et al. needs k ≥ 1/α, which is infeasible here.
- **Draws:**
  - S1: 25 per (d, partition, arm, k), so 500 per (d, arm, k).
  - S2 and T: 500 per (d, arm, k or n_t).
  - Seeds are fixed per cell.
- **Compute rule:** R may be reduced from 20 to 10 only on wall-time grounds measured on the first fold, before any outcome is computed. This would be recorded as a deviation.

## 6. Evaluation and statistics

- **FPR:** measured on the test device's evaluation rows (last 70%).
- **Recall:** measured on at most 200,000 attack rows per family, sampled with equal shares per attack type (seed 11). Unique-row recall is reported as a sensitivity check.
- **Statistics:**
  - The units of evidence are the 9 test devices.
  - Per device, D_d = mean|FPR − α| under A − mean|FPR − α| under C (primary setting).
  - Reported: the one-sided Wilcoxon signed-rank test on D_d (H1: D_d < 0), the median D_d with a 95% bootstrap CI over devices (10,000 resamples, seed 13), and the sign count.
  - Monte Carlo intervals over draws describe simulation error only.
  - Same-vendor pairs ({5,6}, {8,9}) are flagged as not fully independent.

## 7. Decision rule (primary setting: S1, AE, R1, N = 1,000, α = 0.01, k = 4)

- **Supports H1:**
  - the Wilcoxon one-sided p < 0.05,
  - D_d < 0 for at least 7 of 9 devices, and
  - the median over devices of (A's mean recall regret − C's) is at most 2 percentage points.
- **Against H1:** D_d < 0 for at most 4 of 9 devices.
- **Otherwise:** inconclusive.
- **Ties:** equal values count as "not lower".
- **Secondary contrasts** are reported descriptively with no decision: A(k=4) vs k = 1, A vs T, IF, S2, R2 and the sensitivity settings.

## 8. Steps and gates

Each step writes `checkpoints/stepN_*.json`. Its check script exits non-zero on any failure, and the next step starts only after a pass.

1. **Protocol review and freeze.** Check: `src/step1_feasibility.py` confirms that every cell can be filled.
2. **Data cache and environment.** Check: counts match the inventory, dtype is float32, there are no NaN or inf values, row order is kept, and the environment is recorded.
3. **Per-device AE baseline** (Meidan-style: first 2/3 benign for training, tested on the last 1/3 plus attacks). This checks the pipeline only. Gate: ROC-AUC ≥ 0.99 on at least 7 of 9 devices.
4. **Fold models** (S1: 9 × R; S2: 9), with every needed row scored. Check: roles, leakage, finite scores and convergence logs.
5. **Sweep and decision.** Check first, as a known-answer test: on synthetic i.i.d. scores the conformal FPR lies within the binomial 99% interval. Then arm composition and draw counts are checked, and the decision rule is applied mechanically to `results/decision.json`.
6. **Comparisons and robustness:** IF, S2, R2, T, the sensitivity settings and the Gotham mechanism study (amendment frozen first).
7. **Reproduction:** a fresh rerun from the cache reproduces `results/` exactly (or within float tolerance for GPU).

## 9. Threats to validity

- Only 9 devices from one lab, with same-vendor pairs.
- Dependent consecutive rows (damped windows).
- Two botnet families only, with attack rows copied across devices.
- No timestamps, so no per-hour alert rate.
- With a fixed detector, calibration moves along the FPR/recall trade-off only.

## Deviations

None yet.
