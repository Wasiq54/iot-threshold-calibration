# Morning report: Gotham calibration-diversity pilot (2026-12-13)

## Result in plain words

The pre-registered decision rule gives **inconclusive**. Exploratory checks, added afterwards and labelled as such, show a promising pattern for Random Forest and a failure for the MLP.

- **What was tested.** The models were fixed, and every threshold used 1,000 normal packets. The arms differed in where those packets came from:
  - **A:** k different device groups
  - **B:** k copies of one device type
  - **C:** k time periods of one device
- **Random Forest.** At k = 8, arm A brought the false-alarm rate on unseen device groups close to the 1% target. The average error fell from 17.5 to 1.5 percentage points, and attack detection was almost unchanged. Arms B and C did not improve. This suggests that diverse devices, not just extra or spread-out data, caused the gain.
- **MLP.** Arm A also reached the target, but nearly all attack detection was lost. The MLP gives unseen normal traffic near-certain attack scores, so a "safe" threshold hides attacks too.
- **Why the rule was inconclusive.** In 2 of 5 folds per model, no arm ever exceeded 2% false alarms. These floor ties count against A under the rule. Two folds also contain very few normal packets: 474 and 2,554.
- **Cameras held out (fold 11).** At a 0.5 threshold, 99–100% of the cameras' normal video packets were flagged as attacks. None of their packet patterns appear in training. This is the unseen-device false-alarm problem in its clearest form.

## Was the work done correctly?

- **Protocol.** Pre-registered in `protocol.md` before any model was trained. Every later change is listed there with its time and reason, and all were made before the results they affect.
- **Step checks.** All passed; files are in `checkpoints/`.
  - Step 1: no identifier features, no duplicate packets across files, and counts match the inventory.
  - Step 2: no device, group, or exact packet appears in two roles, and all scores are valid.
  - Step 3: every arm has the intended composition, with 400 draws in each cell.
- **Uncertainty.** Only 5 held-out groups exist, so the evidence is weak whichever way the result points. Monte Carlo intervals reflect the random draws, not the variation between device groups.

## Limitations to state in any paper

- Gotham traffic is simulated, and all normal traffic comes from one 2-hour window.
- Only 5 attack-bearing groups are available, and the behaviour groups come from a heuristic distance threshold.
- At k = 8, arm B can use only two groups (predictive-maintenance and cooler-motor), so its k = 8 result mostly reflects those groups.
- With a fixed model, a threshold only moves along the trade-off between false alarms and detection. Calibration can improve how reliably the target is met, not the detector itself.

## Recommended next steps

1. **Reframe the outcome:** report the gap from the target FPR and the recall lost relative to an oracle threshold. Fix these outcomes in advance for N-BaIoT.
2. **N-BaIoT:** download it and repeat the analysis. UCI ran at about 8 KB/s tonight, so try again later or at another time of day. The partial file is `02_datasets/downloads/nbaiot/nbaiot.zip.part`.
3. **Comparison rules:** add group-balanced and one-record-per-group thresholds (Lee et al.; Dunn et al.) as comparisons.
4. **MLP:** treat its failure as a finding, or add one simple robustness fix chosen in advance, such as score clipping or out-of-distribution flagging. Do not tune it on test folds.

## Files

- Figure: `results/p_exceed_vs_k.png`
- Summaries: `results/summary_by_fold.csv`, `results/summary_pooled.csv`
- Decision: `results/decision.json`
- Exploratory: `results/exploratory_oracle.csv`
- Log: `experiment_log.md`
