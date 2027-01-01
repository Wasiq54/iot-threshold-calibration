# Experiment log

| Run ID | Date | Question/comparison | Code version | Config and data version | Seed | Status | Metrics file | Runtime/resources | Interpretation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

Record unsuccessful runs as well as successful ones. Keep test results separate from validation results and distinguish exploratory experiments from final evaluation.

## Freeze record

- 2026-12-14: **protocol v2 FROZEN.** `protocol.md` sha256 35b202760cdad3dbb15c37ec1629f0156d54f481023b46c775ab7c7a653cb08a. `configs/s1_partitions.json` sha256 d73339d13d1cce5b85af5001b7ca7ab8256ecbc225f869e5f05aa8b426c18153. No model trained or scored before the freeze.

## Step gates

| Step | Date | Check | Result | Evidence |
|---|---|---|---|---|
| 1 | 2026-12-14 | 1. Correctness: `src/step1_feasibility.py` (all cells fillable; row order supported; partitions frozen) | PASS (exit 0). Warning: at α=0.001 the smallest device expects 9.2 false alarms (sensitivity only) | `checkpoints/step1_feasibility.json` |
| 1 | 2026-12-14 | 2. Validity: 13 issues resolved (`step1_protocol_review.md`); v1 kept in `_superseded/` | PASS | `step1_protocol_review.md` |
| 1 | 2026-12-14 | 3. Novelty/publication: Step 0 proposals applied (arm T, Wilcoxon over devices, TMLR length budget) | PASS | `03_research_questions/q003_novelty_step0.md` |
| 1 | 2026-12-14 | 4. Record: MEMORY, session log, index | PASS | — |
| 2 | 2026-12-14 | 1. Correctness: `src/step2_check.py`: counts = inventory (7,062,606), float32, no NaN/inf, row order kept, hashes = manifest, max cast error 6.0e-8, GPU available | PASS (exit 0); cache 3.1 GB, build 1 min 56 s | `checkpoints/step2_check.json`, `data/processed/manifest.json`, `runs/environment.txt` |
| 2 | 2026-12-14 | 2–4. Validity: no deviation; record updated | PASS | — |
| 3 | 2026-12-14 | 1. Correctness: `src/step3_check.py`: ROC-AUC ≥ 0.99 on 9/9 devices (min 0.9903, device 3); scores finite; known-answer test ratio 184 (shuffled vs real MSE) | PASS (exit 0) | `results/step3_baseline.json`, `checkpoints/step3_check.json` |
| 3 | 2026-12-14 | 2. Validity: all 9 models used the maximum 30 epochs (early stopping never triggered), which may mean slight undertraining. Within protocol, so not a deviation; report it. At the validation-q99 threshold, TPR is 0.35 for devices 3 and 7 (Meidan also used window voting); informational only | PASS with notes | — |
| 3 | 2026-12-14 | 3–4. Pipeline validated; no preprocessing change needed | PASS | — |

## Step 3b, 2026-12-14: pre-training data audit. GATE PASS
- **Plan** frozen before the audit (`step3b_plan.md`, sha256 8695628…). Unit tests 31/31.
- **Findings:**
  - repeated partitions
  - 25/115 cross-device rows
  - absolute timestamps in the HH_jit features (new)
  - 30 epochs far from convergence
- **Amendment 01** frozen: `amendments/amendment_01_2026-12-14.md`, config sha256 1125348a…
  - primary F100
  - 115 rows dropped
  - partitions v2 (distinct)
  - E = 400, patience 10
  - dedup-T, F115 and F100_E30 variants
- **C2 gate:** the pre-stated AUC ≥ 0.99 on ≥ 7/9 failed (F100: 3/9). The user approved a sanity gate of AUC ≥ 0.90 on 9/9 (passes, min 0.936).
- **Check:** `checkpoints/step3b_audit_check.json` passed. Review: `checkpoints/step3b_review.md`.

## 2026-12-15: Step 4 fold models: GATE PASS
- 410/410 jobs: F100 214, F100_E30 98, F115 98. S1: 180 folds from 98 unique models. 0 errors.
- `checkpoints/step4_check.json` passed: roles disjoint, scaler checked (12), determinism max relative diff 0.0. Runtime 47,229 model-seconds.
- Epoch cap reached: primary F100 AE S1 8/98 (validation still falling 7–13% over the last 50 epochs), F115 3/98, F100_E30 98/98 (by design).
  - S6 amendment item: a sensitivity analysis excluding the capped folds (fixed before S5 results).
- GPU memory was not logged by the scripts. nvidia-smi samples: 6.4–6.8 GB for 8 workers. S7 must log it.
- Review: `checkpoints/step4_review.md`.

## 2026-12-15: Step 5 sweep + pre-registered decision: GATE PASS
- Sweep: 1,434,030 draw rows, 848,913 units, 137 s. `results/decision.json`: **SUPPORTS**. Primary A4 vs C4 (S1, AE, F100, R1, N=1000, α=0.01):
  - D_d < 0 on 9/9 devices
  - exact one-sided Wilcoxon p = 0.00195
  - median D −0.0835, 95% CI [−0.0909, −0.0223]
  - regret +0.14 pp
- `step5_check` passed (known answers at α). `step5_independent` passed (|ΔD| 5.6e-17). The reviewer agent gave PASS (no blockers).
- MAJOR wording limits:
  - A4 is closer to α, not at α (median 3.3α)
  - A4 does not beat target calibration T1000 (2/9)
  - IF recall cost is 14.5 pp
  - the "higher threshold" mechanism
- S6 amendment items (a)–(g) are in `checkpoints/step5_review.md`.

## 2026-12-15 01:40: Amendment 02 FROZEN (UNSW-IoTraffic external replication), before any UNSW feature exists
- `amendments/amendment_02_2026-12-15.md` (sha256 d2c50b5f…) and `configs/amendment_02.json` (880f3698…). `src/fe_dpkt.py` v2 and `tests/test_s4b.py` were added to `frozen_hashes.json`.
- 25 devices with ≥ 20,000 packets (BlipCareBPMeter and HelloBarbie excluded). Features computed on all packets; ≤ 200k rows per device by systematic thinning.
- Design: F100 AE, S1 with 20 partitions.
- Pre-registered rule: replicates if p < 0.05 and D_d < 0 on ≥ 17/25; does not replicate if D_d < 0 on ≤ 12/25.
- Secondary analyses: the Step 5 review items, brand-level dependence, F65 feature sensitivity.

## 2026-12-15 01:43: Amendment 03 FROZEN (Step 6 plan), before any Step 6 computation
- `amendments/amendment_03_2026-12-15.md`. Contents:
  - pre-planned secondary analyses
  - R3 seeds +1/+2 for the 98 primary models, reusing the same draws
  - R5 descriptors
  - exclusion of the capped folds
  - post-hoc items (b)–(g), labelled exploratory
  - Gotham mechanism re-analysis (A vs B vs C, descriptive)
  - UNSW per amendment 02
- The S4b extraction script and its tests were also frozen.

## 2026-12-15 03:12: Step 4b extraction running; deviation S4b-01
- pcaps.zip complete 03:00, sha256 matches Dryad; unzipped 27 files (byte total matches the archive). Cron restart line removed.
- Launcher `src/s4b_launch_unsw.py` (test-first, 7/7) mapped the 25 devices to pcaps by MAC and started 25 extractors at 03:05.
- CanaryCamera (device 6) stopped: the file is pcapng and its final block is cut short at end of file (all 6,131,096 complete packets parse). Extractor v2 stops at the last complete block and flags `truncated_tail` (test-first, 11/11). Recorded in `amendments/deviation_s4b_01_2026-12-15.md` before any outcome; device 6 restarted at 03:10.
- Audit `src/s4b_audit_unsw.py` (17/17 tests) and end check `src/step4b_check.py` (must-rules M1–M8, independent shared-row method, self-test) written and frozen before the audit ran.

## 2026-12-15 03:23: Step 6 code written test-first and frozen (no Step 6 run yet)
- `tests/test_s6.py` 42/42 PASS: UNSW design (partitions with seed (2, i_d), folds, loader), model and seed jobs, UNSW sweep (SCEN 3 draws, T from reserve, R1/R2), decision rule (exact Wilcoxon, ≥17/25, ≤12/25, ties), N-BaIoT tools, Gotham metrics, and an integration test: the R3 replay code reproduces the Step 5 primary result exactly from the original scores.
- Scripts: unsw_common, s6_unsw_models (621 models: 496 F100 + 125 F65), s6_seed_models (196), s6_unsw_sweep, s6_unsw_decision, s6_unsw_independent (no shared code; re-derives partitions), s6_nbaiot, s6_gotham, step6_check (rules fixed in advance).
- `configs/s6_preexisting_sha256.json`: hashes of the 824 Step 4/5 outputs and 3 Gotham pilot inputs before any Step 6 run; step6_check verifies they are unchanged.
- Runs wait for the S6 entry gate (S4b PASSED).

## 2026-12-15 04:33: Step 4b extraction done, audit run, end check v2 passed (deviation S4b-02); reviewer running
- All 25 extractors finished by 04:26 (25/25 metas; the only Traceback is the v1 CanaryCamera crash already covered by S4b-01; device 6 v2 shows truncated_tail true). Rows per device 39,107–199,133; 1 frame skipped in total (NestDropCam).
- Audit `src/s4b_audit_unsw.py` (68 s) → `results/s4b_unsw_audit.json`, `configs/unsw_drop_rows.json`. Shared-row fix: 2–4,790 rows dropped per device (union of F100 and F65). Eval rows after the drop: min 27,318 (RingDoorBell). No constant or identical columns. Drift flag: NestProtect (within-device KS 0.51 > median between-device KS 0.48). TPLinkCamera has 4.2% of eval rows also present in its reserve.
- End check run 1 (04:27): FAILED M3 only. TribySpeaker parsed 943,513 packets vs 686k listed; WithingsBabyMonitor 685,844 vs 944k listed. Each file holds only its labelled MAC (100%) and its dates match its own row, so the official table swaps the two counts. Kept as `checkpoints/step4b_check_run1_failed.json`.
- Deviation `amendments/deviation_s4b_02_2026-12-15.md` (04:30, before any model): M3 uses the corrected counts for these two devices; new must-rule M3b verifies the CSV sha, a pure swap, the date spans and the MAC share. Check v2 and `tests/test_step4b_check.py` written test-first (14/14; failed first); v1 kept in `_superseded/`; frozen hashes updated (38).
- End check run 2 (04:32): PASSED, 13/13 must-rules (exit 0). Independent reviewer agent started.

## 2026-12-15 05:15: S4b review round 1 FAIL → amendment 04 FROZEN (before any UNSW model)
- Review round 1 (fresh reviewer agent): FAIL, 1 blocker. NestProtect is ~95% a 7.7-min ICMP/UDP flood from a LAN laptop. Major: pcc artefacts, cross-device conversations, weak check rules. Record: `checkpoints/step4b_review_round1_FAIL.md`.
- My diagnostic scans of all 25 pcaps confirmed it and found an HPPrinter SYN flood (campus host, up to 10,505 SYN/min), an iHome port scan (534 ports/min) and a 1-min SYN burst at BelkinWemoSwitch. Normal maxima: 123 SYN/min, 13 echo/min, 5 ports/min.
- `amendments/amendment_04_2026-12-15.md` (sha256 3e04c74cc57e2666…) and `configs/amendment_04.json` (e869f94793ce5033…), frozen 05:09:
  - episode rule for all devices (≥300 SYN/min, ≥300 echo/min or ≥100 SYN ports/min per source; window ±10 min)
  - the extractor v3 skips flagged frames, with no pcap rewrite
  - check v3
  - F90 (no pcc) and dependence-cluster sensitivities in S6
  - output pinning
- Formal scan `src/s4b_episodes.py` (tests 20/20): flagged exactly the 4 expected pairs; cluster {BelkinCamera, BelkinWemoMotionSensor, BelkinWemoSwitch, PhilipsHue, SamsungCamera}; excluded 668,837 / 455,489 / 16,158 / 2,286 frames; no flagged minute left.
- Re-extraction of devices 5, 7, 10, 24 with extractor v3 (tests 16/16), started 05:11; old outputs in `data/processed_unsw/_superseded_a04/`. Old drop file, audit and check output moved to `_superseded`.
- Check v3 (tests 23/23): independent pcap block counter, exact accounting, MAC/span for all 25, M9 episodes, M10 cluster, pcc report.
- S6 code updated for F90 (746 UNSW models) and the outside-cluster sensitivity (tests 47/47; v1 files in `_superseded/`).

## 2026-12-15 05:31: Re-extraction done; audit re-run; check v3 PASSED; review round 2 running
- Devices 5, 7, 10, 24 re-extracted with v3 by 05:26:
  - BelkinWemoSwitch: 4,257,485 packets, 193,523 rows
  - HPPrinter: 1,173,682 packets, 195,614 rows
  - NestProtect: 34,112 packets, 34,112 rows
  - iHome: 1,633,114 packets, 181,458 rows
- Audit re-run (05:27): drift flags none (NestProtect within-device KS 0.05, was 0.51); minimum eval rows 22,987 (NestProtect).
- `step4b_check.py` v3 (05:28): PASSED, all must-rules incl. exact frame accounting with the independent block counter (25/25), MAC/span for all 25, M9 episodes, M10 cluster.
- pcc report: rows with any |pcc| > 3 reach 4.6% (NetatmoWeatherStation) and 4.0% (PixStar); the F90 sensitivity covers this.
- Residual diagnostic on the kept frames (scratchpad, all 25 devices): top per-minute flows are bidirectional TCP sessions or UDP streams with cloud servers or LAN apps; no echo-reply, ICMP or UDP floods; ARP ≤ 186/min.
- Independent reviewer agent, round 2, started.

## 2026-12-15 06:15: Review round 2 PASS (one major item) → amendment 05 + deviation S4b-03 (before any UNSW model)
- Round 2 (`checkpoints/step4b_review_round2.md`): PASS. Round-1 blocker resolved, bit-identical re-extraction. Major item N1: the NestProtect laptop also ran an ARP-spoofing MITM on BelkinCamera (2017-03-16), not covered by the amendment-04 rule. Minor: F90 shared rows, pinning, limitations.
- Timestamp corrections (headings only): amendment 04 now says 05:07 (was a guessed 05:10; new sha256 77a0f114…); amendment 05 says 05:58 (was a guessed 06:02).
- `amendments/amendment_05_2026-12-15.md` + `configs/amendment_05.json` frozen 05:58:
  - ARP-spoof rule: a non-gateway MAC claiming the gateway IP; its frames are removed in the window
  - check-only guards on kept frames
  - F90 extra drop (F90 loads only)
  - pinning
  - limitations
- Scan v2 (06:00–06:04) flagged exactly BelkinCamera / 24:fd:52:f0:4c:23, with the gateway derived from the data = config. Its window ended 04:00:46, but the laptop kept claiming .240 until about 04:14 → `amendments/deviation_s4b_03_2026-12-15.md` (window = the spoofer's continuous session); scan v3 (06:05–06:09) excludes 1,597 frames, equal to the reviewer's count. Tests 33/33.
- Re-extraction of devices 3, 5, 7, 10, 24 with the new episodes file started 06:09; old outputs in `data/processed_unsw/_superseded_a05/`.
- Code updated test-first:
  - audit v2: F90 extra rows (tests 20/20)
  - unsw_common: F90 loads drop the extra rows
  - step6_check: verifies the pinned S4b outputs; amendments 04/05 frozen
  - test_s6: 50/50
  - check v4: independent pcap/pcapng reader and scan without dpkt; M5b F90 extra; M9 spoof rule; M10 recomputed cluster; M11 guards (tests 27/27)

## 2026-12-15 06:33: Re-extraction (amendment 05) done; audit v2; check v4 PASSED after a check-code fix; review round 3 running
- Devices 3, 5, 7, 10, 24 re-extracted by 06:25:
  - BelkinCamera: 661,785 packets (663,382 − 1,597), 165,447 rows
  - devices 5, 7, 10, 24: sha256 of float32 rows identical to the previous versions (determinism confirmed)
- Audit v2 (06:26–06:27): no drift flags; F90 extra rows 36 (AmazonEcho 13, LiFX 2, NetatmoWelcome 19, PhilipsHue 2).
- Check v4, run 1 (06:27–06:29): FAILED only `gateway_derived_equals_config`. Cause: a bug in the check, which compared the derived gateway {mac, ip} with the config entry that also holds a text "derivation" field (MAC and IP were equal). No data issue.
  - Kept as `checkpoints/_superseded/step4b_check_v4run1_failed_2026-12-15.json`.
  - Fixed with `gateway_matches` (MAC and IP only), test-first (28/28); v4a kept in `_superseded/`.
- Check v4, run 2 (06:30–06:32): PASSED, all 19 must-rules. The independent reader confirms frames, excluded frames and spans; flagged minutes 0; guards (gateway claims 0, public via non-gateway ≤ 0.011%, UDP ≤ 2,221/min, echo replies ≤ 40/min); cluster recomputed; F90 extra rows equal; minimum eval rows 22,987.
- Focused independent review round 3 started.

## 2026-12-15 07:00: Review round 3 PASS with a new major item → amendment 06 (truncation after the man-in-the-middle); re-extraction running
- Round 3 (`checkpoints/step4b_review_round3.md`): PASS. N1 resolved; own reader confirms 1,597 attacker frames; re-extraction bit-exact; F90 extra rows equal.
  - New major item: BelkinCamera's own behaviour changed after the attack until the end of its capture (about 1,300 rows, 1.1% of eval rows).
  - Minor items: limitation counts, partial independence of the check, manifest completeness.
- `amendments/amendment_06_2026-12-15.md` + `configs/amendment_06.json` frozen 06:52, before any model:
  - a device with an ARP-spoof episode is truncated at its earliest window start (only BelkinCamera, cut 2017-03-16 03:29:52 UTC)
  - limitation corrections; check additions; manifest completeness
- Test-first:
  - s4b_episodes v4 (36/36)
  - step4b_check v5 (31/31: truncate episodes in the independent scan; flagged sources and gateway claimers derived independently from all frames; truncation rule)
  - step6_check (52/52: `pinned_expected`, `manifest_complete`)
  - v3/v4 copies in `_superseded/`
- Scan v4 (06:55–06:59): same flagged sets, spoofer, gateway and cluster; BelkinCamera truncated at 1489634992.821056 and excludes 7,248 frames (others unchanged); its kept-frame guards are clean. Old scan outputs: `*_v3_2026-12-15.json` in `configs/_superseded` and `results/_superseded`.
- Re-extraction of devices 3, 5, 7, 10, 24 started 06:59:49 (PIDs 888749–888754); previous outputs in `data/processed_unsw/_superseded_a06/`.

## 2026-12-15 07:48: Amendment 06 re-extraction verified; audit; check v5 PASSED; review round 4 running
- Re-extraction finished by about 07:14 (logs `runs/s4b_extract_<i>_a06.log`; no Traceback; 25 metas). My background watcher missed the end because its own command line matched its process search; it was stopped at 07:43 and no work was lost.
- Verification (scratchpad `verify_a06.py`):
  - devices 5, 7, 10, 24: npy (float32 and float64) bit-identical to `_superseded_a06`
  - BelkinCamera: 164,034 rows, an exact prefix of the previous 165,447 rows (1,413 removed); 656,134 packets + 7,248 excluded = 663,382; stride s = 4 unchanged
- Audit (07:44–07:45): no drift flags; BelkinCamera shared rows dropped 357; F90 extra rows unchanged (36).
- Check v5 (07:45–07:48): PASSED all 19 must-rules. The flagged sources and gateway claimers derived independently from all frames equal the scan; the truncation equals the expected cut; minimum eval rows 22,987; BelkinCamera eval rows 114,574.
- Focused independent review round 4 started.

## 2026-12-15 07:58: Step 4b GATE PASS → outputs pinned → S6 entry PASSED; launching S6
- Review round 4 (`checkpoints/step4b_review_round4.md`): **PASS**, no blocker.
  - Truncation verified with the reviewer's own reader and extraction: BelkinCamera rows bit-exact; 7,248 excluded = frames at/after the cut; no attack or aftermath left.
  - Devices 5, 7, 10, 24 identical; check v5 correct, nothing weakened.
  - Minor: S6_FILES lacked the amendment 06 files. Fixed test-first (test_s6 52/52; v4 copies in `_superseded/`).
- Gate files: `checkpoints/step4b_review.md` (rounds 1–4, GATE: PASS), `02_datasets/records/second_dataset_decision.md` (GATE: PASS).
- Pinning: `configs/s4b_outputs_sha256.json` covers 80 files (75 processed_unsw + 5 listed); the manifest and every file are in `frozen_hashes` (163 entries); verified complete and unchanged.
- `pipeline.py`: S4b PASSED.
- `s6_unsw_models.py` docstring now names F90 (no code change; v2 copy in `_superseded/`; re-frozen).
- `pipeline.py start S6` at 07:58: ENTRY PASSED (dependencies, disk, all frozen hashes, unit tests).
- Next: 9 UNSW workers (746 models: F100 R=20, F65 and F90 R=5) + 3 seed workers (196 retrains) on the GPU, plus `s6_gotham.py` (CPU). Logs: `runs/s6_unsw_worker<k>.log`, `runs/s6_seed_worker<k>.log`, `runs/s6_gotham.log`.

## 2026-12-15 08:01: S6 training launched; Gotham reporting fix
- 07:58:48: 9 UNSW workers (PIDs 920425–920434, `src/s6_unsw_models.py k 9`) and 3 seed workers (PIDs 920435–920437, `src/s6_seed_models.py k 3`) started, detached; GPU 99%, 6.2 GB.
- `s6_gotham.py` finished in seconds (07:58:49), but `pilot_preregistered_decision` was null. Cause: the pilot's `results/decision.json` stores its decision under `verdict`, and the script read `decision`. Reporting bug only.
  - Fixed test-first with `pilot_verdict` (strict); test_s6 53/53.
  - v1 copies in `_superseded/`; re-frozen.
  - Re-run 08:01: decision "inconclusive"; every other field and the cells CSV are identical to the first run (kept in `results/_superseded/*_v1run_*`).
- 2026-12-15 13:16:51: S6 training ENDED 13:16:33. Outputs: 746/746 UNSW score JSONs, 196/196 seed JSONs; all 12 worker logs end 'done'; no Traceback/Error. Starting post-training chain: s6_unsw_sweep (detached, log runs/s6_unsw_sweep.log).
- 2026-12-15 13:30:06: S6 post-training chain done.
  - Sweep 13:16:51–13:19 (results/s6_unsw_draws.csv.gz, s6_unsw_units.csv.gz).
  - s6_nbaiot run 1 (13:17) gave NaN + RuntimeWarnings in item (e): S2 partial cells at k = 1 (base arm only) were looped as A-vs-C groups, so they were empty. Reporting bug only. Fixed test-first (`paired_groups`: S2, arms A/C only; test_s6 54/54); v1 script/test in _superseded/, run-1 outputs in results/_superseded/v1run_*; re-frozen. Re-run 13:21–13:23: 0 warnings, no NaN; all other item-(e) entries unchanged.
  - **UNSW replication decision (amendment 02 §5, mechanical): REPLICATES.** A4 − C4 < 0 on 24/25 devices; exact one-sided Wilcoxon p = 5.96e-8; median D = −0.0620, bootstrap 95% CI [−0.1095, −0.0377]; 0 ineligible draws; 500 draws per device-arm.
  - Independent re-implementation (s6_unsw_independent.py): PASSED, max |ΔD| 4e-17, same p and decision.
  - Sensitivities (descriptive): all 16 F100/F65/F90 × R1/R2 × N × α cells have ≥ 21/25 negative; outside the dependence cluster 19/20 negative, p = 1.9e-6; brand-level 17/17. A4 vs T1000: 10/25 negative, median +0.003 (T as good or better, as in N-BaIoT). Mechanism: τ(A4) > τ(C4) on 25/25. Symmetric log-ratio error mean |log10((FPR + 1/n_e)/α)|: 17/25 negative, median −0.126 (weaker than the primary |FPR − α| measure; must be reported).
  - N-BaIoT robustness: seeds 0/1/2 all 9/9 negative, median D −0.0835/−0.0871/−0.0855; capped-model exclusion 9/9; vendor subsets 7/7 each; min D/MC-se 0.73 (device 1, D ≈ 0).
  - Gotham: pilot decision 'inconclusive' reported (descriptive).
  - step6_check.py: PASSED 23/23 (13:25:58–13:29:50). Next: independent reviewer.
- 2026-12-15 13:46:32: **S6 GATE: PASS** (checkpoints/step6_review.md). Reviewer agent (own code) reproduced the decision from raw scores and regenerated units (0 differences); no blocker. MINOR: libraries unpinned + frozen_hashes rewrite without copy → 25 files pinned (193 entries), old versions in configs/_superseded/ (one reconstructed, labelled). MAJOR (wording): symmetric measure 17/25, p 0.126. Disposition D2: amendment 07 (post-hoc reporting items) before S7.
- 2026-12-15 13:49:26: Amendment 07 (post-hoc reporting items; frozen 13:47:32 before any item was scripted) → tests/test_s7_posthoc.py written first (failed on import), src/s6_posthoc.py, 12/12 PASS, both frozen (196 entries; old hash file copied to configs/_superseded/). Run 13:48:56–13:49:03 → results/s6_posthoc.json (replay of both primary D_d: diff 0.0).
  - UNSW capped-fold exclusion (15 capped F100 models of 28 overall; 16/500 folds): 24/25, median −0.062, p 5.96e-8 (nominal), rule → replicates.
  - Symmetric measure A4 − C4: UNSW 17/25, median −0.126, p 0.126; N-BaIoT 6/9, median −0.104, p 0.248 (both nominal, not significant).
  - Median over devices of mean FPR: UNSW A4 3.0%, C4 10.3%, T1000 4.5%, base 13.3%; N-BaIoT A4 3.5%, C4 14.2%, T1000 3.4%, base 16.9%. Share FPR < α/2: UNSW A4 0.52 vs C4 0.32. All arms overshoot often (median P(FPR > 2α): UNSW A4 0.37 … T1000 0.63).
  - UNSW τ: A4 higher on 25/25; Spearman(D, Δτ_q) −0.62, (D, Δτ score units) 0.03. τ_q = 1 − FPR, so the quantile association is close to definitional.
  - MC noise: D/se < −2 on 23/25; devices 8 and 18 within 2 se; 409/500 partitions negative.
- 2026-12-15 14:04:05: **S7 started.** step7_plan.md frozen 13:53:44 (three heading/body time corrections, superseded v0–v2; MISTAKES #18). tests/test_s7.py written first; src/step7_lib.py, src/step7_repro.py; entry PASSED 13:58:35; environment entry test: header equal, pip adds only dpkt==1.9.8.
  - Attempt 1 (13:58:51) stopped in 10 s; both causes are clean-folder reproducibility bugs: (a) output folders did not exist (U01 writes results/ without mkdir); (b) common.py read data/processed/manifest.json at import, so step2_cache.py (which writes it) could not start. Fixed test-first: common.py loads the feature list lazily (PEP 562; values unchanged, checked against the manifest); prepare creates the empty standard output folders. All 12 suites pass (310 tests). v1 files in _superseded/; attempt-1 folder in _superseded/s7repro_attempt1_failed_2026-12-15/. Re-frozen (206 entries).
  - Scheduling details not in the plan (outputs do not depend on order): U04 also waits for N02 (s4b_audit_unsw imports common → manifest); U06 also waits for N16 so that at most 12 GPU workers run at once (as in the original S6).
  - Attempt 2 started 14:02:49 (orchestrator PID 1110399); GPU sampled every 60 s.
- 2026-12-15 23:08:52: **S7 GATE: PASS** (checkpoints/step7_review.md). Compare run 2 passed: 2,844 exact + 1 declared_keys (deviation S7-01, after run 1 failed on 2 empty .gitkeep files and 2 metadata keys in step3b_audit.json; MISTAKES #20, #21). Both decisions are identical (ΔD 0.0) and the scores are byte-identical. The independent reviewer (own code, 2,845 files byte-compared) found no blocker. MAJOR: the paper must disclose S7-01. MINOR: _failed_rules string-bool bug (fix test-first at S9); Kitsune AfterImage.py hash recorded (S9 release); code changed after the plan (common.py lazy loading) → claim only that the final frozen code regenerates every output. pipeline status: S7 PASSED, S8 READY.

## 2026-12-16 07:35:33: Amendment 08 (S8 review round 2): worst device and per-family recall (planned protocol §1 outcomes)
- Amendment frozen 07:34 before any computation (sha256 8077fad8…). tests/test_s8_secondary.py was written first and failed on import; src/s8_secondary.py followed; tests 15/15 PASS (sha256 45f23d1a… / 7b6426ed…). All three files were added to configs/frozen_hashes.json; the previous copy is in configs/_superseded/.
- results/s8_secondary_outcomes.json (sha256 3530066d…). Replay of D_d: max |diff| 2.8e-17 (N-BaIoT) and 5.6e-17 (UNSW).
  - Worst device: N-BaIoT device 2 for base1, A4 and C4 (37.0 / 21.1 / 28.7 pp); device 7 for T1000 (11.4 pp). UNSW device 6 for base1, A4 and C4 (65.5 / 44.7 / 58.5 pp); device 15 for T1000 (30.3 pp).
  - Recall A4 − C4: gafgyt median −0.18 pp, lower on 9/9 devices; mirai median +0.002 pp, lower on 3/7 devices. Descriptive.

## 2026-12-16 07:54:20: S8 review round 3 notes on amendment 08 (process record, no result changed)
- Order of events, from file times: amendment 07:34:17; test 07:34:33; script 07:35:02; result 07:35:18.39; frozen_hashes.json updated 07:35:18.46 (after the result); this log 07:35:33. The amendment was therefore added to frozen_hashes **after** the computation, not before it as for amendment 07. The evidence that it was written first rests on file times only. The output of the first test run (failed on import) was shown on screen but not saved.
- The amendment says no number for these items had been seen. That is true of the values. But the worst device's identity (device 2 on N-BaIoT) could already be seen in Fig. 2 and in s6_nbaiot.json b_per_arm_device. The definition (the largest mean |FPR − α|) is the natural one, and the reviewer's own recomputation gives the same result.
- Extra tests: tests/test_s8_secondary_extra.py (median vs mean, ties, primary filters, an independent re-implementation for all four arms and both families). 19/19 PASS; output saved in runs/test_s8_secondary_extra_20261216_075402.log. Added to frozen_hashes (the previous copy is in configs/_superseded/).

## 2026-12-16 08:22:29: S8 review round 4 notes (reporting record, no result changed)
- Reviewer round 4 (gate failed) found that the paper reported the worst device for 2 of the 4 arms of amendment 08 and dedup-T only for T1000. Manuscript v5 reports all of them from the existing result files (s8_secondary_outcomes.json; s6_nbaiot_contrasts.csv).
- Audit items marked 'Reported' in amendments 01 §7, 02 (integrity) and 04 (§3, §6) are now in the paper's Appendix C, from step3b_audit_F100_clean.json and s4b_unsw_audit.json.
- Missed planned value: amendment 04 §3 asked the S4b check to report the per-device share of UNSW rows with |pcc| > 3. The audit script never saved it (only the 10 largest absolute values, in top10_max_abs_F100). It is listed as not saved in the paper; it was not computed now. It cannot affect any outcome (F90 drops the pcc columns as a sensitivity).
- MISTAKES #32.

## 2026-12-16 14:18:15: correction to the 08:22 entry (S8 review round 5)
- The 08:22 entry said the per-device share of UNSW rows with |pcc| > 3 was never saved. That was wrong: amendment 04 §3 assigned it to the check, and step4b_check.py saved it as devices.*.pcc.rows_any_gt in checkpoints/step4b_check.json (max 4.6%, NetatmoWeatherStation; above 0 on 24 of 25 devices). Manuscript v6 reports it from that file. response_round4.md repeated the error; response_round5.md corrects it.
- 2026-12-16 14:27:41: wording note: in the round-4 entry above, the gate result is written as 'gate failed' (the original text used the gate token, which made the pipeline mark Step 1 as failed, because experiment_log.md is a Step 1 evidence file). Earlier copy: _superseded/_superseded_experiment_log_20261216_142730.md.

## 2026-12-28 22:13:03: Amendment 09 (post hoc tests A and B; user approved the plan on 2026-12-28)
- Order: amendment frozen 22:05 (sha256 ea654d2a…); tests written and 16/16 PASS; amendment, script and tests added to frozen_hashes.json; then the run. The first run was stopped by a 115 s time limit after N-BaIoT, before any result was written or printed; the second run finished in 65 s with the same code.
- results/s10_level.json (sha256 a7636498…), results/s10_per_device.csv. Replay of saved false-alarm rates: max |diff| 0.0 on both datasets.
- Test A, contrast A1 (both arms with their own level factor, symmetric error): N-BaIoT 3/9, p = 0.674, 'not shown'; UNSW 20/25, p = 7e-05, 'diversity helps'. Overall: NOT CLAIMED (both datasets were required).
- Test B: A4 (N = 1,000) has the lower symmetric error than all rows of the same 4 devices on 8/9 and 15/25, all rows of one device on 8/9 and 20/25, all rows of 20 devices on 15/25 (UNSW).
- A detector that never alarms has a lower |FPR - alpha| than A4 on 7/9 and 19/25 devices.
- src/s10_independent.py (no shared code; thresholds rebuilt from recorded units and saved scores): worst difference 1.6e-14, PASS. It was pinned in frozen_hashes after its run.
- The amendment's section 6 message for a mixed result ("the gain comes mostly from the threshold level") is stronger than the data: the paper says instead that the answer differs between the datasets.

## 2026-12-31: Amendment 10 (supplement completion; approved by the user)
- Amendment written before its code was run. First run of s11_unsw_contrasts.py failed its own exact check because the default CSV parser changes the last digit; fixed with float_precision="round_trip" (values unchanged at printed precision).
- s11_save_weights.py: one test model per dataset reproduced the saved scores exactly (nbaiot T1279, unsw U03-17-18-24); full run of 594 models started with 8 workers.
- 2026-12-31: amendment 10, deviation S11-01 and the two s11 scripts added to configs/frozen_hashes.json after the UNSW contrasts had been computed and while the retraining was running (not before the runs).

- 2026-12-31: src/s11_load_model.py added (example for readers; no result).

- 2027-01-01: retraining finished: 594 of 594 models reproduce every saved score exactly (max absolute difference 0.0; checkpoints/s11_weights_check.json). s11_load_model.py added to configs/frozen_hashes.json.
