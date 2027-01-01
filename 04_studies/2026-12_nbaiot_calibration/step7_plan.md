# Step 7 plan: full rerun from raw data + independent code review (2026-12-15; file written after 13:53:14, frozen 13:53:44)

Written and frozen **before** the rerun code is written or run. TEST_PLAN S7: a fresh rerun reproduces `results/` exactly; GPU outputs may differ by at most 1e-6 relative. An independent reviewer agent then reviews the code.

## 1. Clean output folder
- **Repro study folder:** `04_studies/2026-12_nbaiot_calibration_s7repro/`.
  - It is a sibling of the study, so `ROOT`, `RAW`, the UNSW pcaps and the Gotham pilot resolve to the same raw inputs.
  - `prepare` refuses if the folder already exists.
- **Copied inputs (nothing else):**
  - `src/`, `tests/`, `amendments/`
  - `protocol.md`, `step1_protocol_review.md`, `step3b_plan.md`, `step5_plan.md`, `step7_plan.md`, `README.md`
  - `configs/amendment_01.json`, `02`, `04`, `05`, `06`
  - `configs/frozen_hashes.json`, `configs/s4b_outputs_sha256.json`, `configs/s6_preexisting_sha256.json`
- **NOT copied (all regenerated):**
  - `data/`, `results/`, `checkpoints/`, `runs/`
  - `configs/s1_partitions.json`, `s1_partitions_v2.json`, `benign_drop_rows.json`, `unsw_episodes.json`, `unsw_drop_rows.json`
- **Raw inputs, read-only:**
  - N-BaIoT CSVs: `02_datasets/downloads/nbaiot/extracted/`
  - UNSW pcaps: `02_datasets/downloads/unsw_iotraffic/extracted/pcaps/`
  - `02_datasets/inventory/nbaiot_out/inventory.json`
  - the frozen Gotham pilot folder
- **Environment entry test:**
  - Python, platform, torch, CUDA and GPU lines must equal `runs/environment.txt`.
  - pip freeze may differ only by `+dpkt==1.9.8`, installed for Step 4b with the user's approval (checked before this plan was frozen: this is the only difference).

## 2. Stages
All commands run from cwd `/tmp` with `.venv/bin/python -I` and absolute paths. Logs go to `<repro>/runs/step7_<stage>.log`. A stage is done when every command in it exits 0. Done markers make the run resumable.

- **Chain N (N-BaIoT):**
  - N01 `step1_feasibility.py RAW REPRO`
  - N02 `step2_cache.py`, N03 `step2_check.py`
  - N04 `step3_baseline.py`, N05 `step3_check.py`
  - N06 `step3b_audit.py`, N07 `step3b_convergence.py`, N08 `step3b_fix_rows.py`
  - N09 partitions v2: `audit_lib.distinct_partitions(d)` for every device, written as `json.dumps(…, indent=1)` to `configs/s1_partitions_v2.json`. Checked before this plan was frozen to be byte-identical to the frozen file; this replaces the ad-hoc command of 2026-12-14.
  - N10 `step3b_audit.py F100`, N11 `step3b_audit.py F115`, N12 `step3b_convergence.py F100`, N13 `step3b_c2_diag.py`, N14 `step3b_audit_check.py`
  - N15 `step4_models.py k 8` (8 parallel workers), N16 `step4_check.py`
  - N17 `step5_sweep.py`, N18 `step5_decision.py`, N19 `step5_check.py`, N20 `step5_independent.py`
- **Chain U (UNSW, parallel to N from the start):**
  - U01 `s4b_nbaiot_invariants.py`
  - U02 `s4b_episodes.py`
  - U03 25 × `s4b_extract_unsw.py PCAP IDX <repro>/data/processed_unsw --max-rows 200000 --episodes <repro>/configs/unsw_episodes.json`, in parallel. PCAP is mapped by MAC with `s4b_launch_unsw.map_devices`. A device without episodes gets no excluder, as in the original run.
  - U04 `s4b_audit_unsw.py`, U05 `step4b_check.py`
  - U06 `s6_unsw_models.py k 9` (9 parallel workers)
- **Chain S:** after N14, `s6_seed_models.py k 3` (3 parallel workers).
- **Final (after N20, U06 and S):** `s6_gotham.py`, `s6_unsw_sweep.py`, `s6_unsw_decision.py`, `s6_unsw_independent.py`, `s6_nbaiot.py`, `s6_posthoc.py`, `step6_check.py`.
- **GPU memory** is sampled with nvidia-smi every 60 s into `<repro>/runs/step7_gpu.csv`; the peak is reported (S4 review request).

## 3. Repro check scripts
- Every check script in the repro must pass, with **one pre-declared exception**: the step6_check must-rules `S4b_outputs_pinned_unchanged` and `preexisting_outputs_unchanged`.
  - These two rules compare **file bytes** against the original run's pins, and model/extraction JSONs carry run times (`seconds`).
  - For these two rules the stage is accepted only if every file whose hash differs is equal under §4. The comparison reports the list.
- Any other failed must-rule fails S7.

## 4. Comparison (`compare` writes `checkpoints/step7_repro.json` in the original study)
- **Inventory.** The original outputs are:
  - `configs/{s1_partitions,s1_partitions_v2,benign_drop_rows,unsw_episodes,unsw_drop_rows}.json`
  - `data/processed/*`
  - top-level `data/processed_unsw/*`
  - `data/scores/*/*`, `data/scores_unsw/*/*`
  - top-level `results/*`
  - top-level `checkpoints/*.json`, except names containing `failed`
  - `runs/environment.txt`

  Every original output must exist in the repro. Extra repro files are listed.
- **.npy / .npz:** arrays equal (NaN = NaN). Under `data/scores*` only, a max relative difference ≤ 1e-6 is allowed and counted.
- **.json:** parsed and compared recursively.
  - Volatile keys are ignored at any depth: `seconds`, `seconds_total`, `model_seconds`, `wall_seconds`, `gpu_peak_mb`.
  - Strings are compared after replacing the repro folder name with the original's.
  - For `data/processed_unsw/*_meta.json`, only the core keys are compared (`pcap`, `idx`, `packets_parsed`, `frames_skipped`, `max_rows`, `s`, `rows`, `finite`, `t_first`, `t_last`, `sha256_f32`, `extractor_sha256`, plus `excluded_frames` with default 0). The original's 20 metas from extractor v1/v2 lack the later bookkeeping keys.
  - Numbers must be equal, or within 1e-6 relative; each non-exact match is counted and listed.
- **.csv / .csv.gz:** read with pandas. Same columns and shape; numbers as in the JSON rule; other cells equal.
- **environment.txt:** the rule of §1.
- **Decisions:** `decision.json` and `decision_unsw.json` must have the same decision label, and D_d may differ by at most 1e-12.
- **PASS** only if all of the following hold:
  - no stage failed (§3)
  - no original output is missing
  - every compared file is equal under these rules
  - both decisions are identical

  The file reports counts of exact and tolerance matches.

## 5. After the comparison
An independent reviewer agent (fresh context) reviews the code: correctness against the protocol and amendments, leakage, seeds and the claims. Its findings go to `checkpoints/step7_review.md`, which ends in `GATE: PASS` or `GATE: FAIL`.
