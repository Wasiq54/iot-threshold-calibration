# Step 1: protocol red-team review (2026-12-14)

The v1 protocol (`_superseded/protocol_v1_2026-12-14.md`, sha256 1924b18f…c744) was reviewed before any model was trained or scored. Inputs to this review:
- Step 0 novelty search: `03_research_questions/q003_novelty_step0.md`
- Journal shortlist: `06_journals/journal_shortlist_step0.md`
- Gotham pilot lessons: `04_studies/2026-12_gotham_calibration_pilot/REPORT.md`
- A data check of row order, using benign features only and no outcomes (below)

## Data check: is file row order time order?

The lag-1 autocorrelation of `MI_dir_L0.01_weight` (the slowest host-level window feature) in file order was compared with the same series shuffled. The script is `src/step1_feasibility.py`; values are saved in `checkpoints/step1_feasibility.json`.

| Device | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| In file order | 0.79 | 0.28 | 0.77 | 1.00 | 1.00 | 0.98 | 0.99 | 1.00 | 1.00 |
| Shuffled | 0.01 | 0.00 | 0.01 | 0.00 | 0.01 | 0.00 | 0.00 | 0.01 | 0.00 |

**Conclusion:** the rows are not shuffled; file order behaves like time order. Device 2 (thermostat, sparse traffic) is weakest but still far above shuffled. Contiguous calibration runs are meaningful. Consecutive rows are strongly dependent, which makes arm C (time spread) an essential control.

## Issues and resolutions

| # | Issue in v1 | Risk | Resolution in v2 |
|---|---|---|---|
| 1 | The row-order assumption was untested | Contiguous runs could be meaningless | Tested above; kept, with the evidence cited |
| 2 | The decision rule was a sign count only (7/9 gives one-sided p ≈ 0.09) | Too lenient for a primary claim | Add a one-sided Wilcoxon signed-rank test over the 9 devices (α = 0.05) and a bootstrap CI over devices; "supports" needs both |
| 3 | No comparison with calibrating on the new device's own data (Step 0: Li & Cui, Yue et al.) | Reviewers will ask; weaker practical message | Add reference arm **T**: n_t ∈ {100, 300, 1,000} rows from the test device's first 30% of benign rows |
| 4 | Test FPR measured on all test-device benign rows | Arm T would overlap the test rows | All arms are evaluated on the **last 70%** of the test device's benign rows. The first 30% is reserved for arm T only |
| 5 | Score normalisation (Step 0 option) | Needs target-device statistics | **Dropped**; arm T covers the target-data alternative. Noted in limitations |
| 6 | Second physical dataset (Step 0 option) | Feasibility unknown (feature extraction from pcaps) | Not part of the primary decision. It may be added later as a replication, with a protocol amendment frozen before any of its results |
| 7 | Gotham mechanism study used supervised models in the pilot | Inconsistent with benign-only N-BaIoT detectors | Step 6 re-runs Gotham with the same AE/IF and arms A/B/C, via an amendment frozen before Step 6 |
| 8 | Compute budget for S1 (180 AE models) not bounded | A long run could stall | R = 20. R may drop to 10 only on wall-time grounds measured on the first fold, before any outcome is computed (recorded as a deviation) |
| 9 | No known-answer test for the threshold code | A silent bug could decide the result | Step 5 gate: on synthetic i.i.d. scores, conformal FPR must fall within the binomial 99% interval around α |
| 10 | Eligibility at N = 5,000 not defined | Some pools are too small (e.g. S2 pool of device 2 is 3,934 rows) | A unit is eligible only if its pool holds the rows required. Ineligible cells are reported as missing, never filled |
| 11 | Environment not recorded | Not reproducible | Step 2 writes `runs/environment.txt` (pip freeze, Python, CUDA, GPU) |
| 12 | Paper length and framing | The RanDS paper overran its journal limit | TMLR framing: main body ≤ 12 pages, ≤ 6 main figures, the rest in an appendix |
| 13 | No per-hour alert rate (no timestamps in N-BaIoT) | Operational meaning is limited | Report per-row FPR only; state this as a limitation |

## Checks of the v2 protocol (automated, `src/step1_feasibility.py`)

These confirm that every cell defined in v2 can be filled from the data: pool sizes, reserve sizes, evaluation sizes and eligibility counts. Results are in `checkpoints/step1_feasibility.json`.
