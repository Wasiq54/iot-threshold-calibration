# Does Device Diversity in Threshold Calibration Reduce False Alarms on Unseen IoT Devices? A Fixed-Budget Study with a Frozen Protocol

Code, frozen protocol, configuration files and results of the study.

## Authors
1. Wasiq Aslam, My University, Islamabad, Pakistan ([ORCID 0009-0008-6961-8315](https://orcid.org/0009-0008-6961-8315))
2. Fahad Aslam, Rashid Latif Khan University, Lahore, Pakistan ([ORCID 0000-0003-2881-6901](https://orcid.org/0000-0003-2881-6901))
3. Ali Raza, University of Mianwali, Pakistan ([ORCID 0000-0002-0591-1511](https://orcid.org/0000-0002-0591-1511))
4. Afshan Naseem, Universiti Malaysia Terengganu, Malaysia ([ORCID 0009-0003-1452-6310](https://orcid.org/0009-0003-1452-6310))
5. Ashok Kumar Das, International Institute of Information Technology, Hyderabad, India; Korea University, South Korea ([ORCID 0000-0002-5196-9589](https://orcid.org/0000-0002-5196-9589))
6. Jabar Mahmood, Istanbul Gelisim University, Türkiye ([ORCID 0000-0002-2872-0734](https://orcid.org/0000-0002-2872-0734))
7. Insaf Ullah, University of Essex, Colchester, UK ([ORCID 0009-0008-7095-3831](https://orcid.org/0009-0008-7095-3831))
8. Shehzad Ashraf Chaudhry, Abu Dhabi University, UAE; Nisantasi University, Türkiye ([ORCID 0000-0002-9321-6956](https://orcid.org/0000-0002-9321-6956))

Corresponding author: Shehzad Ashraf Chaudhry.

Archive with the trained model weights: https://doi.org/10.5281/zenodo.25844254

## Layout
| Folder | Content |
|---|---|
| `04_studies/2026-12_nbaiot_calibration/` | **Main study** (start here): protocol, amendments, code, tests, configuration, results, checks, logs |
| `04_studies/2026-12_gotham_calibration_pilot/` | Frozen pilot on simulated Gotham traffic (code, configuration, results; score files left out) |
| `05_manuscripts/paper1_calibration_diversity_IEEE_IoTJ/` | Scripts and outputs for the figures, tables and numbers of the paper |
| `02_datasets/` | Dataset inventory and feature definitions (no raw data) |

Inside the main study folder:

| Item | Content |
|---|---|
| `protocol.md`, `amendments/` | Plan frozen before training; every later change with its date (01-10 and deviations) |
| `experiment_log.md` | Dated log of the work, with the freeze checksums |
| `src/`, `tests/` | Code, named by step, and its unit tests |
| `configs/` | Splits, removed rows, settings, checksums of frozen files |
| `results/`, `checkpoints/` | Result files; automatic check of each step |
| `runs/` | Run logs and the list of installed packages |
| `model_weights/INDEX.csv` | List of the 594 trained models (the weights are a separate file of the archive record) |

## The study step by step
All scripts are in `04_studies/2026-12_nbaiot_calibration/src/`.

| Step | What it does | Scripts | Main output |
|---|---|---|---|
| 1 | Checks that the design can be filled from the data | `step1_feasibility.py` | `checkpoints/step1_feasibility.json` |
| 2 | Builds the data cache | `step2_cache.py`, `step2_check.py` | `checkpoints/step2_check.json` |
| 3 | Pipeline check; data audit (amendment 01) | `step3_baseline.py`, `step3b_*.py` | `results/step3b_audit*.json`, `configs/benign_drop_rows.json` |
| 4 | Trains the N-BaIoT models and scores all rows | `step4_models.py`, `step4_check.py` | `checkpoints/step4_check.json` |
| 4b | Computes and audits the UNSW-IoTraffic features | `s4b_*.py`, `fe_dpkt.py`, `step4b_check.py` | `results/s4b_unsw_audit.json` |
| 5 | **Primary result on N-BaIoT** | `step5_sweep.py`, `step5_decision.py`, `step5_independent.py` | `results/decision.json`, `results/step5_summary.csv` |
| 6 | **Replication on UNSW-IoTraffic**; robustness | `s6_*.py`, `step6_check.py` | `results/decision_unsw.json`, `results/s6_*` |
| 7 | Full rerun from raw data, compared file by file | `step7_repro.py`, `step7_lib.py` | `checkpoints/step7_repro.json` |
| 8 | Two planned secondary outcomes (amendment 08) | `s8_secondary.py` | `results/s8_secondary_outcomes.json` |
| 10 | Post hoc tests (amendment 09) | `s10_level.py`, `s10_independent.py` | `results/s10_level.json` |
| 11 | UNSW-IoTraffic intervals; saved model weights (amendment 10) | `s11_unsw_contrasts.py`, `s11_save_weights.py` | `results/s11_unsw_contrasts.csv` |

Step 9 was the preparation of the release and has no script.

## Where to find the numbers of the paper
| Paper | File |
|---|---|
| Section V-A, Fig. 2a, Fig. 3a | `results/decision.json`, `results/step5_summary.csv` |
| Section V-B, Fig. 2b, Fig. 3b | `results/decision_unsw.json`, `results/s6_unsw_summary.csv` |
| Section V-C, Fig. 4, Table III | `results/s6_nbaiot_contrasts.csv`, `results/s11_unsw_contrasts.csv`, `results/s6_nbaiot.json` |
| Section V-D, Table IV | `results/s6_posthoc.json`, `results/s8_secondary_outcomes.json` |
| Section V-E, Table V | `results/s10_level.json`, `results/s10_per_device.csv` |
| Every printed number with its source | `05_manuscripts/paper1_calibration_diversity_IEEE_IoTJ/01_manuscript/numbers/numbers_ieee_v9.json` |

## Data (public, not included)
- N-BaIoT, UCI, doi:10.24432/C5RC8J, CC BY 4.0. Put the CSV files in `02_datasets/downloads/nbaiot/extracted/` and the archive in `02_datasets/downloads/nbaiot/N-BaIoT.zip`.
- UNSW-IoTraffic, Dryad, doi:10.5061/dryad.w0vt4b94b, CC0. Put the packet captures in `02_datasets/downloads/unsw_iotraffic/extracted/pcaps/`.
- Gotham (pilot only), doi:10.3390/data11080207, CC BY 4.0.
- Kitsune-py (external code): commit 7c8ea51e89268d9a20399dca4bf32d663e638eb4, placed in `02_datasets/tools/kitsune_py_7c8ea51e89268d9a20399dca4bf32d663e638eb4/`. SHA-256 of `AfterImage.py`: baff6a4e490ced5c56eafdba49421b46040f9fb1b3bf268a5030aeb5cefc3836.

## Environment
Python 3.12.2, `pip install -r requirements.txt`; GPU runs used CUDA 12.8. Full list: `04_studies/2026-12_nbaiot_calibration/runs/environment.txt`.

## Running
- Unit tests without raw data: `python -I 04_studies/2026-12_nbaiot_calibration/tests/test_s5.py` (other files work the same way). Five files (`test_s4b.py`, `test_s4b_audit.py`, `test_s4b_extract.py`, `test_s7_posthoc.py`, `test_step4b_check.py`) need Kitsune-py in the folder given above. `test_s4.py` and `test_s6.py` need Kitsune-py and also the processed data and the model scores, so they fail until the pipeline has been run.
- Full pipeline: the scripts in `04_studies/2026-12_nbaiot_calibration/src/` in step order; `step7_repro.py` reruns everything from the raw data and compares each output.
- Numbers, tables and figures: `make_numbers_ieee_v9.py`, `make_tables_v6.py` and `make_all.py` in `05_manuscripts/paper1_calibration_diversity_IEEE_IoTJ/`. They refuse to overwrite existing outputs.

## Notes
- Trained models: the original run saved the scores, not the weights. The 594 autoencoders of the primary setting were retrained later with the same code and seed on the same machine; `model_weights/INDEX.csv` records that every score was identical. Unpack the weights file into `04_studies/2026-12_nbaiot_calibration/model_weights/`. Example: `python -I 04_studies/2026-12_nbaiot_calibration/src/s11_load_model.py 04_studies/2026-12_nbaiot_calibration/model_weights/nbaiot/AE_S1_T1279.npz`.
- Amendment 09 tests are post hoc: they were planned after the main results were known.
- Amendment 01 says it was written "before any fold model or study outcome". It was written after the convergence-check runs on fold training sets; no study outcome had been computed.
- `step7_repro.py` contains a later fix (deviation S9-01, no result changed); `configs/frozen_hashes.json` keeps the hash of the version used in the rerun.
- In `checkpoints/` and `runs/` a private folder path was replaced by `<workspace>`.
- Licence: code under MIT (`LICENSE`); files derived from the datasets under the dataset licences (CC BY 4.0, CC0).
