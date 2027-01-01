# Experiment log

Pre-registered protocol: protocol.md (fixed 2026-12-13 before modelling). Environment: ../../.venv (Python 3.12, scikit-learn 1.10.0, torch 2.11.0+cu128, pandas 2.3.0).

- 2026-12-13 23:11:28 Step 1 prepare: 75 devices, 34,676,701 rows, 5,576,720 benign-phase benign, 22,733,036 attack; 137,666 duplicate rows of combined-cycle-10 removed; Unknown excluded; 2m54s, 9.8 GB peak RAM. Checks passed (checkpoints/step1_checks.json).
- 2026-12-13 23:24:26 Step 2 train/score: 5 folds x RF/MLP, 4m45s + 1m36s, 16.4 GB peak RAM, MLP peak GPU 1.15 GB. Checks passed: no device/group/exact packet in two roles; scores valid. Holdout AUC 0.9999-1.0 (saturated). Untuned 0.5 threshold: fold 11 (cameras) test FPR 1.0 RF / 0.994 MLP with 0% of test benign vectors seen in training benign; fold 14 FPR 0.025; others <=0.004. Test benign sizes: G1 2,554, G4 10,048, G7 8,692, G11 4,031,690, G14 474 packets.
- 2026-12-13 23:25:53 Step 3 sweep: 40,000 draws (5 folds x 2 models x 10 arm-k cells x 400), 7 s. Checks passed (checkpoints/step3_checks.json).
- 2026-12-13 23:25:53 Step 4 report: pre-registered verdict INCONCLUSIVE (floor ties in 2/5 folds per model; MLP recall collapse). Pooled P(FPR>2%) RF: A 0.38->0.20 (k=1->8), B 0.60 at k=8, C ~0.39; MLP: A 0.17->0.00 but median recall 0.30->0.00.
- 2026-12-13 23:25:53 EXPLORATORY (not pre-registered) oracle comparison: RF mean |FPR-alpha| A 0.175->0.015 (k=1->8), B/C no improvement, recall regret ~0; MLP recall regret 0.96 under A k=8. See REPORT.md.
