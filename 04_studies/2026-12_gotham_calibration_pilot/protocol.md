# Evaluation protocol: Gotham calibration-diversity pilot

Fixed 2026-12-13 before any model was trained or scored. Any later change is listed under **Deviations** with its reason.

## Question, hypothesis, and primary outcome

- **Question:** With the same number of benign calibration packets N, does drawing them from k distinct behaviour groups (arm A) give fewer excess false alarms on an unseen behaviour group than drawing them from k devices of one group (arm B) or from k time segments of one device (arm C)?
- **Hypothesis H1:** At k ∈ {4, 8}, A has a lower P(FPR > 2α) than both B and C.
- **Primary outcome:** P(FPR_test > 2α) across calibration draws, for each held-out group, model, arm, and k.
- **Secondary outcomes:** mean and 90th-percentile test FPR; attack recall at the same threshold; FPR over 10-s windows (a window alarms if any packet in it alarms).

## Data and inclusion

- **Source:** Gotham 2025, Zenodo 14502760, the 78 `processed/*.csv` files (CRC-checked). Behaviour groups come from `02_datasets/inventory/gotham_out/clusters_all.json`.
- **Excluded files:** `cooler-motor-1`, `hydraulic-system-1`, and `predictive-maintenance-1`. These files contain exact copies of their siblings 10–15 and have no attack rows.
- **Labels:** `Benign` = 0. Any named attack = 1. `Unknown` rows are excluded from training and evaluation.
- **Benign phase:** 2025-01-14 18:00–20:59 UTC. Test FPR and calibration use benign-phase packets only. Benign packets from attack phases may be used for training only.

## Roles and split units

- **Unit:** behaviour group. All devices in a group take the same role. Group IDs are set before modelling.
- **Attack-bearing groups (5 folds):** combined-cycle (G1), domotic/air-quality (G4), building-monitor (G7), IP cameras (G11), and city-power (G14).
- **Within fold f:**
  - **Test:** all devices in the held-out group.
  - **Training:** the other four attack-bearing groups.
  - **Calibration pool:** the benign-only groups G2, G3, G5, G6, G8, G9, G10, G12, G13, and G16. These are never used for training or testing.
- **Checks:** no device or group appears in two roles. No exact packet, matched on time, IPs, length, checksums, and ports, appears in two roles. Identical identifier-free feature vectors are reported, not removed, because replicas are expected to emit them.

## Features

All features are computed from the packet alone, with no identifiers:

- `frame.len`; protocol-stack indicators (tcp, udp, mqtt, coap, tls, rtsp, rtp, rtcp, dns, ntp, icmp, http, telnet, data, gre)
- `ip.proto`; `ip.flags`; `ip.tos`; `tcp.flags`
- TCP window value and scale factor; `tcp.pdu.size`; TCP options length in bytes
- Minimum port number; whether each port is below 1024
- Outbound flag (source IP equals the device's own IP)

Excluded: `frame.time`, MAC, IP, checksums, raw `tcp.options`, and TTL. TTL encodes hop count and network location, so it may be added only as a sensitivity check. Missing values are set to -1. The MLP uses a standardisation scaler fitted on training rows only.

## Models

Hyperparameters are fixed before running. There is no tuning on test or calibration data.

- **Random Forest:** 300 trees, `min_samples_leaf=5`, `class_weight="balanced_subsample"`, `max_features="sqrt"`, seed 7.
- **MLP:** 2 hidden layers of 128 and 64 units with ReLU and dropout 0.1. Trained with Adam (learning rate 1e-3) and class-weighted BCE for 8 epochs with batch size 4,096, seed 7, on the GPU.
- **Training data per fold:** all benign rows of the training groups, capped at 300,000 per device. Attack rows are capped at 400,000 per fold, sampled with equal shares per attack label where available (seed 7).
- **Sanity check:** a random 10% of training rows is held out to report AUC. It is not used for selection.
- **Score:** the predicted attack probability.

## Calibration sweep

- **Budget:** N = 1,000 packets. α = 0.01.
- **Threshold:** τ = the ⌈(N+1)(1−α)⌉-th smallest calibration score. A packet alarms when its score is above τ.
- **Calibration units:** each of the k units contributes one contiguous run of N/k packets in time order, with a random start. A unit's runs never overlap.
- **Arms:**
  - **k = 1:** one run of N packets from one random eligible device. All arms share this baseline.
  - **A:** k devices from k distinct groups.
  - **B:** k devices from one group that has at least k eligible devices.
  - **C:** k non-overlapping runs from one device.
- **Settings:** k ∈ {1, 2, 4, 8}. 400 draws per fold × model × arm × k, with seeds fixed per cell.
- **Eligibility:** a device is eligible when it has at least N benign-phase packets.

## Evaluation and uncertainty

- **Test FPR:** measured on all benign-phase packets of the test group.
- **Recall:** measured on at most 300,000 attack rows of the test group, sampled per label with seed 11.
- **Reporting:** per fold (5 groups) and pooled over folds. Uncertainty for between-arm differences comes from a bootstrap over draws, plus a sign count over folds. Five folds are the independent units, so no p-value treats packets or draws as independent units.

## Decision rule

- **Supports H1:** at k = 4 and k = 8, for both models, P(FPR > 2α) under A is lower than under B and C in at least 4 of 5 folds, and A's median recall is at most 2 percentage points below C's. Next step: replicate on N-BaIoT.
- **Against H1:** A ≤ C in at least 3 of 5 folds. Next step: narrow or drop the diversity claim.
- **Otherwise:** inconclusive. N-BaIoT decides.

## Resources and threats to validity

- **Resources:** wall time, peak RAM, and GPU memory per step are recorded in `experiment_log.md`.
- **Threats to validity:**
  - Gotham is simulated and its benign phase is one 2-hour window.
  - Only 5 attack-bearing groups exist, and 4 of them have small benign volumes.
  - Packet-level dependence and ties.
  - Behaviour groups come from a heuristic threshold (TVD ≤ 0.2).
  - Groups with only one eligible device cannot contribute to arm B.

## Deviations

- 2026-12-13, written before any sweep results existed. **Clarification of the decision rule:** "A ≤ C" means P(FPR > 2α) under A is not lower than under C. The rule is applied separately to each (k, model) combination with k ∈ {4, 8}. "Against H1" applies when this holds in at least 3 of 5 folds for at least 3 of the 4 combinations. Equal values count as "not lower". Arm C takes one run of N/k packets from each of k equal consecutive parts of the device's benign-phase series.
- 2026-12-13, observed in step 2 before the sweep: holdout AUC is about 1.0 on training-distribution data. This is recorded as a saturation note. Nothing was changed.
- 2026-12-13, before sweep results: in the baseline and arms A and C, the group is chosen uniformly first and then a device within it, so arms do not over-sample types with many replicas. Arm B chooses uniformly among groups with at least k eligible devices; at k = 8 only two groups qualify.
