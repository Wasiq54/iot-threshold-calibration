# N-BaIoT feature definitions, reconstructed for the second dataset (Step 4b)

Date: 2026-12-15. Evidence script: `04_studies/2026-12_nbaiot_calibration/src/s4b_nbaiot_invariants.py`. Results: `04_studies/2026-12_nbaiot_calibration/results/s4b_nbaiot_invariants.json`. Data: the N-BaIoT benign CSVs (UCI copy), all rows, 9 devices, float64.

## Why
- UNSW-IoTraffic is raw pcap, so we must compute N-BaIoT's 115 features ourselves.
- The vendored Kitsune-py `netStat.py` (commit 7c8ea51e) does **not** reproduce N-BaIoT:
  - its H block is commented out, leaving 100 features
  - its HH 1D stats are keyed on the source IP alone
  - its paired output is `[w, mean, variance, radius, magnitude, cov, pcc]`, but N-BaIoT's is `[w, mean, std, magnitude, radius, cov, pcc]`
- Extractor v1 (Kitsune-py's 100 features) was therefore replaced by v2: `src/fe_dpkt.py`. v1 is kept in `_superseded/`.

## Invariants measured on N-BaIoT (minimum over 9 devices × 5 lambdas)

| Id | Invariant | Min share of rows | Conclusion |
|---|---|---|---|
| I1 | H equals MI_dir (weight, mean, variance) | 0.995 | H = 1D stats keyed on srcIP, kept in its own table |
| I3 | HH weight = HH_jit weight | 1.000 | HH 1D stream = the channel srcIP→dstIP |
| I4 | HH weight ≤ H weight | 1.000 (strictly less on 9–99.9% of rows) | HH is narrower than the source. Kitsune-py would give 0% strictly less |
| I5 | HpHp weight ≤ HH weight | 0.930 | Mostly a sub-stream of the channel (see assumption A2) |
| I8 | HH magnitude ≥ HH mean | 1.000 | The magnitude column holds sqrt(mean1² + mean2²) |
| I9b | Partner empty: radius = (3rd column)² | 1.000 (alternative radius = 3rd column: ≤ 0.0003) | 3rd column = std; radius = sqrt(var1² + var2²), as in AfterImage |
| I7b | Channel = whole source: HH 3rd column = sqrt(H variance) | 0.89–1.00 in 10 of 11 cells with n ≥ 50; device 7 at L1 = 0.24 (alternative = H variance: 0.000) | HH 3rd column = std |

I7 and I9 (looser versions) are ill-conditioned (variance = CF2/w − mean² cancels) and are kept only for transparency.

## Definitions used (fe_dpkt.py v2; unit tests I1–I10 in tests/test_s4b.py)
- MI_dir: 1D, key srcMAC+srcIP → weight, mean, variance.
- H: 1D, key srcIP → weight, mean, variance.
- HH: channel srcIP>dstIP; 2D partner dstIP>srcIP → weight, mean, std, magnitude, radius, covariance, pcc.
- HH_jit: 1D inter-arrival time on channel srcIP>dstIP (dropped in F100).
- HpHp: socket channel srcIP/sport>dstIP/dport (ARP: srcMAC>dstMAC); 2D partner = reverse.
- Lambdas: 5, 3, 1, 0.1, 0.01. The statistics are the unchanged AfterImage.py, with NumPy 2's removed `np.Inf` alias restored as `np.inf`.

## Assumptions not testable on the CSVs (state them in the paper)
- **A1:** the 2D partner is the reverse direction (Kitsune paper, NDSS 2018). Consistent with I8; not provable without N-BaIoT pcaps.
- **A2:** HpHp is keyed on the socket channel. I5 holds on ≥ 93% of rows; the rest may be ARP/L2 frames or a source-socket key. Planned sensitivity: the source-socket key.
- **Consequence:** UNSW features follow the same definitions, but numerical identity with N-BaIoT's generator cannot be proven. The UNSW analysis is within-dataset (FPR), so it needs the same definitions, not identical numbers.
