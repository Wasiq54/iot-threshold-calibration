"""Known-answer unit tests for Step 5 tools (written before the sweep is run).

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/tests/test_s5.py   (exit 0 = all pass)
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import sweep_lib as W  # noqa: E402

FAILS = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        FAILS.append(name)


# thresholds
s = np.arange(1000, dtype=float)
check("R1: n=1000, a=0.01 -> 991st smallest (990)", W.tau_r1(s, 0.01) == 990.0)
check("R1: n=98, a=0.01 -> k=99>n -> +inf", W.tau_r1(np.arange(98.0), 0.01) == np.inf)
check("R1: n=99, a=0.01 -> k=99 -> max (98)", W.tau_r1(np.arange(99.0), 0.01) == 98.0)
check("R1 order-invariant", W.tau_r1(np.random.default_rng(1).permutation(s), 0.01) == 990.0)
u = [np.arange(100.0), np.arange(100.0) + 50]
check("R2: max of unit 99th-smallest = 148", W.tau_r2(u, 0.01) == 148.0)
check("oracle: n=1000, a=0.01 -> 990th smallest (989)", W.tau_oracle(s, 0.01) == 989.0)

# outcome rates with sorted arrays
ev = np.sort(np.arange(100.0))
check("rate_above(89.5) = 0.10", W.rate_above(ev, 89.5) == 0.10)
check("rate_above(89) = 0.10 (strict >)", W.rate_above(ev, 89.0) == 0.10)
check("rate_above(inf) = 0", W.rate_above(ev, np.inf) == 0.0)

# units and arm composition
rng = np.random.default_rng(0)
pools = {5: (0, 10000), 6: (0, 3000), 7: (0, 800), 8: (100, 5100)}
for _ in range(200):
    un = W.draw_units(rng, "A", 4, 1000, [5, 6, 7, 8], pools)
    ok = un is not None and len({x[0] for x in un}) == 4 and all(x[2] == 250 for x in un) \
        and all(pools[x[0]][0] <= x[1] and x[1] + x[2] <= pools[x[0]][1] for x in un)
    if not ok:
        break
check("A4: 4 distinct devices, 250 rows each, inside pools", ok)
for _ in range(200):
    un = W.draw_units(rng, "C", 4, 1000, [5, 6, 8], pools)
    dev = un[0][0]
    lo, hi = pools[dev]
    L = hi - lo
    parts = [(lo + (j * L) // 4, lo + ((j + 1) * L) // 4) for j in range(4)]
    ok = len({x[0] for x in un}) == 1 and all(parts[j][0] <= un[j][1] and un[j][1] + 250 <= parts[j][1] for j in range(4))
    if not ok:
        break
check("C4: one device, one 250-row run inside each quarter", ok)
un = W.draw_units(rng, "base", 1, 1000, [5, 6, 8], pools)
check("baseline: one device, 1000 contiguous rows", len(un) == 1 and un[0][2] == 1000)
check("ineligible C4 (pool 800, need 250 per quarter of 200) -> None", W.draw_units(rng, "C", 4, 1000, [7], pools) is None)
un = W.draw_units(rng, "T", 300, 300, [9], {9: (0, 5000)})
check("T: one run of n_t rows in the reserve", len(un) == 1 and un[0][0] == 9 and un[0][2] == 300 and un[0][1] + 300 <= 5000)
check("seeds deterministic", W.rng_for(1, 3, 4, 2, 4, 1000, 0.01, 0).integers(1 << 30) == W.rng_for(1, 3, 4, 2, 4, 1000, 0.01, 0).integers(1 << 30))
check("seeds differ by arm", W.rng_for(1, 3, 4, 1, 4, 1000, 0.01, 0).integers(1 << 30) != W.rng_for(1, 3, 4, 2, 4, 1000, 0.01, 0).integers(1 << 30))

# known-answer: conformal on i.i.d. scores (exact tail via the normal survival function)
from scipy.stats import norm  # noqa: E402
r = np.random.default_rng(5)
f = np.array([norm.sf(W.tau_r1(r.normal(size=1000), 0.01)) for _ in range(4000)])
se = f.std() / math.sqrt(len(f))
check(f"i.i.d. conformal mean FPR {f.mean():.5f} within [a-1/(n+1), a] +- 3se", 0.01 - 1 / 1001 - 3 * se <= f.mean() <= 0.01 + 3 * se)
big = np.sort(r.normal(size=2_000_000))
p_ex = norm.sf(2.326)
check("rate_above on 2M normals matches exact tail within 4 sd", abs(W.rate_above(big, 2.326) - p_ex) <= 4 * math.sqrt(p_ex * (1 - p_ex) / len(big)))

# statistics and decision
D = -np.arange(1, 10, dtype=float)
check("Wilcoxon one-sided exact p for 9 negatives = 1/512", abs(W.wilcoxon_less(D) - 1 / 512) < 1e-12)
lo, hi = W.boot_median_ci(D, 10000, 13)
check("bootstrap CI contains median and is reproducible", lo <= -5 <= hi and (lo, hi) == W.boot_median_ci(D, 10000, 13))
check("decision: supports", W.decide(np.array([-1.0] * 8 + [1.0]), regret_diff_median=1.0) == "supports")
check("decision: regret > 2pp blocks support", W.decide(np.array([-1.0] * 8 + [1.0]), regret_diff_median=2.5) == "inconclusive")
check("decision: against (<=4 negative)", W.decide(np.array([-1.0] * 4 + [1.0] * 5), regret_diff_median=0.0) == "against")
check("decision: ties are not lower", W.decide(np.array([-1.0] * 6 + [0.0] * 3), regret_diff_median=0.0) != "supports")

print(f"{len(FAILS)} failures")
sys.exit(1 if FAILS else 0)
