"""Step 5 sweep tools (see ../step5_plan.md). Unit-tested by ../tests/test_s5.py."""
import math

import numpy as np
from scipy.stats import wilcoxon

ARM_CODE = {"base": 0, "A": 1, "C": 2, "T": 3}


def tau_r1(scores, alpha):
    s = np.sort(np.asarray(scores, dtype=np.float64))
    k = math.ceil((len(s) + 1) * (1 - alpha) - 1e-12)
    return float(s[k - 1]) if k <= len(s) else np.inf


def _q_emp(s, alpha):
    s = np.sort(np.asarray(s, dtype=np.float64))
    return float(s[max(1, math.ceil(len(s) * (1 - alpha) - 1e-12)) - 1])


def tau_r2(units, alpha):
    return max(_q_emp(u, alpha) for u in units)


def tau_oracle(eval_scores, alpha):
    return _q_emp(eval_scores, alpha)


def rate_above(sorted_scores, tau):
    """Share of scores > tau (input must be sorted ascending)."""
    n = len(sorted_scores)
    return (n - int(np.searchsorted(sorted_scores, tau, side="right"))) / n


def rng_for(scen, d, r, arm, k, N, alpha, block):
    return np.random.default_rng((scen, d, r, arm, k, N, int(round(alpha * 1000)), block))


def _run(rng, lo, hi, m):
    if hi - lo < m:
        return None
    return int(rng.integers(lo, hi - m + 1))


def draw_units(rng, arm, k, N, devs, pools):
    """Units [(device, start, length)] for one draw; None if ineligible. For T, k is n_t and devs = [d]."""
    if arm == "T":
        lo, hi = pools[devs[0]]
        st = _run(rng, lo, hi, k)
        return None if st is None else [(devs[0], st, k)]
    if arm in ("base", "A"):
        kk = 1 if arm == "base" else k
        m = N // kk
        chosen = [int(x) for x in rng.choice(devs, size=kk, replace=False)]
        out = []
        for c in chosen:
            st = _run(rng, *pools[c], m)
            if st is None:
                return None
            out.append((c, st, m))
        return out
    if arm == "C":
        m = N // k
        c = int(rng.choice(devs))
        lo, hi = pools[c]
        L = hi - lo
        out = []
        for j in range(k):
            st = _run(rng, lo + (j * L) // k, lo + ((j + 1) * L) // k, m)
            if st is None:
                return None
            out.append((c, st, m))
        return out
    raise ValueError(arm)


def wilcoxon_less(D):
    return float(wilcoxon(D, alternative="less").pvalue)


def boot_median_ci(D, B=10000, seed=13):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(D), size=(B, len(D)))
    med = np.median(np.asarray(D)[idx], axis=1)
    return float(np.percentile(med, 2.5)), float(np.percentile(med, 97.5))


def decide(D, regret_diff_median):
    """Protocol section 7 (ties count as not lower)."""
    neg = int((np.asarray(D) < 0).sum())
    p = wilcoxon_less(D) if np.any(np.asarray(D) != 0) else 1.0
    if p < 0.05 and neg >= 7 and regret_diff_median <= 2.0:
        return "supports"
    if neg <= 4:
        return "against"
    return "inconclusive"
