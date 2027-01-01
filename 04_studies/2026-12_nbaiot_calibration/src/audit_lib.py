"""Audit tools for Step 3b (see ../step3b_plan.md). Unit-tested by ../tests/test_s3b.py.

Exact row equality is bitwise on float32 after mapping -0.0 to +0.0 (no NaN in the data).
"""
import itertools

import numpy as np

from ae import Scaler, cap_rows
from common import DEVICES, RESERVE_FRAC, S2_TRAIN_FRAC


def _rows(X):
    X = np.ascontiguousarray(np.asarray(X, dtype=np.float32) + np.float32(0.0))  # -0.0 -> +0.0
    return X.view(np.dtype((np.void, X.shape[1] * 4))).ravel().tolist()        # list of bytes


def dup_within(X):
    """Rows that exactly repeat an earlier row of X."""
    r = _rows(X)
    return len(r) - len(set(r))


def overlap_mask(A, B):
    """Boolean mask over rows of B: True if the row occurs exactly in A."""
    sa = set(_rows(A))
    return np.fromiter((x in sa for x in _rows(B)), dtype=bool, count=len(B))


def cross_overlap(A, B):
    """Number of rows of B that occur exactly in A."""
    return int(overlap_mask(A, B).sum())


def ks_stat(a, b):
    """Two-sample Kolmogorov-Smirnov statistic (exact sup |F_a - F_b|, ties handled)."""
    a = np.sort(np.asarray(a, dtype=np.float64)); b = np.sort(np.asarray(b, dtype=np.float64))
    v = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, v, "right") / len(a) - np.searchsorted(b, v, "right") / len(b))))


def mean_ks(XA, XB, n=5000):
    """Mean KS over features on evenly spaced (time-covering) subsamples of n rows."""
    a, b = cap_rows(XA, n), cap_rows(XB, n)
    return float(np.mean([ks_stat(a[:, j], b[:, j]) for j in range(a.shape[1])]))


def constant_features(X, tol=1e-6):
    return np.flatnonzero(np.asarray(X, dtype=np.float64).std(0) < tol)


def identical_columns(X):
    cols = np.ascontiguousarray(np.asarray(X).T)
    groups = {}
    for j in range(cols.shape[0]):
        groups.setdefault(cols[j].tobytes(), []).append(j)
    return [g for g in groups.values() if len(g) > 1]


def z_stats(train, test):
    """Standardise test rows with the training scaler (protocol rule) and summarise extremes."""
    Z = Scaler(train)(test)
    fin = np.isfinite(Z)
    Za = np.abs(np.where(fin, Z, 0))
    return {"nonfinite": int((~fin).sum()), "max_abs_z": float(Za.max()),
            "frac_entries_gt10": float((Za > 10).mean()), "frac_rows_any_gt10": float((Za > 10).any(1).mean())}


def reserve_cut(n):
    """Rows [0, cut) are the reserve (arm T); [cut, n) the evaluation rows (Step 1 definition)."""
    return int(RESERVE_FRAC * n)


def s2_cut(n):
    """Rows [0, cut) train S2 models; [cut, n) are the S2 calibration pool (Step 1 definition)."""
    return int(S2_TRAIN_FRAC * n)


def partition_repeats(parts):
    keys = [tuple(p["train"]) for p in parts]
    return len(keys) - len(set(keys))


def distinct_partitions(d, R=20):
    """R distinct 4/4 train/calib partitions of the 8 other devices, drawn without replacement (seed 1000*d)."""
    others = [x for x in DEVICES if x != d]
    combos = list(itertools.combinations(others, 4))
    idx = np.random.default_rng(1000 * d).choice(len(combos), size=R, replace=False)
    return [{"train": list(combos[i]), "calib": sorted(set(others) - set(combos[i]))} for i in idx]


def gap_at(hist, E):
    best = min(hist)
    return float((min(hist[:E]) - best) / best)


def choose_E(gaps, cands, med_tol=0.02, max_tol=0.05, fallback=400):
    for E in cands:
        g = [gaps[c][E] for c in gaps]
        if np.median(g) <= med_tol and max(g) <= max_tol:
            return E
    return fallback


def patience_stop(hist, patience, min_delta=1e-9):
    """Epochs run and best value if early stopping (as in ae.train_ae) had been applied to hist."""
    best, bad = np.inf, 0
    for ep, v in enumerate(hist):
        if v < best - min_delta:
            best, bad = v, 0
        else:
            bad += 1
            if bad >= patience:
                return ep + 1, best
    return len(hist), best
