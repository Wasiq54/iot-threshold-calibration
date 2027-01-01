"""Checks for step 3: arm composition and completeness. Exit 1 on failure."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from common import *
df = pd.read_csv(os.path.join(RES, "sweep_draws.csv.gz")); fails = []
c = df.groupby(["fold", "model", "arm", "k"]).size()
if (c != DRAWS).any(): fails.append("draw count")
if len(c) != len(ATTACK_GROUPS) * 2 * (1 + 3 * (len(KS) - 1)): fails.append(f"cells {len(c)}")
A, B, C, Z = (df[df.arm == a] for a in ("A", "B", "C", "base"))
if not (A.n_groups == A.k).all(): fails.append("A: groups != k")
if not ((B.n_units == B.k) & (B.n_groups == 1)).all(): fails.append("B: composition")
if not ((C.n_units == 1)).all() or not (Z.n_units == 1).all(): fails.append("C/base: composition")
if not np.isfinite(df.tau).all() or not df[["fpr", "fpr_win", "recall"]].stack().between(0, 1).all(): fails.append("values")
json.dump(dict(fails=fails, cells=int(len(c)), rows=int(len(df))), open(os.path.join(CHK, "step3_checks.json"), "w"), indent=1)
print("FAILS:", fails, "cells", len(c), "rows", len(df)); sys.exit(1 if fails else 0)
