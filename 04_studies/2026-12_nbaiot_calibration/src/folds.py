"""Fold and role definitions for Steps 4-6 (protocol v2 + Amendment 01). Unit-tested by ../tests/test_s4.py.

- Benign rows are the Amendment-01 cleaned rows (common.load_benign_clean); cuts use the cleaned length.
- A model depends only on its training rows: an S1 model is identified by its 4 training devices, so a
  training set shared by several (test device, partition) folds is trained once (identical by seed).
"""
import json

import numpy as np

from audit_lib import reserve_cut, s2_cut
from common import DEVICES, SEED_RECALL, STUDY

AMENDMENT = STUDY / "configs" / "amendment_01.json"


def amendment():
    return json.loads(AMENDMENT.read_text())


def s1_partitions():
    return json.loads((STUDY / amendment()["s1_partitions_file"]).read_text())


def s1_folds(parts):
    """List of (test device, r, train tuple, calib tuple)."""
    return [(int(d), r, tuple(p["train"]), tuple(p["calib"])) for d in sorted(parts, key=int) for r, p in enumerate(parts[d])]


def unique_train_sets(parts):
    return sorted({f[2] for f in s1_folds(parts)})


def model_id(train):
    return "T" + "".join(map(str, train))


def roles_ok(d, train, calib):
    others = [x for x in DEVICES if x != d]
    return (len(set(train)) == len(train) and not set(train) & set(calib) and d not in train and d not in calib
            and sorted(set(train) | set(calib)) == others)


def benign_roles(n):
    """Row ranges of a device's cleaned benign rows: reserve (arm T), evaluation (FPR), S2 train, S2 pool."""
    rc, sc = reserve_cut(n), s2_cut(n)
    return {"reserve": (0, rc), "eval": (rc, n), "s2_train": (0, sc), "s2_pool": (sc, n)}


def recall_index(meta, d, cap=200_000):
    """Per family: indices into the device's attack rows, equal share per attack type (cap // n_types each),
    sampled without replacement, seed (SEED_RECALL, d), returned sorted."""
    out = {}
    rng = np.random.default_rng((SEED_RECALL, d))
    for fam in sorted({s["family"] for s in meta}):
        segs = [s for s in meta if s["family"] == fam]
        k = cap // len(segs)
        idx = [np.sort(rng.choice(np.arange(s["start"], s["stop"]), size=min(k, s["stop"] - s["start"]), replace=False))
               for s in segs]
        out[fam] = np.concatenate(idx)
    return out
