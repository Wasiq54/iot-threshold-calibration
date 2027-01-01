"""UNSW-IoTraffic replication (amendment 02): devices, cleaned rows, feature sets, partitions. Tested by tests/test_s6.py.

Partitions (amendment 02 §4): for test device d (index i_d in configs/amendment_02.json), R distinct partitions of the
other 24 devices into 4 training + 4 calibration devices. Each is drawn as rng.choice(others, 8, replace=False) with
rng = numpy.default_rng((2, i_d)), first 4 = training, next 4 = calibration (each sorted); a repeated (train, calib)
pair is redrawn. F65 (R = 5) uses the first 5 partitions.
Amendment 04: F90 = F100 without the 10 *_pcc columns (R = 5, first 5 partitions); CLUSTER = the dependence cluster.
Amendment 05: F90 loads also drop rows_F90_extra (rows shared across devices under F90 only).
"""
import json
from functools import lru_cache

import numpy as np

import fe_dpkt as FE
from common import STUDY

CFG = json.loads((STUDY / "configs" / "amendment_02.json").read_text())
UDEV = [d["index"] for d in CFG["devices"]]
UNAME = {d["index"]: d["name"] for d in CFG["devices"]}
DATA_U = STUDY / "data" / "processed_unsw"
DROP_U = STUDY / "configs" / "unsw_drop_rows.json"
SCORES_U = STUDY / "data" / "scores_unsw"
_H = FE.headers()
FSETS_U = {"F100": FE.f100_index(), "F65": [j for j in FE.f100_index() if not _H[j].startswith("HpHp_")],
           "F90": [j for j in FE.f100_index() if not _H[j].endswith("_pcc")]}
R_MAIN, R_F65, R_F90 = 20, 5, 5
SENS_FSETS = (("F100", R_MAIN), ("F65", R_F65), ("F90", R_F90))
A04 = json.loads((STUDY / "configs" / "amendment_04.json").read_text())
CLUSTER = [i for name in A04["dependence"]["expected_cluster"] for i in UDEV if UNAME[i] == name]
SCEN_U = 3


@lru_cache(maxsize=4)
def _drop_doc(drop_file):
    return json.loads(open(drop_file).read())


def load_unsw_clean(i, fset="F100", data_dir=DATA_U, drop_file=DROP_U):
    """Rows of device i in row order, minus the rows shared across devices (amendment 02 §3), restricted to fset."""
    X = np.load(data_dir / f"dev{i}_benign.npy")
    keep = np.ones(len(X), bool)
    doc = _drop_doc(str(drop_file))
    keep[doc["rows"][str(i)]] = False
    if fset == "F90":                                   # amendment 05 §4: rows shared under F90 only
        keep[doc.get("rows_F90_extra", {}).get(str(i), [])] = False
    return np.ascontiguousarray(X[keep][:, FSETS_U[fset]])


def partitions(i_d, R=R_MAIN):
    others = [x for x in UDEV if x != i_d]
    rng = np.random.default_rng((2, i_d))
    seen, out = set(), []
    while len(out) < R:
        p = [int(x) for x in rng.choice(others, size=8, replace=False)]
        key = (tuple(sorted(p[:4])), tuple(sorted(p[4:])))
        if key not in seen:
            seen.add(key)
            out.append({"train": list(key[0]), "calib": list(key[1])})
    return out


def folds(R=R_MAIN):
    """List of (test device, r, train tuple, calib tuple)."""
    return [(d, r, tuple(p["train"]), tuple(p["calib"])) for d in UDEV for r, p in enumerate(partitions(d, R))]


def model_id(train):
    return "U" + "-".join(f"{x:02d}" for x in train)


def parse_model_id(s):
    return tuple(int(x) for x in s[1:].split("-"))
