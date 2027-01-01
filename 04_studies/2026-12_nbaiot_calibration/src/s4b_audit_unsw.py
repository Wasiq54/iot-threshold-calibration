"""Step 4b audit of the UNSW-IoTraffic features (amendment 02 §3, Step 3b list). Tested by tests/test_s4b_audit.py.

Reads data/processed_unsw/dev<i>_benign.npy (float32), dev<i>_benign_f64.npy and dev<i>_meta.json for the 25 devices of
configs/amendment_02.json. Writes results/s4b_unsw_audit.json and configs/unsw_drop_rows.json (fix rule of amendment 01:
benign rows whose float32 vector under F100 or F65 occurs in another device are removed from every role).
Pass/fail ("must") rules are applied by src/s4b_check.py. Uses no model and no outcome.

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/src/s4b_audit_unsw.py
"""
import hashlib
import itertools
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_lib as A  # noqa: E402
import fe_dpkt as FE  # noqa: E402
from common import write_json  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
DATA = STUDY / "data" / "processed_unsw"
H = FE.headers()
F100 = FE.f100_index()
F65 = [j for j in F100 if not H[j].startswith("HpHp_")]
F90 = [j for j in F100 if not H[j].endswith("_pcc")]          # amendment 04/05: sensitivity without pcc
JIT_MEAN = [j for j, h in enumerate(H) if h.startswith("HH_jit_") and h.endswith("_mean")]
DROP_FILE = STUDY / "configs" / "unsw_drop_rows.json"


def thinned_rows(n, s):
    return -(-n // s)


def count_diff(parsed, skipped, summary):
    f = parsed + skipped
    return {"frames": f, "summary": summary, "diff": f - summary, "rel": round(abs(f - summary) / summary, 5)}


def f90_extra(B, union_rows):
    """Amendment 05 §4: rows shared across devices under F90 that are not already in the F100/F65 union (F90 loads only)."""
    sh = shared_rows(B, {"F90": F90})["rows"]
    return {d: sorted(set(sh[d]) - set(union_rows[d])) for d in B}


def shared_rows(B, fsets):
    """Rows of each device whose float32 vector (under any feature set) also occurs in another device."""
    drop, per = {d: set() for d in B}, {}
    for name, cols in fsets.items():
        rows = {d: A._rows(B[d][:, cols]) for d in B}
        cnt = Counter()
        for d in B:
            cnt.update(set(rows[d]))
        shared = {x for x, c in cnt.items() if c > 1}
        per[name] = {"shared_unique_values": len(shared), "rows": {d: sum(x in shared for x in rows[d]) for d in B}}
        for d in B:
            drop[d] |= {i for i, x in enumerate(rows[d]) if x in shared}
        del rows, cnt, shared
    return {"per_feature_set": per, "n_dropped": {d: len(drop[d]) for d in B}, "rows": {d: sorted(drop[d]) for d in B}}


def dup_f32_f64(X64):
    """Within-array exact duplicate rows in float64 and after rounding to float32."""
    X64 = np.ascontiguousarray(np.asarray(X64, dtype=np.float64) + 0.0)
    r64 = X64.view(np.dtype((np.void, X64.shape[1] * 8))).ravel().tolist()
    return {"f64": len(r64) - len(set(r64)), "f32": A.dup_within(X64)}


def jitter_over_span(X, span):
    """Rows with an HH_jit mean above the capture span (impossible for correct jitter; the N-BaIoT timestamp artefact)."""
    return int((np.asarray(X, dtype=np.float64)[:, JIT_MEAN] > span + 1.0).any(1).sum())


def thirds_ks(X):
    n = len(X)
    return round(A.mean_ks(X[: n // 3], X[n - n // 3:]), 4)


def main():
    t0 = time.time()
    cfg = json.loads((STUDY / "configs" / "amendment_02.json").read_text())
    frozen = json.loads((STUDY / "configs" / "frozen_hashes.json").read_text())["sha256"]["src/fe_dpkt.py"]
    devs = [d["index"] for d in cfg["devices"]]
    name = {d["index"]: d["name"] for d in cfg["devices"]}
    out = {"devices": {i: name[i] for i in devs}, "feature_sets": {"F100": len(F100), "F65": len(F65), "F90": len(F90)}}

    # Integrity
    B, integ = {}, {}
    for d in cfg["devices"]:
        i = d["index"]
        m = json.loads((DATA / f"dev{i}_meta.json").read_text())
        X32 = np.load(DATA / f"dev{i}_benign.npy")
        X64 = np.load(DATA / f"dev{i}_benign_f64.npy")
        span = m["t_last"] - m["t_first"]
        integ[i] = {"pcap": m["pcap"], "mac_in_name": d["mac"].replace(":", "").lower() in m["pcap"].lower(),
                    "packets_parsed": m["packets_parsed"], "frames_skipped": m["frames_skipped"],
                    "excluded_frames": m.get("excluded_frames", 0),
                    "skipped_frac": round(m["frames_skipped"] / (m["packets_parsed"] + m["frames_skipped"]), 6),
                    "vs_summary": count_diff(m["packets_parsed"], m["frames_skipped"], d["summary_packets"]),
                    "s": m["s"], "rows": int(len(X32)), "rows_expected": thinned_rows(m["packets_parsed"], m["s"]),
                    "shape_ok": X32.shape == X64.shape == (m["rows"], 115),
                    "f32_equals_rounded_f64": bool(np.array_equal(X32, X64.astype(np.float32))),
                    "sha256_ok": hashlib.sha256(np.ascontiguousarray(X32).tobytes()).hexdigest() == m["sha256_f32"], "extractor_frozen": m["extractor_sha256"] == frozen,
                    "finite": bool(np.isfinite(X64).all()), "span_days": round(span / 86400, 2),
                    "t_first": m["t_first"], "t_last": m["t_last"], "seconds": m["seconds"],
                    "jitter_over_span_rows": jitter_over_span(X64, span),
                    "dup_within_F100": dup_f32_f64(X64[:, F100])}
        integ[i]["dup_within_F100"]["f32_frac"] = round(integ[i]["dup_within_F100"]["f32"] / len(X32), 5)
        B[i] = X32
        del X64
    out["integrity"] = integ
    print(f"integrity done ({time.time() - t0:.0f} s)", flush=True)

    # Cross-device shared rows -> drop list (fix rule)
    drop = shared_rows(B, {"F100": F100, "F65": F65})
    ex = f90_extra(B, drop["rows"])
    write_json(DROP_FILE, {"rule": "amendment 02 §3 / amendment 01: drop benign rows whose float32 vector under F100 or F65 "
                                   "occurs in another device's rows (all roles); amendment 05 §4: rows_F90_extra are dropped "
                                   "in F90 loads only", **drop, "rows_F90_extra": ex, "n_F90_extra": {i: len(v) for i, v in ex.items()}})
    out["shared_rows"] = {"per_feature_set": drop["per_feature_set"], "n_dropped": drop["n_dropped"],
                          "n_F90_extra": {i: len(v) for i, v in ex.items()}}
    nf90 = {i: len(B[i]) - len(drop["rows"][i]) - len(ex[i]) for i in devs}
    out["after_drop_F90"] = {i: {"rows": n, "reserve": A.reserve_cut(n), "eval": n - A.reserve_cut(n)} for i, n in nf90.items()}
    C = {i: np.delete(B[i], drop["rows"][i], axis=0)[:, F100] for i in devs}
    del B
    out["after_drop"] = {i: {"rows": len(C[i]), "reserve": A.reserve_cut(len(C[i])),
                             "eval": len(C[i]) - A.reserve_cut(len(C[i]))} for i in devs}
    out["eval_in_reserve_frac"] = {i: round(A.cross_overlap(C[i][:A.reserve_cut(len(C[i]))], C[i][A.reserve_cut(len(C[i])):])
                                            / (len(C[i]) - A.reserve_cut(len(C[i]))), 5) for i in devs}
    print(f"shared rows done ({time.time() - t0:.0f} s)", flush=True)

    # Columns (F100, cleaned rows)
    fn = [H[j] for j in F100]
    pooled = np.concatenate([C[i] for i in devs])
    out["constant_columns_per_device"] = {i: [fn[j] for j in A.constant_features(C[i])] for i in devs}
    out["constant_columns_pooled"] = [fn[j] for j in A.constant_features(pooled)]
    out["identical_columns_pooled"] = [[fn[j] for j in g] for g in A.identical_columns(pooled)]
    mx = np.abs(pooled.astype(np.float64)).max(0)
    out["top10_max_abs_F100"] = [[fn[j], float(mx[j])] for j in np.argsort(-mx)[:10]]
    del pooled

    # Drift (descriptive)
    out["within_meanKS_first_vs_last_third"] = {i: thirds_ks(C[i]) for i in devs}
    out["within_meanKS_reserve_vs_eval"] = {i: round(A.mean_ks(C[i][:A.reserve_cut(len(C[i]))],
                                                               C[i][A.reserve_cut(len(C[i])):]), 4) for i in devs}
    T2 = np.zeros((len(devs), len(devs)))
    for a, b in itertools.combinations(range(len(devs)), 2):
        T2[a, b] = T2[b, a] = A.mean_ks(C[devs[a]], C[devs[b]])
    iu = np.triu_indices(len(devs), 1)
    med = float(np.median(T2[iu]))
    out["between_meanKS"] = np.round(T2, 4).tolist()
    out["between_meanKS_median"] = round(med, 4)
    k = int(np.argmin(T2 + np.eye(len(devs)) * 9))
    out["between_meanKS_min"] = {"value": round(float(T2.flat[k]), 4),
                                 "pair": [name[devs[k // len(devs)]], name[devs[k % len(devs)]]]}
    out["drift_thirds_gt_median_between"] = [name[i] for i in devs if out["within_meanKS_first_vs_last_third"][i] > med]
    out["seconds"] = round(time.time() - t0, 1)
    write_json(STUDY / "results" / "s4b_unsw_audit.json", out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("between_meanKS", "integrity")}, default=str)[:5000])



if __name__ == "__main__":
    main()
