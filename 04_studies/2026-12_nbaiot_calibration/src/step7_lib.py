"""Step 7 comparison tools (step7_plan.md §4): output inventory and file-by-file comparison of the original study with the
fresh rerun. Tested by tests/test_s7.py (written first)."""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

RTOL = 1e-6
VOLATILE = frozenset({"seconds", "seconds_total", "model_seconds", "wall_seconds", "gpu_peak_mb"})
META_CORE = ["pcap", "idx", "packets_parsed", "frames_skipped", "max_rows", "s", "rows", "finite", "t_first", "t_last",
             "sha256_f32", "extractor_sha256"]
GEN_CONFIGS = ["s1_partitions.json", "s1_partitions_v2.json", "benign_drop_rows.json", "unsw_episodes.json", "unsw_drop_rows.json"]
ALLOWED_ADDED = ("dpkt==1.9.8",)
# deviation S7-01 (2026-12-15): empty placeholders are not outputs; one declared metadata-key exception
PLACEHOLDERS = frozenset({".gitkeep"})
DECLARED_EXTRA_KEYS = {"results/step3b_audit.json": {"feature_set": "F115", "clean": False}}
EQUAL_STATUSES = ("exact", "tol", "declared_keys")


def make_norm(repro_name, orig_name):
    return lambda s: s.replace(repro_name, orig_name) if isinstance(s, str) else s


def num_close(a, b, rtol=RTOL):
    a, b = float(a), float(b)
    if a == b or (math.isnan(a) and math.isnan(b)):
        return "exact"
    if not (math.isfinite(a) and math.isfinite(b)):
        return None
    return "tol" if abs(a - b) <= rtol * max(abs(a), abs(b)) else None


def _isnum(x):
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))


def cmp_obj(a, b, path="", norm=None, volatile=VOLATILE, rtol=RTOL):
    """Recursive comparison. Returns (list of difference strings, number of tolerance matches)."""
    norm = norm or (lambda s: s)
    diffs, nt = [], 0
    if isinstance(a, dict) and isinstance(b, dict):
        ka, kb = set(a) - volatile, set(b) - volatile
        diffs += [f"{path}/{k}: missing in repro" for k in sorted(ka - kb, key=str)]
        diffs += [f"{path}/{k}: extra in repro" for k in sorted(kb - ka, key=str)]
        for k in sorted(ka & kb, key=str):
            d, t = cmp_obj(a[k], b[k], f"{path}/{k}", norm, volatile, rtol)
            diffs += d
            nt += t
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            diffs.append(f"{path}: length {len(a)} vs {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                d, t = cmp_obj(x, y, f"{path}[{i}]", norm, volatile, rtol)
                diffs += d
                nt += t
    elif isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
        if not (isinstance(a, (bool, np.bool_)) and isinstance(b, (bool, np.bool_)) and bool(a) == bool(b)):
            diffs.append(f"{path}: {a!r} vs {b!r}")
    elif _isnum(a) and _isnum(b):
        r = num_close(a, b, rtol)
        if r is None:
            diffs.append(f"{path}: {a!r} vs {b!r}")
        nt += r == "tol"
    elif isinstance(a, str) and isinstance(b, str):
        if norm(a) != norm(b):
            diffs.append(f"{path}: {a[:80]!r} vs {b[:80]!r}")
    elif a is None and b is None:
        pass
    else:
        diffs.append(f"{path}: type {type(a).__name__} vs {type(b).__name__}")
    return diffs, int(nt)


def cmp_arrays(A, B, allow_tol, rtol=RTOL):
    if A.shape != B.shape or A.dtype != B.dtype:
        return f"diff: shape/dtype {A.shape}/{A.dtype} vs {B.shape}/{B.dtype}"
    if A.dtype.kind in "fc":
        if np.array_equal(A, B, equal_nan=True):
            return "exact"
        na, nb = np.isnan(A), np.isnan(B)
        if not np.array_equal(na, nb):
            return "diff: NaN pattern"
        a, b = A[~na].astype(np.float64), B[~nb].astype(np.float64)
        den = np.maximum(np.abs(a), np.abs(b))
        rel = float(np.max(np.where(den > 0, np.abs(a - b) / np.where(den > 0, den, 1), 0.0))) if a.size else 0.0
        return "tol" if (allow_tol and rel <= rtol) else f"diff: max rel {rel:.3e}"
    return "exact" if np.array_equal(A, B) else "diff: values"


def meta_core(m):
    out = {k: m.get(k) for k in META_CORE}
    out["excluded_frames"] = m.get("excluded_frames", 0)
    return out


def _env_parts(text):
    lines = text.split("\n")
    i = lines.index("---- pip freeze ----")
    j = lines.index("---- nvidia-smi ----") if "---- nvidia-smi ----" in lines else len(lines)
    return [x for x in lines[:i] if x.strip()], {x.strip() for x in lines[i + 1:j] if x.strip()}


def env_ok(orig_text, repro_text, allowed_added=ALLOWED_ADDED):
    ho, po = _env_parts(orig_text)
    hr, pr = _env_parts(repro_text)
    added, removed = sorted(pr - po), sorted(po - pr)
    ok = ho == hr and not removed and set(added) <= set(allowed_added)
    return ok, {"header_equal": ho == hr, "added": added, "removed": removed}


def inventory(base):
    base = Path(base)
    out = [f"configs/{n}" for n in GEN_CONFIGS if (base / "configs" / n).is_file()]
    for pat in ("data/processed/*", "data/processed_unsw/*", "data/scores/*/*", "data/scores_unsw/*/*", "results/*"):
        out += [p.relative_to(base).as_posix() for p in base.glob(pat)
                if p.is_file() and not (p.name in PLACEHOLDERS and p.stat().st_size == 0)]
    out += [p.relative_to(base).as_posix() for p in base.glob("checkpoints/*.json") if p.is_file() and "failed" not in p.name and not p.name.startswith("step7_")]
    if (base / "runs/environment.txt").is_file():
        out.append("runs/environment.txt")
    return sorted(out)


def cmp_csv(pa, pb, rtol=RTOL):
    A, B = pd.read_csv(pa), pd.read_csv(pb)
    if list(A.columns) != list(B.columns) or A.shape != B.shape:
        return [f"columns/shape {list(A.columns)[:5]}/{A.shape} vs {list(B.columns)[:5]}/{B.shape}"], 0
    diffs, nt = [], 0
    for c in A.columns:
        x, y = A[c], B[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y) and not (
                pd.api.types.is_bool_dtype(x) or pd.api.types.is_bool_dtype(y)):
            a, b = x.to_numpy(np.float64), y.to_numpy(np.float64)
            both_nan = np.isnan(a) & np.isnan(b)
            eq = (a == b) | both_nan
            with np.errstate(invalid="ignore"):
                close = np.abs(a - b) <= rtol * np.maximum(np.abs(a), np.abs(b))
            bad = ~eq & ~close
            nt += int((~eq & close).sum())
            if bad.any():
                diffs.append(f"{c}: {int(bad.sum())} cells differ")
        else:
            bad = x.fillna("<NA>").astype(str).to_numpy() != y.fillna("<NA>").astype(str).to_numpy()
            if bad.any():
                diffs.append(f"{c}: {int(bad.sum())} cells differ")
    return diffs, nt


def compare_file(rel, orig, repro, norm):
    po, pr = Path(orig) / rel, Path(repro) / rel
    if not pr.is_file():
        return {"status": "missing", "n_tol": 0, "diffs": ["missing in repro"]}
    allow = rel.startswith("data/scores")
    name = po.name
    if name.endswith(".npy"):
        s = cmp_arrays(np.load(po, allow_pickle=False), np.load(pr, allow_pickle=False), allow)
        return {"status": s.split(":")[0], "n_tol": int(s == "tol"), "diffs": [] if s in ("exact", "tol") else [s]}
    if name.endswith(".npz"):
        A, B = np.load(po, allow_pickle=False), np.load(pr, allow_pickle=False)
        if sorted(A.files) != sorted(B.files):
            return {"status": "diff", "n_tol": 0, "diffs": [f"keys {sorted(A.files)} vs {sorted(B.files)}"]}
        res = {k: cmp_arrays(A[k], B[k], allow) for k in A.files}
        bad = [f"{k}: {v}" for k, v in res.items() if v not in ("exact", "tol")]
        nt = sum(v == "tol" for v in res.values())
        return {"status": "diff" if bad else ("tol" if nt else "exact"), "n_tol": nt, "diffs": bad[:5]}
    if name.endswith(".json"):
        a, b = json.loads(po.read_text()), json.loads(pr.read_text())
        if rel.startswith("data/processed_unsw/") and name.endswith("_meta.json"):
            a, b = meta_core(a), meta_core(b)
        declared = []
        if rel in DECLARED_EXTRA_KEYS and isinstance(a, dict) and isinstance(b, dict):
            spec = DECLARED_EXTRA_KEYS[rel]
            if all(k not in a and k in b and type(b[k]) is type(v) and b[k] == v for k, v in spec.items()):
                b = {k: v for k, v in b.items() if k not in spec}
                declared = sorted(spec)
        d, nt = cmp_obj(a, b, norm=norm)
        st = "diff" if d else ("declared_keys" if declared else ("tol" if nt else "exact"))
        out = {"status": st, "n_tol": nt, "diffs": d[:5]}
        if declared and not d:
            out["declared_extra_keys"] = declared
        return out
    if name.endswith(".csv") or name.endswith(".csv.gz"):
        d, nt = cmp_csv(po, pr)
        return {"status": "diff" if d else ("tol" if nt else "exact"), "n_tol": nt, "diffs": d[:5]}
    if rel == "runs/environment.txt":
        ok, info = env_ok(po.read_text(), pr.read_text())
        return {"status": "exact" if ok else "diff", "n_tol": 0, "diffs": [] if ok else [str(info)], "env": info}
    same = po.read_bytes() == pr.read_bytes()
    return {"status": "exact" if same else "diff", "n_tol": 0, "diffs": [] if same else ["bytes differ"]}
