"""Step 7 unit tests (step7_plan.md §§1-4). Written before src/step7_lib.py and src/step7_repro.py.

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/tests/test_s7.py   (exit 0 = all pass)
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY / "src"))
FAILS = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        FAILS.append(name)


try:
    import step7_lib as L
except ImportError as e:
    print(f"FAIL import step7_lib ({e})")
    sys.exit(1)

norm = L.make_norm("2026-12_x_s7repro", "2026-12_x")
check("norm: repro folder name replaced", norm("/a/2026-12_x_s7repro/b") == "/a/2026-12_x/b" and norm("other") == "other")

# numbers
check("num_close: exact", L.num_close(1.5, 1.5) == "exact" and L.num_close(float("nan"), float("nan")) == "exact")
check("num_close: within 1e-6 relative", L.num_close(1.0, 1.0 + 5e-7) == "tol")
check("num_close: outside tolerance", L.num_close(1.0, 1.0 + 2e-6) is None and L.num_close(0.0, 1e-9) is None)

# JSON objects
a = {"x": 1.0, "seconds": 3.0, "log": {"seconds": 9, "epochs": 5, "p": "/s/2026-12_x/f"}, "l": [1, 2, True]}
b = {"x": 1.0, "seconds": 7.0, "log": {"seconds": 1, "epochs": 5, "p": "/s/2026-12_x_s7repro/f"}, "l": [1, 2, True]}
d, nt = L.cmp_obj(a, b, norm=norm)
check("cmp_obj: volatile keys ignored at any depth; paths normalised", d == [] and nt == 0)
d, _ = L.cmp_obj({"x": 1, "y": 2}, {"x": 1}, norm=norm)
check("cmp_obj: missing key is a difference", len(d) == 1 and "y" in d[0])
d, _ = L.cmp_obj({"e": 5}, {"e": 6}, norm=norm)
check("cmp_obj: different number is a difference", len(d) == 1)
d, nt = L.cmp_obj({"e": 1.0}, {"e": 1.0 + 1e-7}, norm=norm)
check("cmp_obj: tolerance match counted", d == [] and nt == 1)
d, _ = L.cmp_obj({"b": True}, {"b": 1}, norm=norm)
check("cmp_obj: bool is not a number", len(d) == 1)
d, _ = L.cmp_obj([1, 2], [1, 2, 3], norm=norm)
check("cmp_obj: list length", len(d) == 1)

# arrays
A = np.array([1.0, np.nan, 3.0])
check("cmp_arrays: exact with NaN", L.cmp_arrays(A, A.copy(), allow_tol=False) == "exact")
check("cmp_arrays: tolerance only where allowed", L.cmp_arrays(A, A * (1 + 5e-7), allow_tol=True) == "tol"
      and L.cmp_arrays(A, A * (1 + 5e-7), allow_tol=False).startswith("diff"))
check("cmp_arrays: shape and dtype", L.cmp_arrays(A, A[:2], allow_tol=True).startswith("diff")
      and L.cmp_arrays(A, A.astype(np.float32), allow_tol=True).startswith("diff"))

# UNSW meta core keys
m_old = {"pcap": "p", "idx": 3, "rows": 10, "seconds": 5, "sha256_f32": "h", "t_first": 1.0}
m_new = {"pcap": "p", "idx": 3, "rows": 10, "seconds": 9, "sha256_f32": "h", "t_first": 1.0, "excluded_frames": 0,
         "episodes": [], "episodes_sha256": "z", "extract_script_sha256": "q", "truncated_tail": False}
check("meta_core: bookkeeping keys ignored, excluded_frames defaults to 0", L.meta_core(m_old) == L.meta_core(m_new))
check("meta_core: a core difference is kept", L.meta_core({**m_old, "rows": 11}) != L.meta_core(m_new))

# environment
hdr = "python 3.12\nplatform L\ntorch 2\ncuda_available True\ncuda 12\ngpu G\n---- pip freeze ----\n"
e_orig = hdr + "a==1\nb==2\n\n---- nvidia-smi ----\nX 10 MiB\n"
e_rep = hdr + "a==1\nb==2\ndpkt==1.9.8\n\n---- nvidia-smi ----\nY 99 MiB\n"
check("env_ok: allowed added package only; nvidia-smi ignored", L.env_ok(e_orig, e_rep)[0])
check("env_ok: other package change fails", not L.env_ok(e_orig, e_rep.replace("b==2", "b==3"))[0])
check("env_ok: header change fails", not L.env_ok(e_orig, e_rep.replace("torch 2", "torch 3"))[0])

with tempfile.TemporaryDirectory() as t:
    t = Path(t)
    o, r = t / "2026-12_x", t / "2026-12_x_s7repro"
    for base in (o, r):
        for rel in ("configs/s1_partitions.json", "configs/amendment_01.json", "data/processed/dev1_benign.npy",
                    "data/processed_unsw/dev0_meta.json", "data/processed_unsw/_superseded_a04/dev0_meta.json",
                    "data/scores/F100/a.npz", "results/r.json", "results/_superseded/old.json",
                    "checkpoints/step4_check.json", "checkpoints/step4b_check_run1_failed.json",
                    "checkpoints/step5_review.md", "checkpoints/step7_repro.json", "runs/environment.txt", "runs/other.log"):
            (base / rel).parent.mkdir(parents=True, exist_ok=True)
            (base / rel).write_text("{}")
    inv = L.inventory(o)
    check("inventory: outputs only (generated configs, data, results, checkpoint JSONs except step7_*, environment)",
          inv == ["checkpoints/step4_check.json", "configs/s1_partitions.json", "data/processed/dev1_benign.npy",
                  "data/processed_unsw/dev0_meta.json", "data/scores/F100/a.npz", "results/r.json", "runs/environment.txt"])
    # csv compare
    pd.DataFrame({"a": [1.0, 2.0], "s": ["x", "y"]}).to_csv(o / "t.csv.gz", index=False)
    pd.DataFrame({"a": [1.0, 2.0 + 1e-7], "s": ["x", "y"]}).to_csv(r / "t.csv.gz", index=False)
    d, nt = L.cmp_csv(o / "t.csv.gz", r / "t.csv.gz")
    check("cmp_csv: numeric tolerance counted, strings equal", d == [] and nt == 1)
    pd.DataFrame({"a": [1.0, 2.0], "s": ["x", "z"]}).to_csv(r / "t2.csv", index=False)
    pd.DataFrame({"a": [1.0, 2.0], "s": ["x", "y"]}).to_csv(o / "t2.csv", index=False)
    d, _ = L.cmp_csv(o / "t2.csv", r / "t2.csv")
    check("cmp_csv: string difference found", len(d) == 1)
    # file-level compare dispatch
    np.savez(o / "s.npz", x=np.arange(3.0))
    np.savez(r / "s.npz", x=np.arange(3.0))
    (o / "data/processed_unsw/dev0_meta.json").write_text(json.dumps(m_old))
    (r / "data/processed_unsw/dev0_meta.json").write_text(json.dumps(m_new))
    check("compare_file: npz exact", L.compare_file("s.npz", o, r, norm)["status"] == "exact")
    check("compare_file: UNSW meta via core keys", L.compare_file("data/processed_unsw/dev0_meta.json", o, r, norm)["status"] == "exact")
    (r / "results/r.json").write_text(json.dumps({"k": 2}))
    check("compare_file: JSON difference reported", L.compare_file("results/r.json", o, r, norm)["status"] == "diff")
    # deviation S7-01 (2026-12-15): empty .gitkeep placeholders are not outputs; one declared key exception
    (o / "results/.gitkeep").write_text("")
    (o / "data/processed/.gitkeep").write_text("")
    (o / "data/processed_unsw/.gitkeep").write_text("x")
    inv2 = L.inventory(o)
    check("inventory: empty .gitkeep excluded, non-empty .gitkeep kept",
          "results/.gitkeep" not in inv2 and "data/processed/.gitkeep" not in inv2 and "data/processed_unsw/.gitkeep" in inv2)
    A3 = "results/step3b_audit.json"
    base3 = {"x": 1.5, "seconds": 5}
    (o / A3).write_text(json.dumps(base3))
    (r / A3).write_text(json.dumps({"x": 1.5, "seconds": 7, "feature_set": "F115", "clean": False}))
    check("declared keys: step3b_audit extra feature_set=F115, clean=false -> declared_keys",
          L.compare_file(A3, o, r, norm)["status"] == "declared_keys")
    (r / A3).write_text(json.dumps({"x": 1.5, "seconds": 7, "feature_set": "F100", "clean": False}))
    check("declared keys: wrong declared value -> diff", L.compare_file(A3, o, r, norm)["status"] == "diff")
    (r / A3).write_text(json.dumps({"x": 1.6, "seconds": 7, "feature_set": "F115", "clean": False}))
    check("declared keys: other key differs -> diff", L.compare_file(A3, o, r, norm)["status"] == "diff")
    (o / A3).write_text(json.dumps({**base3, "feature_set": "F115", "clean": False}))
    (r / A3).write_text(json.dumps({"x": 1.5, "seconds": 7, "feature_set": "F115", "clean": False}))
    check("declared keys: present in both and equal -> exact", L.compare_file(A3, o, r, norm)["status"] == "exact")
    (o / "results/other.json").write_text(json.dumps(base3))
    (r / "results/other.json").write_text(json.dumps({"x": 1.5, "feature_set": "F115", "clean": False}))
    check("declared keys: only for results/step3b_audit.json", L.compare_file("results/other.json", o, r, norm)["status"] == "diff")
    check("EQUAL_STATUSES = exact, tol, declared_keys", getattr(L, "EQUAL_STATUSES", None) == ("exact", "tol", "declared_keys"))

try:
    import step7_repro as R
    st = R.stages(Path("/x/2026-12_nbaiot_calibration_s7repro"), {i: Path(f"/p/{i}.pcap") for i in range(25)})
    ids = [s["id"] for s in st]
    check("stages: all plan stages present once", len(ids) == len(set(ids)) and {"N01", "N09", "N14", "N15", "N20", "U01", "U03", "U06",
                                                                                   "S01", "F07"} <= set(ids))
    byid = {s["id"]: s for s in st}
    check("stages: dependencies point backwards (a DAG in list order)",
          all(all(ids.index(d) < ids.index(s["id"]) for d in s["deps"]) for s in st))
    check("stages: seeds after N14; final after N20, U06 and S01; U06 after U05 and N16 (GPU cap)",
          "N14" in byid["S01"]["deps"] and {"N20", "U06", "S01"} <= set(byid["F01"]["deps"]) and {"U05", "N16"} <= set(byid["U06"]["deps"]))
    check("stages: parallel workers (8 S4, 9 UNSW, 3 seeds, 25 extractions)",
          len(byid["N15"]["cmds"]) == 8 and len(byid["U06"]["cmds"]) == 9 and len(byid["S01"]["cmds"]) == 3 and len(byid["U03"]["cmds"]) == 25)
    check("stages: every command uses python -I and an absolute script path in the repro src",
          all(c[1] == "-I" and c[2].startswith("/x/2026-12_nbaiot_calibration_s7repro/src/") for s in st for c in s["cmds"] if c[0] != "__partitions_v2__"))
    check("stages: extraction passes --episodes and --max-rows 200000",
          all("--episodes" in c and c[c.index("--max-rows") + 1] == "200000" for c in byid["U03"]["cmds"]))
    check("stages: only step6_check has declared exceptions",
          {s["id"] for s in st if s.get("allowed_fail")} == {"F07"}
          and set(byid["F07"]["allowed_fail"]) == {"S4b_outputs_pinned_unchanged", "preexisting_outputs_unchanged"})
    check("copy list: inputs only, no outputs", set(R.INPUT_DIRS) == {"src", "tests", "amendments"}
          and not any(x in R.INPUT_FILES for x in ("configs/s1_partitions_v2.json", "configs/benign_drop_rows.json",
                                                    "configs/unsw_episodes.json", "configs/unsw_drop_rows.json", "configs/s1_partitions.json"))
          and {"configs/frozen_hashes.json", "configs/s4b_outputs_sha256.json", "configs/s6_preexisting_sha256.json", "step7_plan.md"} <= set(R.INPUT_FILES))
except ImportError as e:
    check(f"import step7_repro ({e})", False)

# clean-folder fixes (S7 attempt 1, 2026-12-15): common.py must import without a cache manifest; prepare makes output dirs
import shutil
import subprocess
with tempfile.TemporaryDirectory() as t:
    (Path(t) / "st" / "src").mkdir(parents=True)
    shutil.copy2(STUDY / "src" / "common.py", Path(t) / "st" / "src" / "common.py")
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import common\n"
            "try:\n    common.FEATURE_SETS\n    print('NOERR')\nexcept FileNotFoundError:\n    print('LAZY')")
    r = subprocess.run([sys.executable, "-I", "-c", code, str(Path(t) / "st" / "src")], capture_output=True, text=True, cwd="/tmp")
    check("common imports without a manifest; feature sets load lazily on first use", r.stdout.strip() == "LAZY")
import common as C
man = json.loads((STUDY / "data/processed/manifest.json").read_text())["features"]
jit = [i for i, f in enumerate(man) if f.startswith("HH_jit_")]
check("common: FEATURES, JIT_COLS, FEATURE_SETS unchanged when the manifest exists",
      C.FEATURES == man and C.JIT_COLS == jit and C.FEATURE_SETS == {"F115": list(range(len(man))),
                                                                     "F100": [i for i in range(len(man)) if i not in jit]}
      and len(C.FEATURE_SETS["F100"]) == 100)
from common import FEATURE_SETS as FS_IMPORTED  # noqa: E402
check("common: 'from common import FEATURE_SETS' still works", FS_IMPORTED == C.FEATURE_SETS)
try:
    import step7_repro as R2
    check("prepare: empty standard output folders are created", set(R2.OUTPUT_DIRS) == {
        "data/processed", "data/processed_unsw", "data/scores", "data/scores_unsw", "results", "checkpoints", "runs"})
except (ImportError, AttributeError) as e:
    check(f"prepare output dirs ({e})", False)
# deviation S7-01: compare() treats declared_keys as equal for PASS and for the pinned-hash exceptions
import inspect  # noqa: E402
try:
    src_cmp = inspect.getsource(R2.compare)
    check("compare: equality decided by L.EQUAL_STATUSES (diffs and exceptions)",
          src_cmp.count("L.EQUAL_STATUSES") >= 2 and '("exact", "tol")' not in src_cmp)
except (NameError, AttributeError) as e:
    check(f"compare source ({e})", False)

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
sys.exit(1 if FAILS else 0)
