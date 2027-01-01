"""Step 7: full rerun from raw data in a clean sibling folder, then a file-by-file comparison (step7_plan.md, frozen).

  prepare : create 04_studies/<study>_s7repro/, copy the inputs only (§1), run the environment entry test
  run     : run every stage of §2 in the repro folder (resumable; markers in <repro>/runs/step7_stages/)
  compare : compare every original output with the repro (§4); write checkpoints/step7_repro.json here (exit 1 = fail)

Run (from cwd /tmp): .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/src/step7_repro.py prepare|run|compare
Tested by tests/test_s7.py (written first).
"""
import hashlib
import json
import shutil
import subprocess
import sys
import threading
import time
from multiprocessing import Pool
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
REPRO = STUDY.parent / (STUDY.name + "_s7repro")
PY = sys.executable
RAW_NBAIOT = ROOT / "02_datasets" / "downloads" / "nbaiot" / "extracted"
PCAPS = ROOT / "02_datasets" / "downloads" / "unsw_iotraffic" / "extracted" / "pcaps"
INPUT_DIRS = ["src", "tests", "amendments"]
INPUT_FILES = ["protocol.md", "step1_protocol_review.md", "step3b_plan.md", "step5_plan.md", "step7_plan.md", "README.md",
               "configs/amendment_01.json", "configs/amendment_02.json", "configs/amendment_04.json", "configs/amendment_05.json",
               "configs/amendment_06.json", "configs/frozen_hashes.json", "configs/s4b_outputs_sha256.json",
               "configs/s6_preexisting_sha256.json"]
DECLARED = ["S4b_outputs_pinned_unchanged", "preexisting_outputs_unchanged"]
OUTPUT_DIRS = ["data/processed", "data/processed_unsw", "data/scores", "data/scores_unsw", "results", "checkpoints", "runs"]


def now():
    return time.strftime("%F %T")


def stages(R, pcap_map, max_rows=200000):
    """The stage graph of step7_plan.md §2, in an order where every dependency comes first."""
    R = Path(R)

    def py(script, *args):
        return [PY, "-I", str(R / "src" / script), *map(str, args)]

    st = []

    def add(i, deps, cmds, **kw):
        st.append({"id": i, "deps": deps, "cmds": cmds, **kw})

    seq = [("N01", "step1_feasibility.py", (RAW_NBAIOT, R)), ("N02", "step2_cache.py", ()), ("N03", "step2_check.py", ()),
           ("N04", "step3_baseline.py", ()), ("N05", "step3_check.py", ()), ("N06", "step3b_audit.py", ()),
           ("N07", "step3b_convergence.py", ()), ("N08", "step3b_fix_rows.py", ())]
    prev = []
    for i, s, a in seq:
        add(i, prev, [py(s, *a)])
        prev = [i]
    add("N09", ["N08"], [["__partitions_v2__"]])
    prev = ["N09"]
    for i, s, a in [("N10", "step3b_audit.py", ("F100",)), ("N11", "step3b_audit.py", ("F115",)),
                    ("N12", "step3b_convergence.py", ("F100",)), ("N13", "step3b_c2_diag.py", ()), ("N14", "step3b_audit_check.py", ())]:
        add(i, prev, [py(s, *a)])
        prev = [i]
    add("N15", ["N14"], [py("step4_models.py", k, 8) for k in range(8)])
    add("N16", ["N15"], [py("step4_check.py")])
    add("U01", [], [py("s4b_nbaiot_invariants.py")])
    add("U02", ["U01"], [py("s4b_episodes.py")])
    add("U03", ["U02"], [py("s4b_extract_unsw.py", pcap_map[i], i, R / "data" / "processed_unsw", "--max-rows", max_rows,
                            "--episodes", R / "configs" / "unsw_episodes.json") for i in sorted(pcap_map)], extract=True)
    add("U04", ["U03", "N02"], [py("s4b_audit_unsw.py")])
    add("U05", ["U04"], [py("step4b_check.py")])
    add("U06", ["U05", "N16"], [py("s6_unsw_models.py", k, 9) for k in range(9)])
    prev = ["N16"]
    for i, s in [("N17", "step5_sweep.py"), ("N18", "step5_decision.py"), ("N19", "step5_check.py"), ("N20", "step5_independent.py")]:
        add(i, prev, [py(s)])
        prev = [i]
    add("S01", ["N14"], [py("s6_seed_models.py", k, 3) for k in range(3)])
    prev = ["N20", "U06", "S01"]
    for i, s in [("F01", "s6_gotham.py"), ("F02", "s6_unsw_sweep.py"), ("F03", "s6_unsw_decision.py"),
                 ("F04", "s6_unsw_independent.py"), ("F05", "s6_nbaiot.py"), ("F06", "s6_posthoc.py")]:
        add(i, prev, [py(s)])
        prev = [i]
    add("F07", ["F06"], [py("step6_check.py")], allowed_fail=list(DECLARED))
    return st


def env_text():
    import platform
    env = [f"python {sys.version}", f"platform {platform.platform()}"]
    import torch
    env += [f"torch {torch.__version__}", f"cuda_available {torch.cuda.is_available()}", f"cuda {torch.version.cuda}",
            f"gpu {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}"]
    env += ["---- pip freeze ----", subprocess.run([PY, "-m", "pip", "freeze"], capture_output=True, text=True).stdout,
            "---- nvidia-smi ----", ""]
    return "\n".join(env)


def prepare():
    import step7_lib as L
    if REPRO.exists():
        raise SystemExit(f"refusing: {REPRO} exists (S7 needs a clean output folder)")
    ok, info = L.env_ok((STUDY / "runs" / "environment.txt").read_text(), env_text())
    if not ok:
        raise SystemExit(f"environment entry test failed: {info}")
    for d in INPUT_DIRS:
        shutil.copytree(STUDY / d, REPRO / d, ignore=shutil.ignore_patterns("__pycache__"))
    for f in INPUT_FILES:
        (REPRO / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(STUDY / f, REPRO / f)
    for d in OUTPUT_DIRS:  # empty output folders, as in the original layout (S7 attempt-1 fix)
        (REPRO / d).mkdir(parents=True, exist_ok=True)
    (REPRO / "runs" / "step7_stages").mkdir(parents=True)
    rec = {"prepared": now(), "repro": str(REPRO), "environment_entry": info, "inputs": INPUT_DIRS + INPUT_FILES}
    (REPRO / "runs" / "step7_prepare.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec["environment_entry"]))


PARTITIONS_V2 = ("import json, sys; sys.path.insert(0, sys.argv[1]); import audit_lib as A; from common import DEVICES; "
                 "open(sys.argv[2], 'w').write(json.dumps({str(d): A.distinct_partitions(d) for d in DEVICES}, indent=1))")


def _expand(cmd):
    if cmd == ["__partitions_v2__"]:
        return [PY, "-I", "-c", PARTITIONS_V2, str(REPRO / "src"), str(REPRO / "configs" / "s1_partitions_v2.json")]
    return cmd


def _truth(v):
    """Rule value as a bool. step6_check.json stores some values as the strings "True"/"False" (bool("False") is True)."""
    if isinstance(v, str):
        if v in ("True", "False"):
            return v == "True"
        raise ValueError(f"unexpected rule value {v!r}")
    return bool(v)


def _failed_rules(check_json):  # fixed at Step 9 (deviation S9-01): strings parsed explicitly
    d = json.loads(Path(check_json).read_text())
    return sorted(k for k, v in d["must"].items() if not (all(_truth(x) for x in v.values()) if isinstance(v, dict) else _truth(v)))


def run_stage(s, log):
    mk = REPRO / "runs" / "step7_stages" / f"{s['id']}.json"
    if mk.exists() and json.loads(mk.read_text())["status"].startswith("ok"):
        return json.loads(mk.read_text())["status"]
    t0, procs = now(), []
    for j, c in enumerate(s["cmds"]):
        if s.get("extract") and (REPRO / "data" / "processed_unsw" / f"dev{c[4]}_meta.json").exists():
            continue
        out = open(REPRO / "runs" / f"step7_{s['id']}" f"{'_' + str(j) if len(s['cmds']) > 1 else ''}.log", "a")
        procs.append(subprocess.Popen(_expand(c), stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd="/tmp"))
    rcs = [p.wait() for p in procs]
    status, note = ("ok" if all(r == 0 for r in rcs) else "failed"), None
    if status == "failed" and s.get("allowed_fail"):
        failed = _failed_rules(REPRO / "checkpoints" / "step6_check.json")
        if set(failed) <= set(s["allowed_fail"]):
            status, note = "ok_declared_exceptions", failed
    rec = {"id": s["id"], "status": status, "start": t0, "end": now(), "rcs": rcs, "declared_exceptions": note}
    mk.write_text(json.dumps(rec, indent=1))
    log(f"{rec['end']} {s['id']} {status} rcs={rcs}")
    return status


def gpu_sampler(stop):
    with open(REPRO / "runs" / "step7_gpu.csv", "a") as f:
        while not stop.is_set():
            r = subprocess.run(["nvidia-smi", "--query-gpu=timestamp,memory.used,utilization.gpu", "--format=csv,noheader"],
                               capture_output=True, text=True)
            f.write(r.stdout)
            f.flush()
            stop.wait(60)


def run():
    sys.path.insert(0, str(REPRO / "src"))
    import s4b_launch_unsw as LA
    cfg = json.loads((REPRO / "configs" / "amendment_02.json").read_text())
    st = stages(REPRO, LA.map_devices(cfg["devices"], PCAPS), cfg["max_rows_per_device"])
    lock = threading.Lock()

    def log(msg):
        with lock, open(REPRO / "runs" / "step7_run.log", "a") as f:
            f.write(msg + "\n")
    log(f"{now()} run start ({len(st)} stages)")
    stop = threading.Event()
    threading.Thread(target=gpu_sampler, args=(stop,), daemon=True).start()
    status, threads = {}, {}

    def worker(s):
        status[s["id"]] = run_stage(s, log)

    while True:
        for s in st:
            i = s["id"]
            if i in status or i in threads:
                continue
            if any(status.get(d, "").startswith("failed") or status.get(d) == "blocked" for d in s["deps"]):
                status[i] = "blocked"
                log(f"{now()} {i} blocked")
            elif all(status.get(d, "").startswith("ok") for d in s["deps"]):
                threads[i] = threading.Thread(target=worker, args=(s,))
                log(f"{now()} {i} start")
                threads[i].start()
        if len(status) == len(st):
            break
        time.sleep(5)
    stop.set()
    summ = {"end": now(), "status": status, "all_ok": all(v.startswith("ok") for v in status.values())}
    (REPRO / "runs" / "step7_run_summary.json").write_text(json.dumps(summ, indent=1))
    log(f"{now()} run end all_ok={summ['all_ok']}")
    return 0 if summ["all_ok"] else 1


def _cmp(rel):
    import step7_lib as L
    return rel, L.compare_file(rel, STUDY, REPRO, L.make_norm(REPRO.name, STUDY.name))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def compare():
    import step7_lib as L
    t0 = now()
    inv_o, inv_r = L.inventory(STUDY), L.inventory(REPRO)
    missing, extra = sorted(set(inv_o) - set(inv_r)), sorted(set(inv_r) - set(inv_o))
    common = [r for r in inv_o if r in set(inv_r)]
    with Pool(16) as pool:
        res = dict(pool.imap_unordered(_cmp, common, chunksize=4))
    # declared step6_check exceptions: compare the repro check without those rules (plan §3)
    s6 = "checkpoints/step6_check.json"
    if s6 in res and res[s6]["status"] == "diff":
        a, b = json.loads((STUDY / s6).read_text()), json.loads((REPRO / s6).read_text())
        for x in (a, b):
            x.pop("passed", None)
            x.pop("changed_preexisting", None)
            for k in DECLARED:
                x["must"].pop(k, None)
        d, nt = L.cmp_obj(a, b, norm=L.make_norm(REPRO.name, STUDY.name))
        res[s6] = {"status": "diff" if d else ("tol" if nt else "exact"), "n_tol": nt, "diffs": d[:5],
                   "note": "compared without the declared exception rules, passed and changed_preexisting (plan §3)"}
    # every file behind a declared exception must be equal under §4
    pins = {**json.loads((STUDY / "configs/s4b_outputs_sha256.json").read_text())["sha256"],
            **json.loads((STUDY / "configs/s6_preexisting_sha256.json").read_text())["sha256"]}
    hash_diff = sorted(f for f in pins if not f.startswith("..") and sha(REPRO / f) != pins[f])
    exceptions_ok = all(res.get(f, {}).get("status") in L.EQUAL_STATUSES for f in hash_diff)
    stages_rec = {p.stem: json.loads(p.read_text()) for p in sorted((REPRO / "runs" / "step7_stages").glob("*.json"))}
    n_stages = len(stages(REPRO, {i: Path("x") for i in range(25)}))
    stages_ok = len(stages_rec) == n_stages and all(v["status"].startswith("ok") for v in stages_rec.values())
    dec = {}
    for f in ("results/decision.json", "results/decision_unsw.json"):
        a, b = json.loads((STUDY / f).read_text()), json.loads((REPRO / f).read_text())
        lab = "verdict" if "verdict" in a else "decision"
        dd = max(abs(a["D_d"][k] - b["D_d"][k]) for k in a["D_d"])
        dec[f] = {"label_orig": a[lab], "label_repro": b.get(lab), "max_abs_diff_D": dd, "ok": a[lab] == b.get(lab) and dd <= 1e-12}
    counts = {}
    for r in res.values():
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    gpu = [ln.split(",") for ln in (REPRO / "runs" / "step7_gpu.csv").read_text().splitlines() if ln.strip()]
    gpu_peak = max((int(x[1].split()[0]) for x in gpu), default=None)
    diffs = {k: v for k, v in res.items() if v["status"] not in L.EQUAL_STATUSES}
    passed = stages_ok and not missing and not diffs and exceptions_ok and all(v["ok"] for v in dec.values())
    out = {"step": "S7", "passed": passed, "started": t0, "finished": now(), "repro": str(REPRO),
           "stages_ok": stages_ok, "stages": {k: v["status"] for k, v in stages_rec.items()},
           "declared_exceptions": {k: v["declared_exceptions"] for k, v in stages_rec.items() if v.get("declared_exceptions")},
           "files_compared": len(res), "status_counts": counts, "missing": missing, "extra_in_repro": extra,
           "differences": diffs, "tolerance_matches": {k: v["n_tol"] for k, v in res.items() if v["status"] == "tol"},
           "declared_key_matches": {k: v.get("declared_extra_keys") for k, v in res.items() if v["status"] == "declared_keys"},
           "deviations": ["amendments/deviation_s7_01_2026-12-15.md"],
           "pinned_hash_differs": hash_diff, "pinned_hash_differs_all_equal_under_rules": exceptions_ok,
           "decisions": dec, "gpu_peak_mib": gpu_peak, "gpu_samples": len(gpu),
           "environment": res.get("runs/environment.txt", {}).get("env")}
    (STUDY / "checkpoints" / "step7_repro.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: out[k] for k in ("passed", "stages_ok", "files_compared", "status_counts", "missing", "gpu_peak_mib")}))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "prepare":
        prepare()
    elif cmd == "run":
        sys.exit(run())
    elif cmd == "compare":
        sys.exit(compare())
    else:
        raise SystemExit(__doc__)
