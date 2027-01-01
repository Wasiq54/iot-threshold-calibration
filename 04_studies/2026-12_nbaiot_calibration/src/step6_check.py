"""Step 6 end check (amendment 03 §6, amendment 02). Rules fixed before any Step 6 run. Writes checkpoints/step6_check.json.

Checks: frozen S6 files and unit tests; Step 4/5 outputs and the Gotham pilot inputs unchanged; seed retrains (all 196,
finite, same training rows as their Step 4 twins = identical scaler, seed applied, and the R3 code path reproduces a Step 4
model exactly at seed 7); UNSW models (all 746 incl. F90 of amendment 04, finite, roles, scaler recomputed for 3 models); UNSW draws complete;
UNSW decision + independent re-implementation; N-BaIoT analyses (replay check, seeds, capped folds, labels); Gotham.

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/src/step6_check.py [--skip-determinism]   (exit 0 = passed)
"""
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s6_seed_models as SM  # noqa: E402
import s6_unsw_models as UM  # noqa: E402
import step4_models as S4  # noqa: E402
import unsw_common as U  # noqa: E402
from ae import Scaler, split_blocks  # noqa: E402
from common import RESULTS, STUDY  # noqa: E402

S6_FILES = ["src/unsw_common.py", "src/s6_unsw_models.py", "src/s6_seed_models.py", "src/s6_unsw_sweep.py",
            "src/s6_unsw_decision.py", "src/s6_unsw_independent.py", "src/s6_nbaiot.py", "src/s6_gotham.py",
            "src/step6_check.py", "tests/test_s6.py", "amendments/amendment_03_2026-12-15.md",
            "configs/s6_preexisting_sha256.json", "configs/amendment_04.json", "configs/amendment_05.json",
            "configs/amendment_06.json", "amendments/amendment_06_2026-12-15.md", "configs/s4b_outputs_sha256.json"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


PINNED_LISTED = ["configs/unsw_drop_rows.json", "configs/unsw_episodes.json", "results/s4b_unsw_audit.json",
                 "results/s4b_traffic_scan.json", "checkpoints/step4b_check.json"]


def pinned_expected(base):
    """Amendment 05 §5 / 06 §4: every top-level file in data/processed_unsw/ plus the listed S4b outputs."""
    top = sorted(f"data/processed_unsw/{q.name}" for q in (base / "data" / "processed_unsw").iterdir() if q.is_file())
    return top + PINNED_LISTED


def manifest_complete(man, base):
    return bool(man) and set(man) == set(pinned_expected(base))


def verify_manifest(man, base):
    """Amendment 05 §5: each pinned file exists and has its recorded sha256."""
    return {k: (base / k).exists() and sha(base / k) == v for k, v in man.items()}


def main(skip_det=False):
    must, info = {}, {}
    frozen = json.loads((STUDY / "configs/frozen_hashes.json").read_text())["sha256"]
    must["frozen_s6_files"] = {f: frozen.get(f) == sha(STUDY / f) for f in S6_FILES}
    man = json.loads((STUDY / "configs/s4b_outputs_sha256.json").read_text())["sha256"]
    must["S4b_outputs_pinned_unchanged"] = verify_manifest(man, STUDY)        # amendment 05 §5
    must["S4b_manifest_complete"] = manifest_complete(man, STUDY)             # amendment 06 §4
    must["unit_tests_s6"] = subprocess.run([sys.executable, "-I", str(STUDY / "tests/test_s6.py")], capture_output=True,
                                           cwd="/tmp").returncode == 0
    pre = json.loads((STUDY / "configs/s6_preexisting_sha256.json").read_text())["sha256"]
    changed = [f for f, h in pre.items() if sha((STUDY / f).resolve()) != h]
    must["preexisting_outputs_unchanged"] = not changed
    info["changed_preexisting"] = changed

    # R3 seed retrains
    J = SM.jobs()
    ok, sc_same, differs = [], [], 0
    for j in J:
        p = SM.job_path(j)
        if not (Path(str(p) + ".json").exists() and Path(str(p) + ".npz").exists()):
            ok.append(False)
            continue
        m = json.loads(Path(str(p) + ".json").read_text())
        ok.append(m["finite"] and m["job"]["seed"] == j["seed"] and m["log"]["epochs"] <= j["max_epochs"]
                  and tuple(m["train_devices"]) == tuple(int(c) for c in j["key"][1:]))
        Z, Z0 = np.load(str(p) + ".npz"), np.load(S4.SCORES / "F100" / f"AE_S1_{j['key']}.npz")
        sc_same.append(np.array_equal(Z["scaler_mu"], Z0["scaler_mu"]) and np.array_equal(Z["scaler_sd"], Z0["scaler_sd"]))
        differs += int(not np.array_equal(Z["benign_1"], Z0["benign_1"]))
    must["R3_all_196_done_finite_seeded"] = len(J) == 196 and all(ok)
    must["R3_same_training_rows_as_step4 (identical scaler)"] = len(sc_same) == 196 and all(sc_same)
    must["R3_seed_changes_scores"] = differs == 196
    if not skip_det:
        with tempfile.TemporaryDirectory() as t:
            S4.SCORES = Path(t)
            j = {**J[0], "variant": "det", "seed": 7}
            SM.run(j)
            A, B = np.load(Path(t) / "det" / f"AE_S1_{j['key']}.npz"), np.load(STUDY / "data/scores/F100" / f"AE_S1_{j['key']}.npz")
            must["R3_code_path_reproduces_step4_at_seed7"] = sorted(A.files) == sorted(B.files) and all(
                np.array_equal(A[k], B[k]) for k in A.files)
            S4.SCORES = STUDY / "data" / "scores"

    # UNSW models
    J = UM.jobs()
    n = {fs: {i: len(U.load_unsw_clean(i, fs)) for i in U.UDEV} for fs, _ in U.SENS_FSETS}
    ok = []
    for j in J:
        p = UM.job_path(j)
        if not Path(str(p) + ".json").exists():
            ok.append(False)
            continue
        m = json.loads(Path(str(p) + ".json").read_text())
        ok.append(m["finite"] and m["log"]["epochs"] <= 400 and m["train_devices"] == j["train"]
                  and m["n_rows"] == {f"benign_{i}": n[j["fset"]][i] for i in U.UDEV})
    must["UNSW_all_746_models_done_finite_rows"] = len(J) == 746 and all(ok)   # amendment 04: + 125 F90
    info["UNSW_models_hit_E400"] = sum(json.loads(Path(str(UM.job_path(j)) + ".json").read_text())["log"]["epochs"] >= 400
                                       for j in J if Path(str(UM.job_path(j)) + ".json").exists())
    scal = []
    for j in (J[0], J[len(J) // 2], J[-1]):
        Xtr, _ = split_blocks([U.load_unsw_clean(i, j["fset"]) for i in j["train"]])
        s, Z = Scaler(Xtr), np.load(str(UM.job_path(j)) + ".npz")
        scal.append(np.array_equal(s.mu, Z["scaler_mu"]) and np.array_equal(s.sd, Z["scaler_sd"]))
    must["UNSW_scaler_from_training_rows (3 models)"] = all(scal)
    must["UNSW_roles"] = all(len(T) == 4 and len(C) == 4 and not set(T) & set(C) and d not in T + C
                             for R in (20, 5) for d, r, T, C in U.folds(R))

    # UNSW draws, decision, independent check
    df = pd.read_csv(RESULTS / "s6_unsw_draws.csv.gz")
    e = df[df.eligible & (df.rule == "R1")].groupby(["fset", "d", "arm", "k", "N", "alpha"]).size()
    must["UNSW_draws_complete"] = (len(e) == 3 * 25 * 8 * 4 and (e.loc["F100"] == 500).all() and (e.loc["F65"] == 125).all()
                                   and (e.loc["F90"] == 125).all())
    info["UNSW_ineligible_draws"] = int((~df.eligible).sum())
    dec = json.loads((RESULTS / "decision_unsw.json").read_text())
    must["UNSW_decision_labelled"] = dec.get("decision") in ("replicates", "does_not_replicate", "inconclusive")
    sd_ = dec.get("secondary_descriptive", {})
    must["UNSW_amendment04_sensitivities_reported"] = ("outside_dependence_cluster" in sd_ and sd_["outside_dependence_cluster"]["n"] == 20
                                                       and "A4_vs_C4_F90_R1_N1000_a0.01" in sd_)
    ind = json.loads((STUDY / "checkpoints/step6_unsw_independent.json").read_text())
    must["UNSW_independent_reimplementation_passed"] = bool(ind.get("passed"))
    info["UNSW_decision"] = {k: dec.get(k) for k in ("decision", "n_negative", "p_exact", "median_D", "boot95_CI_median_D")}

    # N-BaIoT analyses
    nb = json.loads((RESULTS / "s6_nbaiot.json").read_text())
    must["NB_replay_reproduces_step5"] = nb["R3_replay_check_seed0"]["max_abs_diff_vs_step5"] <= 1e-12
    must["NB_three_seeds_reported"] = len(nb.get("R3_seeds", {})) == 3
    must["NB_capped_16_folds_excluded"] = nb["capped_exclusion"]["folds_excluded"] == 16 and len(nb["capped_exclusion"]["models"]) == 8
    must["NB_labels"] = "exploratory" in nb["note"] and "nominal" in nb["note"]
    ct = pd.read_csv(RESULTS / "s6_nbaiot_contrasts.csv")
    summ = pd.read_csv(RESULTS / "step5_summary.csv")
    groups = summ[["variant", "model", "scen", "rule", "N", "alpha"]].drop_duplicates()
    have = ct[ct.contrast == "A4-C4"][["variant", "model", "scen", "rule", "N", "alpha"]].drop_duplicates()
    must["NB_every_group_has_A4-C4"] = len(have) == len(groups)
    info["NB_missing_contrasts"] = sorted(set(map(tuple, groups.values.tolist())) - set(map(tuple, have.values.tolist())))

    # Gotham
    g = json.loads((RESULTS / "s6_gotham.json").read_text())
    must["Gotham_inputs_unchanged"] = all(pre["../2026-12_gotham_calibration_pilot/results/" + k] == v for k, v in g["inputs_sha256"].items())
    must["Gotham_headline_k8_and_pilot_decision_reported"] = g["headline_k"] == 8 and g.get("pilot_preregistered_decision") is not None

    def ok_(v):
        return all(ok_(x) for x in v.values()) if isinstance(v, dict) else bool(v)
    res = {"step": "S6", "passed": ok_(must), "must": must, **info}
    (STUDY / "checkpoints/step6_check.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({"passed": res["passed"], "failed": [k for k, v in must.items() if not ok_(v)]}, default=str))
    sys.exit(0 if res["passed"] else 1)


if __name__ == "__main__":
    main("--skip-determinism" in sys.argv)
