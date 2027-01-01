"""Step 6 unit tests (amendments 02 and 03). Written before the code they test. Part 1: UNSW design + model jobs + seed jobs.

Run: .venv/bin/python -I 04_studies/2026-12_nbaiot_calibration/tests/test_s6.py   (exit 0 = all pass)
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY / "src"))
FAILS = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        FAILS.append(name)


try:
    import unsw_common as U
except ImportError as e:
    print("FAIL import unsw_common:", e)
    sys.exit(1)

# --- design (amendment 02 §4) ---
check("25 devices, indices 0..24", U.UDEV == list(range(25)))
P = {d: U.partitions(d) for d in U.UDEV}
check("R = 20 partitions per device", all(len(P[d]) == 20 for d in U.UDEV))
check("roles: 4 train + 4 calib, disjoint, without d, from the 25",
      all(len(p["train"]) == 4 and len(p["calib"]) == 4 and not set(p["train"]) & set(p["calib"])
          and d not in p["train"] + p["calib"] and set(p["train"] + p["calib"]) <= set(U.UDEV) for d in U.UDEV for p in P[d]))
check("partitions distinct within device", all(len({(tuple(p["train"]), tuple(p["calib"])) for p in P[d]}) == 20 for d in U.UDEV))
others0 = [x for x in U.UDEV if x != 0]
c = [int(x) for x in np.random.default_rng((2, 0)).choice(others0, size=8, replace=False)]
check("seed default_rng((2, i_d)): first partition of device 0", P[0][0] == {"train": sorted(c[:4]), "calib": sorted(c[4:])})
check("deterministic", U.partitions(7) == P[7])
check("F65 uses the first 5 partitions", U.partitions(3, 5) == P[3][:5])
F = U.folds()
check("folds: 500 = 25 x 20, tuples (d, r, train, calib)", len(F) == 500 and F[0][:2] == (0, 0) and F[0][2] == tuple(P[0][0]["train"]))
check("model id", U.model_id((0, 4, 13, 22)) == "U00-04-13-22" and U.parse_model_id("U00-04-13-22") == (0, 4, 13, 22))
check("feature sets", len(U.FSETS_U["F100"]) == 100 and len(U.FSETS_U["F65"]) == 65)
# amendment 04: F90 sensitivity and the dependence cluster
check("F90 = F100 without the 10 pcc columns", len(U.FSETS_U.get("F90", [])) == 90 and set(U.FSETS_U["F90"]) <= set(U.FSETS_U["F100"])
      and not any(U._H[j].endswith("_pcc") for j in U.FSETS_U["F90"]))
check("sensitivity feature sets and partitions", getattr(U, "SENS_FSETS", None) == (("F100", 20), ("F65", 5), ("F90", 5)))
A04 = json.loads((STUDY / "configs" / "amendment_04.json").read_text())
check("dependence cluster from amendment 04", [U.UNAME[i] for i in getattr(U, "CLUSTER", [])] == A04["dependence"]["expected_cluster"])

# --- cleaned rows loader on synthetic files ---
with tempfile.TemporaryDirectory() as t:
    t = Path(t)
    X = np.arange(10 * 115, dtype=np.float32).reshape(10, 115)
    np.save(t / "dev3_benign.npy", X)
    (t / "drop.json").write_text(json.dumps({"rows": {"3": [1, 4]}}))
    L = U.load_unsw_clean(3, "F65", data_dir=t, drop_file=t / "drop.json")
    check("loader drops listed rows, keeps order, selects columns",
          L.shape == (8, 65) and np.array_equal(L, X[[0, 2, 3, 5, 6, 7, 8, 9]][:, U.FSETS_U["F65"]]))

# amendment 05 §4: F90 loads also drop rows_F90_extra; other feature sets ignore it
with tempfile.TemporaryDirectory() as t:
    t = Path(t)
    X = np.arange(10 * 115, dtype=np.float32).reshape(10, 115)
    np.save(t / "dev3_benign.npy", X)
    (t / "drop2.json").write_text(json.dumps({"rows": {"3": [1, 4]}, "rows_F90_extra": {"3": [6]}}))
    L90 = U.load_unsw_clean(3, "F90", data_dir=t, drop_file=t / "drop2.json")
    L100 = U.load_unsw_clean(3, "F100", data_dir=t, drop_file=t / "drop2.json")
    check("F90 loader drops union + F90 extra rows; F100 drops the union only",
          L90.shape == (7, 90) and np.array_equal(L90, X[[0, 2, 3, 5, 7, 8, 9]][:, U.FSETS_U["F90"]])
          and np.array_equal(L100, X[[0, 2, 3, 5, 6, 7, 8, 9]][:, U.FSETS_U["F100"]]))

# amendment 05 §5: pinned S4b outputs verified by step6_check
try:
    import step6_check as SC
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        (t / "a.txt").write_text("x")
        (t / "b.bin").write_bytes(b"\x00\x01")
        man = {"a.txt": SC.sha(t / "a.txt"), "b.bin": SC.sha(t / "b.bin")}
        ok1 = SC.verify_manifest(man, t)
        (t / "b.bin").write_bytes(b"\x00\x02")
        ok2 = SC.verify_manifest(man, t)
        (t / "a.txt").unlink()
        ok3 = SC.verify_manifest(man, t)
    check("pinned outputs: manifest verified, change and loss detected", ok1 == {"a.txt": True, "b.bin": True}
          and ok2 == {"a.txt": True, "b.bin": False} and ok3 == {"a.txt": False, "b.bin": False})
    check("step6_check freezes amendments 04, 05, 06 and the S4b manifest", {"configs/amendment_04.json", "configs/amendment_05.json",
          "configs/amendment_06.json", "amendments/amendment_06_2026-12-15.md", "configs/s4b_outputs_sha256.json"} <= set(SC.S6_FILES))
    with tempfile.TemporaryDirectory() as t:                     # amendment 06 §4: manifest completeness
        t = Path(t)
        for f in ["data/processed_unsw/dev0_benign.npy", "data/processed_unsw/dev0_meta.json", "data/processed_unsw/_superseded_a05/x.npy",
                  "configs/unsw_drop_rows.json", "configs/unsw_episodes.json", "results/s4b_unsw_audit.json",
                  "results/s4b_traffic_scan.json", "checkpoints/step4b_check.json"]:
            (t / f).parent.mkdir(parents=True, exist_ok=True)
            (t / f).write_text(f)
        exp = SC.pinned_expected(t)
        full = {k: SC.sha(t / k) for k in exp}
        part = dict(list(full.items())[1:])
        check("pinned_expected: top-level processed_unsw files + 5 listed files (no superseded subfolders)",
              sorted(exp) == sorted(["data/processed_unsw/dev0_benign.npy", "data/processed_unsw/dev0_meta.json",
                                     "configs/unsw_drop_rows.json", "configs/unsw_episodes.json", "results/s4b_unsw_audit.json",
                                     "results/s4b_traffic_scan.json", "checkpoints/step4b_check.json"]))
        check("manifest_complete: full passes; incomplete, empty or extra-key manifests fail",
              SC.manifest_complete(full, t) and not SC.manifest_complete(part, t) and not SC.manifest_complete({}, t)
              and not SC.manifest_complete({**full, "x": "0"}, t))
except (ImportError, AttributeError) as e:
    check(f"step6_check pinning ({e})", False)

# --- UNSW model jobs ---
try:
    import s6_unsw_models as M
    J = M.jobs()
    f100 = [j for j in J if j["fset"] == "F100"]
    f65 = [j for j in J if j["fset"] == "F65"]
    check("UNSW jobs: one per unique F100 training set (R=20)", len(f100) == len({f[2] for f in U.folds(20)}))
    check("UNSW jobs: one per unique F65 training set (R=5)", len(f65) == len({f[2] for f in U.folds(5)}))
    f90 = [j for j in J if j["fset"] == "F90"]
    check("UNSW jobs: F90 one per unique training set (R=5); 746 in total", len(f90) == len(f65) == 125 and len(J) == 746)
    check("UNSW jobs: AE, E=400, patience 10", all(j["max_epochs"] == 400 and j["patience"] == 10 for j in J))
    check("UNSW job paths unique and under data/scores_unsw", len({str(M.job_path(j)) for j in J}) == len(J)
          and all("scores_unsw" in str(M.job_path(j)) for j in J))
    rng = np.random.default_rng(0)
    B = {i: rng.normal(size=(300, 100)).astype(np.float32) for i in range(6)}
    arrays, meta = M.fit_and_score((0, 1, 2, 3), B, max_epochs=2, patience=10)
    check("fit_and_score: scores every device, finite", sorted(k for k in arrays if k.startswith("benign_")) ==
          [f"benign_{i}" for i in range(6)] and all(np.isfinite(arrays[f"benign_{i}"]).all() for i in range(6))
          and arrays["benign_5"].shape == (300,) and meta["log"]["epochs"] == 2)
except ImportError as e:
    check(f"import s6_unsw_models ({e})", False)

# --- R3 seed jobs ---
try:
    import s6_seed_models as S
    J = S.jobs()
    check("seed jobs: 98 sets x 2 seeds", len(J) == 196 and {j["seed"] for j in J} == {8, 9})
    check("seed jobs: new dirs F100_seed1/2, never the frozen F100 dir",
          all(S.job_path(j).parent.name in ("F100_seed1", "F100_seed2") for j in J))
    check("seed jobs: same training sets as Step 4 F100 AE S1", {j["key"] for j in J} ==
          {p.name[len("AE_S1_"):-len(".json")] for p in (STUDY / "data/scores/F100").glob("AE_S1_*.json")})
except ImportError as e:
    check(f"import s6_seed_models ({e})", False)

# --- part 2: UNSW sweep (amendment 02 §4) ---
try:
    import s6_unsw_sweep as SW
    import sweep_lib as W
    rng = np.random.default_rng(5)
    n = {0: 4000, 1: 9000, 2: 7000, 3: 6000, 4: 8000, 5: 5000}
    Z = {f"benign_{i}": rng.random(n[i]) for i in n}
    rows, units = [], []
    SW.sweep_fold(rows, units, "F100", Z, 0, 3, (1, 2, 3, 4), n, True)
    df = pd.DataFrame(rows)
    g = df.groupby(["N", "alpha", "arm", "k", "rule"]).size()
    check("sweep: 25 draws per cell and rule", set(g.values) == {25} and len(df) == 4 * 25 * (4 + 2 * 4))
    check("sweep: R2 only for A and C", set(df[df.rule == "R2"].arm) == {"A", "C"})
    u = pd.DataFrame(units, columns=SW.UNIT_COLS)
    a4 = u[(u.arm == "A") & (u.k == 4) & (u.N == 1000) & (u.alpha == 0.01) & (u.draw == 0)]
    ref = W.draw_units(W.rng_for(3, 0, 3, W.ARM_CODE["A"], 4, 1000, 0.01, 0), "A", 4, 1000, [1, 2, 3, 4],
                       {c: (0, n[c]) for c in (1, 2, 3, 4)})
    check("sweep: SCEN code 3 draws (same units as sweep_lib with rng_for(3, d, r, ...))",
          list(zip(a4.device, a4.start, a4.length)) == ref)
    t = u[u.arm == "T"]
    check("sweep: T units from the reserve [0, 0.3 n_d) of d", set(t.device) == {0} and (t.start + t.length <= int(0.3 * 4000)).all())
    check("sweep: calibration units only from calib devices", set(u[u.arm != "T"].device) <= {1, 2, 3, 4})
    one = df[(df.arm == "A") & (df.k == 4) & (df.N == 1000) & (df.alpha == 0.01) & (df.rule == "R1") & (df.draw == 0)].iloc[0]
    cal = np.concatenate([Z[f"benign_{c}"][s:s + m] for c, s, m in ref])
    tau = W.tau_r1(cal, 0.01)
    ev = Z["benign_0"][int(0.3 * 4000):]
    check("sweep: tau = R1 conformal on the draw, FPR on the eval rows of d",
          one.tau == tau and abs(one.fpr - float((ev > tau).mean())) < 1e-15)
except ImportError as e:
    check(f"import s6_unsw_sweep ({e})", False)

# --- part 2: UNSW decision rule (amendment 02 §5) and secondary tools (§6) ---
try:
    import s6_unsw_decision as DE
    D = -np.arange(1, 26) / 100.0
    check("decide: 25/25 lower -> replicates", DE.decide_unsw(D)["decision"] == "replicates")
    D2 = np.array([-1.0] * 12 + [0.5] * 13)
    check("decide: 12/25 lower -> does_not_replicate", DE.decide_unsw(D2)["decision"] == "does_not_replicate")
    D3 = np.array([-1.0] * 15 + [0.01] * 10)
    check("decide: 15/25 lower -> inconclusive", DE.decide_unsw(D3)["decision"] == "inconclusive")
    D4 = np.array([-1.0] * 16 + [0.0] * 9)
    check("decide: ties count as not lower (16 lower + 9 ties -> not replicates)",
          DE.decide_unsw(D4)["n_negative"] == 16 and DE.decide_unsw(D4)["decision"] == "inconclusive")
    D5 = np.array([-0.01] * 17 + [5.0] * 8)
    r5 = DE.decide_unsw(D5)
    check("decide: 17/25 lower but p >= 0.05 -> inconclusive", r5["p_exact"] >= 0.05 and r5["decision"] == "inconclusive")
    check("decide: exact one-sided Wilcoxon p", abs(DE.decide_unsw(D)["p_exact"] - wilcoxon(D, alternative="less", method="exact").pvalue) < 1e-15
          and abs(DE.decide_unsw(D)["p_exact"] - 2.0 ** -25) < 1e-18)
    check("symmetric metric", abs(DE.sym_err(0.02, 1000, 0.01) - np.log10(2.1)) < 1e-12 and DE.sym_err(0.0, 1000, 0.01) == 1.0)
    pr = pd.DataFrame({"d": [0] * 4 + [1] * 4, "r": [0, 0, 1, 1] * 2, "arm": ["A", "C"] * 4, "absdev": [1, 3, 2, 2, 5, 1, 5, 3]})
    mc = DE.partition_stats(pr)
    check("partition stats: D_d, sign counts, MC s.e. from partition means",
          mc[0]["D"] == -1.0 and mc[0]["n_part_neg"] == 1 and abs(mc[0]["mc_se"] - np.std([-2, 0], ddof=1) / np.sqrt(2)) < 1e-12
          and mc[1]["D"] == 3.0 and mc[1]["n_part_neg"] == 0)
    bm = DE.brand_means({0: -1.0, 1: -3.0, 2: 2.0, 3: 4.0}, {"X": [0, 1]})
    check("brand means: average within brand, others alone", bm == {"X": -2.0, "2": 2.0, "3": 4.0})
    oc = DE.outside_cluster({0: -1.0, 1: -2.0, 2: 3.0, 3: -4.0, 4: 0.5}, [2, 3])
    check("outside-cluster sensitivity (amendment 04)", oc == {"devices": [0, 1, 4], "n": 3, "n_negative": 2, "share_negative": 2 / 3,
                                                               "median_D": -1.0, "p_exact": DE.p_exact([-1.0, -2.0, 0.5])})
except ImportError as e:
    check(f"import s6_unsw_decision ({e})", False)

# --- part 3: N-BaIoT secondary / robustness tools (amendment 03 §§1-3) ---
try:
    import s6_nbaiot as NB
    r = NB.contrast_stats(np.array([-1.0, -2.0, -3.0, 0.5]), np.array([0.1, 0.2, 0.3, 0.4]))
    check("contrast stats: counts, median, CI, nominal p, regret", r["n_negative"] == 3 and r["median_D"] == -1.5
          and r["ci95"][0] <= -1.5 <= r["ci95"][1] and abs(r["p_nominal"] - wilcoxon([-1.0, -2.0, -3.0, 0.5], alternative="less").pvalue) < 1e-15
          and abs(r["median_regret_diff_pp"] - 0.25) < 1e-12)
    vs = NB.vendor_subsets()
    check("vendor subsets: 4 subsets of 7 (one of {5,6} and one of {8,9} dropped)",
          len(vs) == 4 and all(len(x) == 7 and len(set(x) & {5, 6}) == 1 and len(set(x) & {8, 9}) == 1
                               and {1, 2, 3, 4, 7} <= set(x) for x in vs) and len({tuple(x) for x in vs}) == 4)
    check("capped models = the 8 of the Step 4 review",
          NB.capped_models() == ["T1268", "T1567", "T2368", "T2468", "T3567", "T3579", "T3679", "T5789"])
    pe = pd.DataFrame({"d": [1] * 6, "draw": [0, 1, 2, 0, 1, 2], "arm": ["A"] * 3 + ["C"] * 3,
                       "eligible": [True, False, True, True, True, False], "absdev": [1.0, np.nan, 3.0, 2.0, 5.0, np.nan]})
    check("paired eligible-only subset: draws eligible in both arms", NB.paired_eligible_D(pe) == {1: -1.0})
    pc = pd.DataFrame({"variant": ["F100"] * 4, "model": ["AE"] * 4, "scen": ["S2", "S2", "S2", "S1"], "rule": ["R1"] * 4,
                       "N": [5000] * 4, "alpha": [0.01] * 4, "arm": ["base", "A", "C", "A"], "k": [1, 2, 4, 2],
                       "d": [1] * 4, "n_draws": [400] * 4})
    pg = NB.paired_groups(pc)
    check("(e) paired groups: S2 only, A/C arms only (no k = 1 base group), one row per (group, k)",
          sorted(pg.k.tolist()) == [2, 4] and set(pg.scen) == {"S2"} and "arm" not in pg.columns)
    check("device descriptors: 9 devices with type and vendor", sorted(NB.DEVICE_INFO) == list(range(1, 10))
          and NB.DEVICE_INFO[2] == ("thermostat", "Ecobee") and NB.DEVICE_INFO[7][0] == "camera")
except ImportError as e:
    check(f"import s6_nbaiot ({e})", False)

# --- part 4: Gotham mechanism re-analysis (amendment 03 §4) ---
try:
    import s6_gotham as G
    dd = pd.DataFrame({"fold": [1] * 6, "model": ["rf"] * 6, "arm": ["A", "A", "B", "B", "C", "C"], "k": [8] * 6,
                       "draw": [0, 1] * 3, "tau": [1.0, 3.0, 2.0, 2.0, 5.0, 7.0], "fpr": [0.01, 0.03, 0.0, 0.04, 0.05, 0.05],
                       "recall": [0.9, 0.7, 0.8, 0.8, 0.5, 0.7]})
    orc = pd.DataFrame({"fold": [1], "model": ["rf"], "oracle_recall": [0.95]})
    m = G.cell_metrics(dd, orc, alpha=0.01).set_index("arm")
    check("gotham metrics: mean|FPR-a|, signed, P(FPR>2a), median tau, regret vs oracle",
          abs(m.loc["A", "absdev"] - 0.01) < 1e-12 and abs(m.loc["B", "signed"] - 0.01) < 1e-12
          and m.loc["A", "p_over2a"] == 0.5 and m.loc["C", "p_over2a"] == 1.0 and m.loc["A", "median_tau"] == 2.0
          and abs(m.loc["C", "regret"] - 0.35) < 1e-12)
    grid = pd.DataFrame({"fold": [1, 1, 1, 1, 1, 1, 4, 4, 4], "arm": ["A", "B", "C", "A", "B", "C", "A", "B", "C"],
                         "k": [2, 2, 2, 8, 8, 4, 2, 2, 2]})
    check("gotham headline k: largest k with all three arms in every fold", G.headline_k(grid) == 2)
    bad = False
    try:
        G.pilot_verdict({"decision": "x"})
    except KeyError:
        bad = True
    check("gotham: pilot decision read from its 'verdict' key (missing key fails)",
          G.pilot_verdict({"verdict": "inconclusive", "rule": "r", "details": {}}) == "inconclusive" and bad)
except ImportError as e:
    check(f"import s6_gotham ({e})", False)

# --- part 3b (integration): the R3 replay code reproduces the Step 5 primary result from the original scores ---
try:
    Dr, Rr, nmin = NB.replay_primary("F100")
    dec5 = json.loads((STUDY / "results/decision.json").read_text())
    check("replay of Step 5 primary cell (F100 scores) reproduces decision.json D_d and regret exactly",
          nmin == 500 and np.max(np.abs(Dr - np.array([dec5["D_d"][str(d)] for d in range(1, 10)]))) <= 1e-12
          and np.max(np.abs(Rr - np.array([dec5["regret_diff_pp"][str(d)] for d in range(1, 10)]))) <= 1e-9)
except Exception as e:  # noqa: BLE001
    check(f"replay integration ({type(e).__name__}: {e})", False)

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
sys.exit(1 if FAILS else 0)
