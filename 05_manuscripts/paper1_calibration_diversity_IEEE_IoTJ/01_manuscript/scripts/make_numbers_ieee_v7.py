"""IEEE version numbers (ieee_v7, 2026-12-18): make_numbers_v6.py unchanged plus three keys for the computing-cost paragraph
(S3, sample-paper comparison): ae_n_in, ae_params, ae_kb, computed from the study code (common.FEATURE_SETS, ae.AE). Output
numbers/numbers_ieee_v7.json. Earlier docstring follows.
Make every number used in the Paper 1 manuscript and tables (v5 = v4 + review-round-4 keys; first written as v2, 2026-12-16; v1 + keys for the round-1 review fixes:
share of draws with FPR < α/2, score-unit τ correlation, N-BaIoT beyond-2-SE count, F115 recall cost, shared training sets).

Reads only the frozen study results/configs (04_studies/2026-12_nbaiot_calibration) and writes
01_manuscript/numbers/numbers_v2.json: {key: {"value": LaTeX string, "raw": number, "source": file → path}}.
- Rounding: Decimal ROUND_HALF_UP everywhere (skill rule B2), so text, tables and figures agree.
- Negative numbers use a true minus sign (\\ensuremath{-}); thousands use commas.
- Design constants are protocol parameters: each must appear verbatim in its cited protocol/amendment text (checked here).
Run: .venv/bin/python -I <this file>
"""
import gzip
import json
import re
import statistics
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

PAPER = Path(__file__).resolve().parents[2]
ROOT = PAPER.parents[1]
STUDY = ROOT / "04_studies" / "2026-12_nbaiot_calibration"
RES, CFG, AMD = STUDY / "results", STUDY / "configs", STUDY / "amendments"
OUT = PAPER / "01_manuscript" / "numbers" / "numbers_ieee_v7.json"
MINUS = "\\ensuremath{-}"
NUM = {}


def rnd(x, nd):
    q = Decimal(1).scaleb(-nd) if nd > 0 else Decimal(1)
    return Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP)


def fmt(x, nd=1, comma=True):
    d = rnd(x, nd)
    if d == 0:
        d = abs(d)
    s = f"{abs(d):,.{nd}f}" if comma else f"{abs(d):.{nd}f}"
    return (MINUS if d < 0 else "") + s


def sci(x, nd=1):
    m, e = f"{x:.{nd}e}".split("e")
    m = str(rnd(float(m), nd))
    return f"\\ensuremath{{{m}\\times 10^{{{int(e)}}}}}"


def pval(p):
    return fmt(p, 3) if p >= 0.001 else sci(p)


def put(key, value, raw, source):
    assert key not in NUM, f"duplicate key {key}"
    NUM[key] = {"value": value, "raw": raw, "source": source}


def J(path):
    return json.loads((STUDY / path).read_text())


def const(key, value_str, raw, doc, must_contain):
    text = (STUDY / doc).read_text()
    assert must_contain in text, f"{key}: '{must_contain}' not found in {doc}"
    put(key, value_str, raw, f"{doc} (contains '{must_contain}')")


def main():
    # ---------------- design constants (checked against the protocol text) ----------------
    const("N", "1,000", 1000, "protocol.md", "N = 1,000 rows and α = 0.01 (primary)")
    const("N_alt", "5,000", 5000, "protocol.md", "Sensitivity settings: N = 5,000 and α = 0.001")
    const("alpha", "0.01", 0.01, "protocol.md", "α = 0.01")
    const("alpha_pct", "1", 1, "protocol.md", "α = 0.01")
    const("alpha_alt_pct", "0.1", 0.1, "protocol.md", "α = 0.001")
    const("k", "4", 4, "protocol.md", "k = 4")
    const("k_two", "2", 2, "protocol.md", "k ∈ {1, 2, 4}")
    const("rows_per_device_A4", "250", 250, "protocol.md", "one run of N/k rows each")
    const("R", "20", 20, "protocol.md", "R = 20 random partitions")
    const("draws_per_partition", "25", 25, "protocol.md", "S1: 25 per (d, partition, arm, k), so 500 per (d, arm, k)")
    const("draws", "500", 500, "protocol.md", "so 500 per (d, arm, k)")
    const("reserve_pct", "30", 30, "protocol.md", "reserve** (first 30%")
    const("eval_pct", "70", 70, "protocol.md", "evaluation** set (last 70%")
    const("n_t_small", "100", 100, "protocol.md", "n_t ∈ {100, 300, 1,000}")
    const("n_t_mid", "300", 300, "protocol.md", "n_t ∈ {100, 300, 1,000}")
    const("boot", "10,000", 10000, "protocol.md", "10,000 resamples, seed 13")
    const("train_cap", "100,000", 100000, "protocol.md", "capped at 100,000 per device")
    const("val_pct", "10", 10, "protocol.md", "the last 10% in row order")
    const("if_trees", "200", 200, "protocol.md", "IsolationForest with 200 trees, max_samples 256")
    const("if_maxsamples", "256", 256, "protocol.md", "max_samples 256")
    const("lr", "10^{-3}", 1e-3, "protocol.md", "learning rate 1e-3")
    const("batch", "1,024", 1024, "protocol.md", "batch 1,024")
    const("min_supports", "7", 7, "protocol.md", "D_d < 0 for at least 7 of 9 devices")
    const("regret_margin_pp", "2", 2, "protocol.md", "is at most 2 percentage points")
    const("min_replicates", "17", 17, "amendments/amendment_02_2026-12-15.md", "D_d < 0 on ≥ 17 of 25 devices")
    const("p_rule", "0.05", 0.05, "protocol.md", "one-sided p < 0.05")
    const("syn_per_min", "300", 300, "amendments/amendment_04_2026-12-15.md", "≥ 300 TCP SYN (SYN set, ACK clear)")
    const("ports_per_min", "100", 100, "amendments/amendment_04_2026-12-15.md", "SYNs to ≥ 100 distinct device TCP ports")
    const("episode_margin_min", "10", 10, "amendments/amendment_04_2026-12-15.md", "10 minutes before the first flagged minute")
    const("e30", "30", 30, "amendments/amendment_01_2026-12-14.md", "original training rule (30 epochs, patience 3)")
    const("f65_partitions", "5", 5, "amendments/amendment_02_2026-12-15.md", "F65 with R = 5 partitions per device")
    const("hpHp_cols", "35", 35, "amendments/amendment_02_2026-12-15.md", "F100 without the 35 HpHp columns")
    const("pcc_cols", "10", 10, "amendments/amendment_04_2026-12-15.md", "F100 without the 10 `*_pcc` columns")
    const("hhjit_cols", "15", 15, "amendments/amendment_01_2026-12-14.md", "all 15 HH_jit columns dropped")
    const("hhjit_ts_cols", "10", 10, "amendments/amendment_01_2026-12-14.md", "the 10 `HH_jit_L*_{mean,variance}` columns contain absolute Unix timestamps")
    const("shared_rows", "115", 115, "amendments/amendment_01_2026-12-14.md", "the 115 rows (union of both feature sets) are removed")

    a01, a02 = json.loads((CFG / "amendment_01.json").read_text()), json.loads((CFG / "amendment_02.json").read_text())
    put("epochs", f"{a01['max_epochs']}", a01["max_epochs"], "configs/amendment_01.json → max_epochs")
    put("patience", f"{a01['patience']}", a01["patience"], "configs/amendment_01.json → patience")
    put("un_min_packets", f"{a02['min_packets']:,}", a02["min_packets"], "configs/amendment_02.json → min_packets")
    put("un_max_rows", f"{a02['max_rows_per_device']:,}", a02["max_rows_per_device"], "configs/amendment_02.json → max_rows_per_device")
    put("un_n_excluded", f"{len(a02['excluded'])}", len(a02["excluded"]), "configs/amendment_02.json → excluded")

    # ---------------- data ----------------
    au = J("results/step3b_audit_F100_clean.json")
    br = list(au["benign_rows"].values())
    put("nb_devices", f"{len(br)}", len(br), "results/step3b_audit_F100_clean.json → benign_rows")
    put("nb_rows_min", f"{min(br):,}", min(br), "results/step3b_audit_F100_clean.json → benign_rows (min)")
    put("nb_rows_max", f"{max(br):,}", max(br), "results/step3b_audit_F100_clean.json → benign_rows (max)")
    put("nb_rows_total", f"{sum(br):,}", sum(br), "results/step3b_audit_F100_clean.json → benign_rows (sum)")
    ua = J("results/s4b_unsw_audit.json")
    ad = ua["after_drop"]
    rows = [v["rows"] for v in ad.values()]
    ev = [v["eval"] for v in ad.values()]
    put("un_devices", f"{len(ad)}", len(ad), "results/s4b_unsw_audit.json → after_drop")
    put("un_rows_min", f"{min(rows):,}", min(rows), "results/s4b_unsw_audit.json → after_drop.rows (min)")
    put("un_rows_max", f"{max(rows):,}", max(rows), "results/s4b_unsw_audit.json → after_drop.rows (max)")
    put("un_rows_total", f"{sum(rows):,}", sum(rows), "results/s4b_unsw_audit.json → after_drop.rows (sum)")
    put("un_eval_min", f"{min(ev):,}", min(ev), "results/s4b_unsw_audit.json → after_drop.eval (min)")
    put("un_unused", f"{len(ad) - 1 - 8}", len(ad) - 1 - 8, "25 devices − test device − 4 training − 4 calibration")
    epi = json.loads((CFG / "unsw_episodes.json").read_text())["devices"]
    kinds = {}
    for dev, eps in epi.items():
        for e in eps:
            kinds.setdefault(e.get("kind", e.get("type", "episode")), set()).add(dev)
    n_dev_epi = sum(1 for v in epi.values() if v)
    put("un_devices_with_episodes", f"{n_dev_epi}", n_dev_epi, "configs/unsw_episodes.json → devices with ≥ 1 episode")
    auc = J("results/step3b_convergence_F100.json")["C2"]
    aucs = [v["auc"] for v in auc.values()]
    put("nb_auc_min", fmt(min(aucs), 3), min(aucs), "results/step3b_convergence_F100.json → C2.*.auc (min)")
    put("nb_auc_max", fmt(max(aucs), 3), max(aucs), "results/step3b_convergence_F100.json → C2.*.auc (max)")
    for d, v in sorted(auc.items(), key=lambda x: int(x[0])):
        put(f"nb_auc_dev{d}", fmt(v["auc"], 3), v["auc"], f"results/step3b_convergence_F100.json → C2.{d}.auc")
        put(f"nb_rows_dev{d}", f"{au['benign_rows'][d]:,}", au["benign_rows"][d], f"results/step3b_audit_F100_clean.json → benign_rows.{d}")

    # ---------------- primary decisions ----------------
    for ds, f in (("nb", "results/decision.json"), ("un", "results/decision_unsw.json")):
        d = J(f)
        n = len(d["D_d"])
        p = d["wilcoxon_one_sided_p"] if ds == "nb" else d["p_exact"]
        put(f"{ds}_n", f"{n}", n, f"{f} → D_d (count)")
        put(f"{ds}_neg", f"{d['n_negative']}", d["n_negative"], f"{f} → n_negative")
        put(f"{ds}_medD", fmt(100 * d["median_D"]), 100 * d["median_D"], f"{f} → median_D ×100 (pp)")
        put(f"{ds}_ciLo", fmt(100 * d["boot95_CI_median_D"][0]), 100 * d["boot95_CI_median_D"][0], f"{f} → boot95_CI_median_D[0] ×100")
        put(f"{ds}_ciHi", fmt(100 * d["boot95_CI_median_D"][1]), 100 * d["boot95_CI_median_D"][1], f"{f} → boot95_CI_median_D[1] ×100")
        put(f"{ds}_p", pval(p), p, f"{f} → {'wilcoxon_one_sided_p' if ds == 'nb' else 'p_exact'}")
        put(f"{ds}_decision", d["decision"], None, f"{f} → decision")
        sec = d["secondary_descriptive"]
        for c, key in (("A4_vs_base", "base"), ("A4_vs_T1000", "T1000"), ("A2_vs_C2", "A2C2"), ("A4_vs_T300", "T300"), ("A4_vs_T100", "T100")):
            if c not in sec:
                continue
            e = sec[c]
            nn = len(e["devices"]) if "devices" in e else e["n"]
            pp_ = e.get("p_one_sided", e.get("p_exact"))
            put(f"{ds}_{key}_neg", f"{e['n_negative']}", e["n_negative"], f"{f} → secondary_descriptive.{c}.n_negative")
            put(f"{ds}_{key}_n", f"{nn}", nn, f"{f} → secondary_descriptive.{c}")
            put(f"{ds}_{key}_medD", fmt(100 * e["median_D"]), 100 * e["median_D"], f"{f} → secondary_descriptive.{c}.median_D ×100")
            put(f"{ds}_{key}_p", pval(pp_), pp_, f"{f} → secondary_descriptive.{c} p")
        cells = [v for k_, v in sec.items() if k_.startswith("A4_vs_C4_F")]  # setting cells only (not metric variants)
        assert len(cells) == (48 if ds == "nb" else 24), len(cells)  # same cells as Fig. 4
        cn = [len(v["devices"]) if "devices" in v else v["n"] for v in cells]
        put(f"{ds}_cells", f"{len(cells)}", len(cells), f"{f} → secondary_descriptive.A4_vs_C4_* (count)")
        put(f"{ds}_cells_negmed", f"{sum(1 for v in cells if v['median_D'] < 0)}", sum(1 for v in cells if v["median_D"] < 0),
            f"{f} → secondary_descriptive.A4_vs_C4_* with median_D < 0")
        put(f"{ds}_cells_minneg", f"{min(v['n_negative'] for v in cells)}", min(v["n_negative"] for v in cells),
            f"{f} → secondary_descriptive.A4_vs_C4_* min n_negative")
        assert len(set(cn)) == 1
    put("nb_regret_pp", fmt(J("results/decision.json")["median_regret_diff_pp"], 2), J("results/decision.json")["median_regret_diff_pp"],
        "results/decision.json → median_regret_diff_pp")
    put("cells_total", f"{int(NUM['nb_cells']['raw']) + int(NUM['un_cells']['raw'])}", NUM["nb_cells"]["raw"] + NUM["un_cells"]["raw"], "nb_cells + un_cells")

    # ---------------- FPR profile (post hoc, amendment 07) ----------------
    ph = J("results/s6_posthoc.json")
    for ds, key in (("nb", "nbaiot"), ("un", "unsw")):
        prof = ph[key]["fpr_profile"]["median_over_devices"]
        for arm in ("base1", "C4", "A4", "T100", "T300", "T1000"):
            if arm in prof:
                put(f"{ds}_fpr_{arm}", fmt(100 * prof[arm]["mean_fpr"]), 100 * prof[arm]["mean_fpr"],
                    f"results/s6_posthoc.json → {key}.fpr_profile.median_over_devices.{arm}.mean_fpr ×100")
                put(f"{ds}_over2a_{arm}", fmt(100 * prof[arm]["over_2a"], 0), 100 * prof[arm]["over_2a"],
                    f"results/s6_posthoc.json → {key}.fpr_profile.median_over_devices.{arm}.over_2a ×100")
        put(f"{ds}_A4_times_alpha", fmt(prof["A4"]["mean_fpr"] / 0.01, 1), prof["A4"]["mean_fpr"] / 0.01,
            f"results/s6_posthoc.json → {key}…A4.mean_fpr / α")
        s = ph[key]["symmetric_A4_minus_C4"]
        put(f"{ds}_sym_neg", f"{s['n_negative']}", s["n_negative"], f"results/s6_posthoc.json → {key}.symmetric_A4_minus_C4.n_negative")
        put(f"{ds}_sym_p", pval(s["p_exact_nominal"]), s["p_exact_nominal"], f"results/s6_posthoc.json → {key}.symmetric_A4_minus_C4.p_exact_nominal")
    t_un = ph["unsw"]["tau"]
    put("un_tau_higher", f"{t_un['n_tau_A4_higher']}", t_un["n_tau_A4_higher"], "results/s6_posthoc.json → unsw.tau.n_tau_A4_higher")
    put("un_tau_rho", fmt(t_un["spearman_D_vs_tau_quantile_diff"], 2), t_un["spearman_D_vs_tau_quantile_diff"],
        "results/s6_posthoc.json → unsw.tau.spearman_D_vs_tau_quantile_diff")
    mc = ph["unsw"]["mc_noise"]
    put("un_mc_beyond2se", f"{mc['n_ratio_below_minus2']}", mc["n_ratio_below_minus2"], "results/s6_posthoc.json → unsw.mc_noise.n_ratio_below_minus2")
    put("un_part_neg", f"{mc['negative_partitions']}", mc["negative_partitions"], "results/s6_posthoc.json → unsw.mc_noise.negative_partitions")
    put("un_part_total", f"{mc['partitions']}", mc["partitions"], "results/s6_posthoc.json → unsw.mc_noise.partitions")
    ce = ph["unsw"]["capped_exclusion"]
    put("un_capped_neg", f"{sum(1 for v in ce['D_d'].values() if v < 0)}", sum(1 for v in ce["D_d"].values() if v < 0),
        "results/s6_posthoc.json → unsw.capped_exclusion.D_d (< 0)")
    put("un_capped_folds", f"{ce['folds_excluded']}", ce["folds_excluded"], "results/s6_posthoc.json → unsw.capped_exclusion.folds_excluded")

    # ---------------- N-BaIoT step 6 ----------------
    s6 = J("results/s6_nbaiot.json")
    put("nb_tau_higher", f"{s6['c_tau']['n_tau_A4_higher']}", s6["c_tau"]["n_tau_A4_higher"], "results/s6_nbaiot.json → c_tau.n_tau_A4_higher")
    put("nb_tau_rho", fmt(s6["c_tau"]["spearman_D_vs_quantile_diff"], 2), s6["c_tau"]["spearman_D_vs_quantile_diff"],
        "results/s6_nbaiot.json → c_tau.spearman_D_vs_quantile_diff")
    ifd = s6["d_tradeoff"]["IF"]
    rg = list(ifd["regret_diff_pp"].values())
    put("nb_if_neg", f"{sum(1 for v in ifd['D_d'].values() if v < 0)}", sum(1 for v in ifd["D_d"].values() if v < 0),
        "results/s6_nbaiot.json → d_tradeoff.IF.D_d (< 0)")
    put("nb_if_medD", fmt(100 * statistics.median(ifd["D_d"].values())), 100 * statistics.median(ifd["D_d"].values()),
        "results/s6_nbaiot.json → d_tradeoff.IF.D_d (median ×100)")
    put("nb_if_regret_min", fmt(min(rg)), min(rg), "results/s6_nbaiot.json → d_tradeoff.IF.regret_diff_pp (min)")
    put("nb_if_regret_max", fmt(max(rg)), max(rg), "results/s6_nbaiot.json → d_tradeoff.IF.regret_diff_pp (max)")
    vs = s6["f_vendor_subsets"]
    put("nb_vendor_subsets", f"{len(vs)}", len(vs), "results/s6_nbaiot.json → f_vendor_subsets (count)")
    put("nb_vendor_all_neg", "all" if all(v["n_negative"] == v["n"] for v in vs) else "not all", None,
        "results/s6_nbaiot.json → f_vendor_subsets (n_negative == n)")
    put("nb_vendor_n", f"{vs[0]['n']}", vs[0]["n"], "results/s6_nbaiot.json → f_vendor_subsets[0].n")
    put("nb_capped_neg", f"{s6['capped_exclusion']['n_negative']}", s6["capped_exclusion"]["n_negative"], "results/s6_nbaiot.json → capped_exclusion.n_negative")
    put("nb_capped_folds", f"{s6['capped_exclusion']['folds_excluded']}", s6["capped_exclusion"]["folds_excluded"], "results/s6_nbaiot.json → capped_exclusion.folds_excluded")
    lo, hi = s6["R3_median_D_range"]
    put("nb_seed_medD_lo", fmt(100 * lo), 100 * lo, "results/s6_nbaiot.json → R3_median_D_range[0] ×100")
    put("nb_seed_medD_hi", fmt(100 * hi), 100 * hi, "results/s6_nbaiot.json → R3_median_D_range[1] ×100")
    put("nb_seeds", f"{len(s6['R3_seeds'])}", len(s6["R3_seeds"]), "results/s6_nbaiot.json → R3_seeds (count)")
    put("nb_seeds_supports", "all" if all(v["decision"] == "supports" for v in s6["R3_seeds"].values()) else "not all", None,
        "results/s6_nbaiot.json → R3_seeds.*.decision")
    ps = s6["f_partition_signs"]
    put("nb_part_neg", f"{sum(v['n_neg'] for v in ps.values())}", sum(v["n_neg"] for v in ps.values()), "results/s6_nbaiot.json → f_partition_signs (sum n_neg)")
    put("nb_part_total", f"{sum(v['n'] for v in ps.values())}", sum(v["n"] for v in ps.values()), "results/s6_nbaiot.json → f_partition_signs (sum n)")
    put("nb_mc_min_ratio", fmt(s6["g_D_over_se_min"], 2), s6["g_D_over_se_min"], "results/s6_nbaiot.json → g_D_over_se_min")

    # ---------------- UNSW dependence ----------------
    us = J("results/decision_unsw.json")["secondary_descriptive"]
    b = us["brand_level"]
    put("un_brand_groups", f"{b['groups']}", b["groups"], "results/decision_unsw.json → brand_level.groups")
    put("un_brand_neg", f"{b['n_negative']}", b["n_negative"], "results/decision_unsw.json → brand_level.n_negative")
    put("un_brand_p", pval(b["p_exact"]), b["p_exact"], "results/decision_unsw.json → brand_level.p_exact")
    o = us["outside_dependence_cluster"]
    put("un_out_n", f"{o['n']}", o["n"], "results/decision_unsw.json → outside_dependence_cluster.n")
    put("un_out_neg", f"{o['n_negative']}", o["n_negative"], "results/decision_unsw.json → outside_dependence_cluster.n_negative")
    put("un_out_p", pval(o["p_exact"]), o["p_exact"], "results/decision_unsw.json → outside_dependence_cluster.p_exact")
    put("un_cluster_size", f"{len(o['cluster'])}", len(o["cluster"]), "results/decision_unsw.json → outside_dependence_cluster.cluster")

    # ---------------- Gotham pilot and Step 7 ----------------
    g = J("results/s6_gotham.json")
    put("gotham_decision", g["pilot_preregistered_decision"], None, "results/s6_gotham.json → pilot_preregistered_decision")
    r7 = J("checkpoints/step7_repro.json")
    put("s7_files", f"{r7['files_compared']:,}", r7["files_compared"], "checkpoints/step7_repro.json → files_compared")
    put("s7_exact", f"{r7['status_counts']['exact']:,}", r7["status_counts"]["exact"], "checkpoints/step7_repro.json → status_counts.exact")
    put("s7_tol", f"{len(r7['tolerance_matches'])}", len(r7["tolerance_matches"]), "checkpoints/step7_repro.json → tolerance_matches")

    # ---------------- v2 additions (review round 1) ----------------
    for ds, key in (("nb", "nbaiot"), ("un", "unsw")):
        prof = ph[key]["fpr_profile"]["median_over_devices"]
        for arm in ("base1", "C4", "A4", "T100", "T300", "T1000"):
            if arm in prof:
                put(f"{ds}_underhalf_{arm}", fmt(100 * prof[arm]["under_half_a"], 0), 100 * prof[arm]["under_half_a"],
                    f"results/s6_posthoc.json → {key}.fpr_profile.median_over_devices.{arm}.under_half_a ×100")
    put("un_tau_rho_score", fmt(t_un["spearman_D_vs_tau_diff"], 2), t_un["spearman_D_vs_tau_diff"],
        "results/s6_posthoc.json → unsw.tau.spearman_D_vs_tau_diff")
    dd, se = J("results/decision.json")["D_d"], s6["g_mc_se"]
    assert set(dd) == set(se)
    nb2 = sum(1 for k in dd if dd[k] / se[k] < -2)
    put("nb_mc_beyond2se", f"{nb2}", nb2, "results/decision.json → D_d / results/s6_nbaiot.json → g_mc_se (count D/se < −2)")
    f115 = J("results/decision.json")["secondary_descriptive"]["A4_vs_C4_F115_AE_S1_R1_N1000_a0.01"]
    put("nb_f115_regret", fmt(f115["median_regret_diff_pp"], 1), f115["median_regret_diff_pp"],
        "results/decision.json → secondary_descriptive.A4_vs_C4_F115_AE_S1_R1_N1000_a0.01.median_regret_diff_pp")
    put("nb_f115_neg", f"{f115['n_negative']}", f115["n_negative"],
        "results/decision.json → secondary_descriptive.A4_vs_C4_F115_AE_S1_R1_N1000_a0.01.n_negative")
    const("nb_train_sets", "98", 98, "amendments/amendment_01_2026-12-14.md", "The 180 folds use 98 distinct 4-device training sets")
    const("nb_folds", "180", 180, "amendments/amendment_01_2026-12-14.md", "The 180 folds use 98 distinct 4-device training sets")

    # ---------------- v3 additions (review round 2) ----------------
    import csv as _csv
    with open(RES / "s6_nbaiot_contrasts.csv", newline="") as fh:
        crow = [r for r in _csv.DictReader(fh)
                if (r["variant"], r["model"], r["scen"], r["rule"], r["N"], r["alpha"]) == ("F100", "AE", "S1", "R1", "1000", "0.01")]
    cmap = {r["contrast"]: r for r in crow}
    assert int(cmap["A4-T1000"]["n_negative"]) == NUM["nb_T1000_neg"]["raw"]  # same contrast as decision.json
    for c, key in (("A4-T300", "T300"), ("A4-T100", "T100"), ("A4-T1000_dedup", "Tdd")):
        r = cmap[c]
        src_ = f"results/s6_nbaiot_contrasts.csv → F100,AE,S1,R1,1000,0.01,{c}"
        put(f"nb_{key}_neg", r["n_negative"], int(r["n_negative"]), src_ + " n_negative")
        put(f"nb_{key}_n", r["n"], int(r["n"]), src_ + " n")
        put(f"nb_{key}_medD", fmt(100 * float(r["median_D"])), 100 * float(r["median_D"]), src_ + " median_D ×100")
        put(f"nb_{key}_p", pval(float(r["p_nominal"])), float(r["p_nominal"]), src_ + " p_nominal")
    s8 = J("results/s8_secondary_outcomes.json")
    for ds, key in (("nb", "nbaiot"), ("un", "unsw")):
        wd = s8["worst_device"][key]
        assert wd["base1"]["device"] == wd["A4"]["device"] == wd["C4"]["device"], wd  # text: the same device
        for arm in ("C4", "A4"):
            put(f"{ds}_worst_{arm}", fmt(wd[arm]["error_pp"], 1), wd[arm]["error_pp"],
                f"results/s8_secondary_outcomes.json → worst_device.{key}.{arm}.error_pp")
        pdv = [r for r in ph[key]["fpr_profile"]["per_device"] if r["arm"] == "A" and r["k"] == 4]
        below = sum(1 for r in pdv if r["mean_fpr"] < 0.01)
        assert len(pdv) == NUM[f"{ds}_n"]["raw"]
        put(f"{ds}_A4_below", f"{below}", below, f"results/s6_posthoc.json → {key}.fpr_profile.per_device (arm A, k 4, mean_fpr < 0.01)")
    fr = s8["family_recall_A4_minus_C4"]
    for fam, key in (("gafgyt", "gaf"), ("mirai", "mir")):
        put(f"nb_rec_{key}_med", fmt(fr[fam]["median_diff_pp"], 2), fr[fam]["median_diff_pp"],
            f"results/s8_secondary_outcomes.json → family_recall_A4_minus_C4.{fam}.median_diff_pp")
        put(f"nb_rec_{key}_lower", f"{fr[fam]['n_lower_A4']}", fr[fam]["n_lower_A4"],
            f"results/s8_secondary_outcomes.json → family_recall_A4_minus_C4.{fam}.n_lower_A4")
        put(f"nb_rec_{key}_n", f"{fr[fam]['n_devices']}", fr[fam]["n_devices"],
            f"results/s8_secondary_outcomes.json → family_recall_A4_minus_C4.{fam}.n_devices")
    part = {(c["variant"], c["model"], c["scen"], c["rule"], c["N"], c["alpha"]) for c in s6["e_partial_cells"]
            if c["arm"] in ("A", "C") and c["k"] == 4}
    el = {k: v for k, v in s6["e_paired_eligible"].items() if k.endswith("_k4")}
    assert {f"{v}_{m}_{sc}_{r}_{n}_{a:g}_k4" for v, m, sc, r, n, a in part} == set(el), (part, el.keys())
    assert all(v["median_D"] < 0 for v in el.values())
    put("nb_partial_cells", f"{len(part)}", len(part), "results/s6_nbaiot.json → e_partial_cells (distinct A4/C4 settings; = Fig. 4 § marks)")
    mn, mx = min(v["n_negative"] for v in el.values()), max(v["n_negative"] for v in el.values())
    put("nb_elig_minneg", f"{mn}", mn, "results/s6_nbaiot.json → e_paired_eligible.*_k4 min n_negative")
    put("nb_elig_maxneg", f"{mx}", mx, "results/s6_nbaiot.json → e_paired_eligible.*_k4 max n_negative")

    # ---------------- v4 additions (review round 3: remaining planned outcomes) ----------------
    urr = s6["unique_row_recall_A4_minus_C4_primary"]
    v = [100 * x for x in urr.values()]
    put("nb_urr_n", f"{len(v)}", len(v), "results/s6_nbaiot.json → unique_row_recall_A4_minus_C4_primary (count)")
    put("nb_urr_lower", f"{sum(x < 0 for x in v)}", sum(x < 0 for x in v), "results/s6_nbaiot.json → unique_row_recall_A4_minus_C4_primary (< 0)")
    put("nb_urr_med", fmt(statistics.median(v), 2), statistics.median(v), "results/s6_nbaiot.json → unique_row_recall_A4_minus_C4_primary median ×100 (pp)")
    r5 = s6["R5_spearman"]
    put("nb_r5_rows", fmt(r5["rows_clean"], 2), r5["rows_clean"], "results/s6_nbaiot.json → R5_spearman.rows_clean")
    put("nb_r5_rate", fmt(r5["rate_proxy_MI_dir_L0.01_weight"], 2), r5["rate_proxy_MI_dir_L0.01_weight"], "results/s6_nbaiot.json → R5_spearman.rate_proxy_MI_dir_L0.01_weight")
    bt = s6["R5_D_by_type"]
    assert all(x < 0 for x in bt.values()), bt  # text: negative for every device type
    put("nb_r5_types", f"{len(bt)}", len(bt), "results/s6_nbaiot.json → R5_D_by_type (count; every value < 0)")
    with open(RES / "s6_nbaiot_contrasts.csv", newline="") as fh:
        s2 = {r["contrast"]: r for r in _csv.DictReader(fh)
              if (r["variant"], r["model"], r["scen"], r["rule"], r["N"], r["alpha"]) == ("F100", "AE", "S2", "R1", "1000", "0.01")}
    sec = J("results/decision.json")["secondary_descriptive"]["A4_vs_C4_F100_AE_S2_R1_N1000_a0.01"]
    assert int(s2["A4-C4"]["n_negative"]) == sec["n_negative"]  # same cell as Fig. 4
    for c, key in (("A2-C2", "A2C2"), ("A4-C4", "A4C4"), ("A8-C8", "A8C8"), ("A4-T1000", "T1000")):
        put(f"nb_S2_{key}_neg", s2[c]["n_negative"], int(s2[c]["n_negative"]),
            f"results/s6_nbaiot_contrasts.csv → F100,AE,S2,R1,1000,0.01,{c} n_negative")

    # ---------------- v5 additions (review round 4: complete planned outcomes, audit statistics) ----------------
    names_un = ua["devices"]
    for ds, key in (("nb", "nbaiot"), ("un", "unsw")):
        wd = s8["worst_device"][key]
        assert wd["T1000"]["device"] != wd["A4"]["device"], wd  # text: another device under T1000
        for arm in ("base1", "T1000"):
            put(f"{ds}_worst_{arm}", fmt(wd[arm]["error_pp"], 1), wd[arm]["error_pp"],
                f"results/s8_secondary_outcomes.json → worst_device.{key}.{arm}.error_pp")
        for arm, tag in (("A4", "dev"), ("T1000", "devT")):
            d_ = str(wd[arm]["device"])
            if ds == "nb":
                put(f"nb_worst_{tag}", d_, int(d_), f"results/s8_secondary_outcomes.json → worst_device.nbaiot.{arm}.device")
            else:
                put(f"un_worst_{tag}", names_un[d_], None,
                    f"results/s8_secondary_outcomes.json → worst_device.unsw.{arm}.device → results/s4b_unsw_audit.json devices")
    for c, key in (("A4-T300_dedup", "T300dd"), ("A4-T100_dedup", "T100dd")):
        r = cmap[c]
        src_ = f"results/s6_nbaiot_contrasts.csv → F100,AE,S1,R1,1000,0.01,{c}"
        put(f"nb_{key}_neg", r["n_negative"], int(r["n_negative"]), src_ + " n_negative")
        put(f"nb_{key}_n", r["n"], int(r["n"]), src_ + " n")
        put(f"nb_{key}_medD", fmt(100 * float(r["median_D"])), 100 * float(r["median_D"]), src_ + " median_D ×100")
        put(f"nb_{key}_p", pval(float(r["p_nominal"])), float(r["p_nominal"]), src_ + " p_nominal")
    for c, key in (("A4-T300", "T300"), ("A4-T100", "T100")):
        put(f"nb_S2_{key}_neg", s2[c]["n_negative"], int(s2[c]["n_negative"]),
            f"results/s6_nbaiot_contrasts.csv → F100,AE,S2,R1,1000,0.01,{c} n_negative")
    with open(RES / "s6_nbaiot_contrasts.csv", newline="") as fh:
        ifr = [r for r in _csv.DictReader(fh) if (r["variant"], r["model"], r["scen"], r["rule"], r["N"], r["alpha"], r["contrast"])
               == ("F100", "IF", "S1", "R1", "1000", "0.01", "A4-C4")]
    assert len(ifr) == 1
    med_if = float(ifr[0]["median_regret_diff_pp"])
    assert abs(med_if - statistics.median(s6["d_tradeoff"]["IF"]["regret_diff_pp"].values())) < 1e-9
    put("nb_if_regret_med", fmt(med_if, 1), med_if, "results/s6_nbaiot_contrasts.csv → F100,IF,S1,R1,1000,0.01,A4-C4 median_regret_diff_pp")
    dd = J("results/decision.json")["D_d"]
    vend = {}
    for d_, v in s6["R5_descriptors"].items():
        vend.setdefault(v["vendor"], []).append(dd[d_])
    assert all(statistics.median(x) < 0 for x in vend.values()), vend  # text: negative for every vendor
    put("nb_r5_vendors", f"{len(vend)}", len(vend),
        "results/s6_nbaiot.json → R5_descriptors.*.vendor (distinct; median D_d per vendor < 0, from results/decision.json)")
    g = J("results/s6_gotham.json")
    K = g["headline_k"]
    cs = [g["contrasts"][f"{m}_k{K}_A-{o}"] for m in ("mlp", "rf") for o in ("B", "C")]
    lows = {c["absdev"]["n_negative"] for c in cs}
    folds = {c["folds"] for c in cs}
    assert len(lows) == 1 and len(folds) == 1, (lows, folds)  # text: same count for both models and both contrasts
    nlow, nfold = lows.pop(), folds.pop()
    put("gotham_k", f"{K}", K, "results/s6_gotham.json → headline_k")
    put("gotham_folds", f"{nfold}", nfold, f"results/s6_gotham.json → contrasts.*_k{K}_A-*.folds")
    put("gotham_A_lower", f"{nlow}", nlow, f"results/s6_gotham.json → contrasts.{{mlp,rf}}_k{K}_A-{{B,C}}.absdev.n_negative")
    fa = [g["headline_medians_over_folds"][f"{m}_A"]["signed"] + g["alpha"] for m in ("mlp", "rf")]
    assert all(abs(x) < 1e-12 for x in fa), fa  # text: median false-alarm rate of arm A was 0
    put("gotham_A_fpr", "0", 0.0, "results/s6_gotham.json → headline_medians_over_folds.{mlp,rf}_A.signed + alpha")
    rg = g["headline_medians_over_folds"]["mlp_A"]["regret"]
    put("gotham_mlp_A_regret", fmt(rg, 2), rg, "results/s6_gotham.json → headline_medians_over_folds.mlp_A.regret")
    # audit statistics that amendments 01, 02 and 04 ask to report
    d2 = sum(au["D2_benign_rows_equal_to_attack_any_device"].values())
    put("nb_d2_rows", f"{d2}", d2, "results/step3b_audit_F100_clean.json → D2_benign_rows_equal_to_attack_any_device (sum)")
    d3 = list(au["D3_benign_within_dup_frac"].values())
    put("nb_d3_min", fmt(100 * min(d3), 2), 100 * min(d3), "results/step3b_audit_F100_clean.json → D3_benign_within_dup_frac (min ×100)")
    put("nb_d3_max", fmt(100 * max(d3), 1), 100 * max(d3), "results/step3b_audit_F100_clean.json → D3_benign_within_dup_frac (max ×100)")
    d4 = [v["eval_in_reserve_frac"] for v in au["D4_role_boundary_overlap"].values()]
    put("nb_d4_max", fmt(100 * max(d4), 1), 100 * max(d4),
        "results/step3b_audit_F100_clean.json → D4_role_boundary_overlap.*.eval_in_reserve_frac (max ×100)")
    d5 = list(au["D5_attack_unique_rows_shared_with_other_devices_frac"].values())
    put("nb_d5_min", fmt(100 * min(d5), 0), 100 * min(d5),
        "results/step3b_audit_F100_clean.json → D5_attack_unique_rows_shared_with_other_devices_frac (min ×100)")
    f3 = au["F3_z_extremes_over_630_S1_folds"]
    put("nb_f3_sets", "630", 630, "results/step3b_audit_F100_clean.json → F3_z_extremes_over_630_S1_folds (all 4-device training sets)")
    put("nb_f3_maxz", fmt(f3["max_abs_z"]["max"], 0), f3["max_abs_z"]["max"],
        "results/step3b_audit_F100_clean.json → F3_z_extremes_over_630_S1_folds.max_abs_z.max")
    put("nb_f3_rows10", fmt(100 * f3["frac_rows_any_gt10"]["median"], 1), 100 * f3["frac_rows_any_gt10"]["median"],
        "results/step3b_audit_F100_clean.json → F3_z_extremes_over_630_S1_folds.frac_rows_any_gt10.median ×100")
    put("nb_i1_med", fmt(au["I1_S1_fold_max_over_min_device_rows"]["median"], 1), au["I1_S1_fold_max_over_min_device_rows"]["median"],
        "results/step3b_audit_F100_clean.json → I1_S1_fold_max_over_min_device_rows.median")
    t1 = max(v["reserve_vs_eval"] for v in au["T1_within_device_meanKS"].values())
    assert au["T1_flag_drift_gt_median_between"] == [] and t1 < au["T2_median_between"]
    put("nb_t1_max", fmt(t1, 2), t1, "results/step3b_audit_F100_clean.json → T1_within_device_meanKS.*.reserve_vs_eval (max)")
    put("nb_t2_med", fmt(au["T2_median_between"], 2), au["T2_median_between"], "results/step3b_audit_F100_clean.json → T2_median_between")
    I = ua["integrity"]
    sk = sum(v["frames_skipped"] for v in I.values())
    put("un_skipped", f"{sk}", sk, "results/s4b_unsw_audit.json → integrity.*.frames_skipped (sum)")
    ex = [k_ for k_, v in I.items() if v["excluded_frames"]]
    put("un_excl_dev", f"{len(ex)}", len(ex), "results/s4b_unsw_audit.json → integrity.* with excluded_frames > 0")
    corr = {k_: v["vs_summary"]["frames"] + v["excluded_frames"] for k_, v in I.items()}
    summ = {k_: v["vs_summary"]["summary"] for k_, v in I.items()}
    bad = [k_ for k_ in I if abs(corr[k_] - summ[k_]) > 500]
    assert len(bad) == 2, bad
    a_, b_ = bad
    assert abs(corr[a_] - summ[b_]) <= 500 and abs(corr[b_] - summ[a_]) <= 500  # the official summary swapped these two counts
    summ[a_], summ[b_] = summ[b_], summ[a_]
    mx = max(abs(corr[k_] - summ[k_]) for k_ in I)
    put("un_sum_maxdiff", f"{mx}", mx,
        "results/s4b_unsw_audit.json → integrity.*.vs_summary (frames + excluded_frames − summary; the two swapped summary counts exchanged; max |diff|)")
    eir = ua["eval_in_reserve_frac"]
    tk = [k_ for k_, n_ in names_un.items() if n_ == "TPLinkCamera"][0]
    put("un_tplc_pct", fmt(100 * eir[tk], 2), 100 * eir[tk], "results/s4b_unsw_audit.json → eval_in_reserve_frac (TPLinkCamera ×100)")
    oth = max(v for k_, v in eir.items() if k_ != tk)
    put("un_eir_max_other", fmt(100 * oth, 2), 100 * oth, "results/s4b_unsw_audit.json → eval_in_reserve_frac (max of the other devices ×100)")
    const("eir_trigger", "5", 5, "amendments/amendment_04_2026-12-15.md", "below the 5% trigger")
    pm = max(v for n_, v in ua["top10_max_abs_F100"] if n_.endswith("_pcc"))
    put("un_pcc_max", sci(pm, 1), pm, "results/s4b_unsw_audit.json → top10_max_abs_F100 (max over *_pcc)")
    const("nb_pcc_max", "2.81", 2.81, "amendments/amendment_04_2026-12-15.md", "N-BaIoT's maximum is 2.81")
    co = ("RingDoorBell", "WithingsSmartScale", "TPLinkSmartPlug")
    assert "RingDoorBell, WithingsSmartScale and TPLinkSmartPlug" in (AMD / "amendment_04_2026-12-15.md").read_text()
    evc = [ad[k_]["eval"] for k_, n_ in names_un.items() if n_ in co]
    assert len(evc) == 3
    put("un_coarse_lo", fmt(min(evc) / 1000, 0), min(evc) / 1000, "results/s4b_unsw_audit.json → after_drop.eval (min of the 3 devices, thousands)")
    put("un_coarse_hi", fmt(max(evc) / 1000, 0), max(evc) / 1000, "results/s4b_unsw_audit.json → after_drop.eval (max of the 3 devices, thousands)")
    put("un_coarse_fa_lo", fmt(min(evc) * 0.001, 0), min(evc) * 0.001, "results/s4b_unsw_audit.json → after_drop.eval min × α (0.001)")
    put("un_coarse_fa_hi", fmt(max(evc) * 0.001, 0), max(evc) * 0.001, "results/s4b_unsw_audit.json → after_drop.eval max × α (0.001)")

    # ---------------- v6 additions (review round 5) ----------------
    for c, key in (("A4-T1000_dedup", "Tdd"), ("A4-T300_dedup", "T300dd"), ("A4-T100_dedup", "T100dd")):
        put(f"nb_S2_{key}_neg", s2[c]["n_negative"], int(s2[c]["n_negative"]),
            f"results/s6_nbaiot_contrasts.csv → F100,AE,S2,R1,1000,0.01,{c} n_negative")
    chk = J("checkpoints/step4b_check.json")["devices"]
    a04 = json.loads((CFG / "amendment_04.json").read_text())["pcc_report"]["threshold_abs"]
    put("pcc_thr", f"{a04:g}", a04, "configs/amendment_04.json → pcc_report.threshold_abs")
    pc = sorted(((v["pcc"]["rows_any_gt"], v["name"]) for v in chk.values()), reverse=True)
    put("un_pcc_share_max", fmt(100 * pc[0][0], 1), 100 * pc[0][0], "checkpoints/step4b_check.json → devices.*.pcc.rows_any_gt (max ×100)")
    put("un_pcc_share_dev", pc[0][1], None, "checkpoints/step4b_check.json → devices.*.name (device with the max share)")
    nz = sum(x > 0 for x, _ in pc)
    put("un_pcc_share_nonzero", f"{nz}", nz, "checkpoints/step4b_check.json → devices.*.pcc.rows_any_gt > 0 (count)")
    sk = [v["name"] for v in chk.values() if v["frames_skipped"]]
    tr = [v["name"] for v in chk.values() if v["truncated_tail"]]
    assert len(sk) == 1 and len(tr) == 1 and sum(v["frames_skipped"] for v in chk.values()) == NUM["un_skipped"]["raw"], (sk, tr)
    put("un_skip_dev", sk[0], None, "checkpoints/step4b_check.json → devices.* with frames_skipped > 0")
    put("un_trunc_dev", tr[0], None, "checkpoints/step4b_check.json → devices.* with truncated_tail")
    put("un_out_medD", fmt(100 * o["median_D"]), 100 * o["median_D"], "results/decision_unsw.json → outside_dependence_cluster.median_D ×100")
    sd = s6["R3_seeds"]
    assert all(v["decision"] == "supports" for v in sd.values()) and len(sd) == NUM["nb_seeds"]["raw"]
    put("nb_seed_supports", f"{len(sd)}", len(sd), "results/s6_nbaiot.json → R3_seeds.*.decision == supports (count)")
    assert "NestProtect" in (AMD / "amendment_05_2026-12-15.md").read_text() and "22,987 eval rows" in (AMD / "amendment_05_2026-12-15.md").read_text()
    co4 = ("RingDoorBell", "WithingsSmartScale", "TPLinkSmartPlug", "NestProtect")
    ev4 = [ad[k_]["eval"] for k_, n_ in names_un.items() if n_ in co4]
    assert len(ev4) == 4 and max(ev4) == max(evc)
    put("un_coarse4_lo", fmt(min(ev4) / 1000, 0), min(ev4) / 1000, "results/s4b_unsw_audit.json → after_drop.eval (min of the 4 devices, thousands)")
    put("un_coarse4_fa_lo", fmt(min(ev4) * 0.001, 0), min(ev4) * 0.001, "results/s4b_unsw_audit.json → after_drop.eval min of the 4 devices × α (0.001)")
    shr = ua["shared_rows"]["per_feature_set"]["F100"]["rows"]
    put("un_shared_max", f"{max(shr.values()):,}", max(shr.values()), "results/s4b_unsw_audit.json → shared_rows.per_feature_set.F100.rows (max)")
    put("un_capped_models", f"{ce['n_capped_by_fset']['F100']}", ce["n_capped_by_fset"]["F100"], "results/s6_posthoc.json → unsw.capped_exclusion.n_capped_by_fset.F100")
    put("un_capped_medD", fmt(100 * ce["median"]), 100 * ce["median"], "results/s6_posthoc.json → unsw.capped_exclusion.median ×100")
    put("un_capped_p", pval(ce["p_exact_nominal"]), ce["p_exact_nominal"], "results/s6_posthoc.json → unsw.capped_exclusion.p_exact_nominal")
    assert ce["amendment02_rule_descriptive"] == "replicates"
    for ds, key in (("nb", "nbaiot"), ("un", "unsw")):
        sm = ph[key]["symmetric_A4_minus_C4"]["median"]
        put(f"{ds}_sym_med", fmt(sm, 2), sm, f"results/s6_posthoc.json → {key}.symmetric_A4_minus_C4.median")
    wi = mc["devices_within_2se"]
    assert len(wi) == NUM["un_n"]["raw"] - NUM["un_mc_beyond2se"]["raw"] == 2
    put("un_mc_within_a", names_un[wi[0]], None, "results/s6_posthoc.json → unsw.mc_noise.devices_within_2se[0] → s4b_unsw_audit.json devices")
    put("un_mc_within_b", names_un[wi[1]], None, "results/s6_posthoc.json → unsw.mc_noise.devices_within_2se[1] → s4b_unsw_audit.json devices")

    # ---------------- ieee_v7 additions (computing cost, S3) ----------------
    sys.path.insert(0, str(STUDY / "src"))
    import common as CM  # noqa: E402
    import ae as AEM  # noqa: E402
    n_in = len(CM.FEATURE_SETS["F100"])
    assert n_in == 115 - NUM["hhjit_cols"]["raw"], n_in
    n_par = sum(p.numel() for p in AEM.AE(n_in).parameters())
    put("ae_n_in", str(n_in), n_in, "src/common.py → FEATURE_SETS['F100'] (data/processed/manifest.json features minus HH_jit)")
    put("ae_params", fmt(n_par, 0), n_par, "src/ae.py → AE(n_in=F100 size): sum of parameter counts (weights and biases)")
    put("ae_kb", fmt(n_par * 4 / 1024, 0), n_par * 4 / 1024, "src/ae.py → ae_params × 4 bytes (float32) / 1024")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        sys.exit(f"{OUT.name} exists: never overwrite; make v7")
    OUT.write_text(json.dumps(NUM, indent=1, ensure_ascii=False, default=float))
    print(f"wrote {len(NUM)} numbers to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
