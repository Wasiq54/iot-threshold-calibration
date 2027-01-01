"""ieee_v9 (2026-12-31): ieee_v8 plus seed_model, seed_boot, rec_cap (review of v7). Output numbers_ieee_v9.json. Earlier docstring follows.
ieee_v8 (2026-12-31): TMLR make_numbers_v8.py on top of make_numbers_ieee_v7.py, plus weights_n (amendment 10). Output numbers/numbers_ieee_v8.json. Earlier docstring follows.
numbers_v8.json = every numbers_v6 key, regenerated unchanged by make_numbers_v6.py, plus the amendment 09 keys and the round-9 review keys (2026-12-28).
Reads results/s10_level.json. Never overwrites. Run: .venv/bin/python -I <this file>"""
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "numbers" / "numbers_ieee_v9.json"


def main():
    sp = importlib.util.spec_from_file_location("v6", HERE / "make_numbers_ieee_v7.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    real_root = m.ROOT
    with tempfile.TemporaryDirectory() as t:
        m.OUT, m.ROOT = Path(t) / "n.json", Path(t)
        m.main()
    m.ROOT = real_root
    src = "results/s10_level.json"
    o = m.J(src)
    P = m.put
    g = o["grid"]
    P("lv_grid_n", str(len(g)), len(g), f"{src} → grid (length)")
    P("lv_grid_lo", "0.01", g[0], f"{src} → grid[0]")
    P("lv_grid_hi", "100", g[-1], f"{src} → grid[-1]")
    P("lv_wide_k", "20", 20, "configs/amendment_02.json → 25 devices minus the held-out and 4 training devices")
    for s, ds in (("nb", "N-BaIoT"), ("un", "UNSW")):
        r = o[ds]
        for a in ("A4", "C4", "k1"):
            for lab in ("c1", "own"):
                x, k = r["arms"][f"{a}_{lab}"], f"{ds}.arms.{a}_{lab}"
                P(f"{s}_lv_{a}_{lab}_err", m.fmt(x["median_error"], 2), x["median_error"], f"{src} → {k}.median_error")
                P(f"{s}_lv_{a}_{lab}_fpr", m.fmt(100 * x["median_mean_fpr"]), 100 * x["median_mean_fpr"], f"{src} → {k}.median_mean_fpr ×100")
                if lab == "own":
                    P(f"{s}_lv_{a}_cmin", m.fmt(min(x["c"]), 2), min(x["c"]), f"{src} → {k}.c (min)")
                    P(f"{s}_lv_{a}_cmax", m.fmt(max(x["c"]), 2), max(x["c"]), f"{src} → {k}.c (max)")
        for key, name in (("A1", "A1_A4own_vs_C4own"), ("A2", "A2_A4c1_vs_C4own"), ("A3", "A3_A4own_vs_k1own"), ("A3p", "A3_A4c1_vs_k1own")):
            x = r[name]
            P(f"{s}_lv_{key}_neg", str(x["lower"]), x["lower"], f"{src} → {ds}.{name}.lower")
            P(f"{s}_lv_{key}_med", m.fmt(x["median"], 2), x["median"], f"{src} → {ds}.{name}.median")
            P(f"{s}_lv_{key}_lo", m.fmt(x["ci"][0], 2), x["ci"][0], f"{src} → {ds}.{name}.ci[0]")
            P(f"{s}_lv_{key}_hi", m.fmt(x["ci"][1], 2), x["ci"][1], f"{src} → {ds}.{name}.ci[1]")
            if key in ("A1", "A2"):
                P(f"{s}_lv_{key}_p", m.pval(x["p_less"]), x["p_less"], f"{src} → {ds}.{name}.p_less")
        for b in ("B1", "B2", "B3"):
            if b in r:
                P(f"{s}_lv_{b}_err", m.fmt(r[b]["median_error"], 2), r[b]["median_error"], f"{src} → {ds}.{b}.median_error")
                P(f"{s}_lv_{b}_fpr", m.fmt(100 * r[b]["median_mean_fpr"]), 100 * r[b]["median_mean_fpr"], f"{src} → {ds}.{b}.median_mean_fpr ×100")
                P(f"{s}_lv_{b}_A4lower", str(r[b]["A4_vs"]["lower"]), r[b]["A4_vs"]["lower"], f"{src} → {ds}.{b}.A4_vs.lower")
        P(f"{s}_never_err", m.fmt(r["never_alarm_median_error"], 2), r["never_alarm_median_error"], f"{src} → {ds}.never_alarm_median_error")
        P(f"{s}_never_better", str(r["never_alarm_lower_abs_error_than_A4"]), r["never_alarm_lower_abs_error_than_A4"], f"{src} → {ds}.never_alarm_lower_abs_error_than_A4")

    # round-9 review keys
    pdv = "results/s10_per_device.csv"
    T = pd.read_csv(m.STUDY / pdv)
    dr = {"nb": ("results/step5_draws.csv.gz", dict(variant="F100", model="AE", scen="S1")), "un": ("results/s6_unsw_draws.csv.gz", dict(fset="F100"))}
    for s, ds in (("nb", "N-BaIoT"), ("un", "UNSW")):
        E = T[T.dataset == ds].pivot(index="device", columns=["arm", "level"], values="error")
        for a in ("A4", "C4"):
            v = int((E[a, "own"] < E[a, "c1"]).sum())
            P(f"{s}_lv_{a}_adjbetter", str(v), v, f"{pdv} → {ds}, {a}: devices with adjusted error < unadjusted error")
        D = E["B1", "c1"] - E["B2", "c1"]
        P(f"{s}_lv_B12_neg", str(int((D < 0).sum())), int((D < 0).sum()), f"{pdv} → {ds}: devices with B1 error < B2 error")
        P(f"{s}_lv_B12_med", m.fmt(D.median(), 2), float(D.median()), f"{pdv} → {ds}: median of B1 minus B2 error")
        f, q = dr[s]
        x = pd.read_csv(m.STUDY / f, low_memory=False)
        for c, v in q.items():
            x = x[x[c] == v]
        x = x[(x.N == 1000) & (x.alpha == 0.01) & (x.rule == "R1") & x.eligible.astype(bool)]
        ab = (x.fpr - 0.01).abs().groupby([x.arm, x.k, x.d]).mean() > 0.01
        for lab, key in (("C4", ("C", 4)), ("k1", ("base", 1)), ("T1000", ("T", 1000))):
            v = int(ab[key].sum())
            P(f"{s}_never_better_{lab}", str(v), v, f"{f} → {lab}: devices with mean |FPR − α| > α")
        for a in ("A4", "C4", "k1"):
            for lab in ("c1", "own"):
                z, k = o[ds]["arms"][f"{a}_{lab}"], f"{ds}.arms.{a}_{lab}"
                P(f"{s}_lp_{a}_{lab}_lo", m.fmt(100 * z["median_share_below_half"], 0), 100 * z["median_share_below_half"], f"{src} → {k}.median_share_below_half ×100")
                P(f"{s}_lp_{a}_{lab}_hi", m.fmt(100 * z["median_share_above_2a"], 0), 100 * z["median_share_above_2a"], f"{src} → {k}.median_share_above_2a ×100")
                P(f"{s}_lp_{a}_{lab}_abs", m.fmt(z["median_abs_err_pp"]), z["median_abs_err_pp"], f"{src} → {k}.median_abs_err_pp")
                if s == "nb":
                    for fam in ("gafgyt", "mirai"):
                        P(f"nb_lp_{a}_{lab}_{fam}", m.fmt(100 * z[f"median_recall_{fam}"]), 100 * z[f"median_recall_{fam}"], f"{src} → {k}.median_recall_{fam} ×100")
    a10 = "amendments/amendment_10_2026-12-31.md"
    assert "= 594." in (m.STUDY / a10).read_text()
    c = (m.STUDY / "src/common.py").read_text()
    assert "SEED_MODEL = 7\n" in c and "SEED_BOOT = 13\n" in c and "cap=200_000" in (m.STUDY / "src/folds.py").read_text()
    P("seed_model", "7", 7, "src/common.py → SEED_MODEL")
    P("seed_boot", "13", 13, "src/common.py → SEED_BOOT")
    P("rec_cap", "200,000", 200000, "src/folds.py → recall_index cap")
    P("weights_n", "594", 594, f"{a10} → models of the main setting (98 + 496)")
    assert o["overall"] == "not claimed" and o["UNSW"]["A1_A4own_vs_C4own"]["decision"] == "diversity helps" and o["N-BaIoT"]["A1_A4own_vs_C4own"]["decision"] == "not shown"
    if OUT.exists():
        sys.exit(f"{OUT} exists: never overwrite")
    OUT.write_text(json.dumps(m.NUM, indent=1, ensure_ascii=False, default=float))
    print("wrote", len(m.NUM))


if __name__ == "__main__":
    main()
