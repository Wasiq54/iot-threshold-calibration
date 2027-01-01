"""Read-only loaders for the study results used by the Paper 1 figures. Paths point at the real study folder
(not through the 10_analysis_scripts_logs_results shortcut)."""
import json
from pathlib import Path

import pandas as pd

PAPER = Path(__file__).resolve().parents[2]
ROOT = PAPER.parents[1]
STUDY = ROOT / "04_studies" / "2026-12_nbaiot_calibration"
RES = STUDY / "results"
FIGDIR = PAPER / "02_figures"


def _j(name):
    return json.loads((RES / name).read_text())


def decision(ds):
    return _j("decision.json" if ds == "nbaiot" else "decision_unsw.json")


def posthoc():
    return _j("s6_posthoc.json")


def s6_nbaiot():
    return _j("s6_nbaiot.json")


def mc_se(ds):
    if ds == "nbaiot":
        return s6_nbaiot()["g_mc_se"]
    return {k: v["mc_se"] for k, v in decision("unsw")["secondary_descriptive"]["partition_level"].items()}


def primary_summary(ds):
    """Per-device rows of the primary setting (F100, AE, R1, N = 1000, alpha = 0.01; N-BaIoT scenario S1)."""
    if ds == "nbaiot":
        t = pd.read_csv(RES / "step5_summary.csv")
        return t[(t.variant == "F100") & (t.model == "AE") & (t.scen == "S1") & (t.rule == "R1") & (t.N == 1000) & (t.alpha == 0.01)]
    t = pd.read_csv(RES / "s6_unsw_summary.csv")
    return t[(t.fset == "F100") & (t.rule == "R1") & (t.N == 1000) & (t.alpha == 0.01)]


def sources():
    return {p.name: str(p.relative_to(ROOT)) for p in (RES / "decision.json", RES / "decision_unsw.json", RES / "s6_posthoc.json",
                                                      RES / "s6_nbaiot.json", RES / "step5_summary.csv", RES / "s6_unsw_summary.csv")}
