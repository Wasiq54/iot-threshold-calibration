"""Paper 1 tables (v1, 2026-12-16): LaTeX (booktabs) + CSV, built ONLY from 01_manuscript/numbers/numbers_v1.json,
so every table value is the same rounded string as in the text. Never overwrites (bump the version).
Run: .venv/bin/python -I <this file>
"""
import csv
import json
import re
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[2]
NUM = json.loads((PAPER / "01_manuscript" / "numbers" / "numbers_v6.json").read_text())  # v2: review round 1
OUT = PAPER / "03_tables"
V = "v6"


def v(key):
    return NUM[key]["value"]


def plain(s):
    """LaTeX cell -> plain CSV text (true minus kept; hyphens in names untouched)."""
    s = re.sub(r"\\ensuremath\{([0-9.]+)\\times 10\^\{(-?\d+)\}\}", lambda m: f"{m.group(1)}e{m.group(2).replace('-', '−')}", s)
    s = s.replace("\\ensuremath{-}", "−").replace("{=}", "=").replace("\\%", "%")
    return s.replace("$", "").replace("\\alpha", "α").replace("D_d", "D_d")


def write(name, tex, rows):
    stem = OUT / f"{name}_{V}"
    for ext in (".tex", ".csv"):
        if stem.with_suffix(ext).exists():
            sys.exit(f"{stem.name}{ext} exists: never overwrite")
    stem.with_suffix(".tex").write_text(tex)
    with open(stem.with_suffix(".csv"), "w", newline="") as f:
        csv.writer(f).writerows([[plain(c) for c in r] for r in rows])


def table_contrasts():
    hdr = ["Contrast", "Dataset", "Devices with $D_d<0$", "Median $D_d$ (pp)", "One-sided $p$"]
    rows = [
        ["A4 vs C4 (primary)", "N-BaIoT", f"{v('nb_neg')}/{v('nb_n')}", f"{v('nb_medD')} [{v('nb_ciLo')}, {v('nb_ciHi')}]", v("nb_p")],
        ["", "UNSW-IoTraffic", f"{v('un_neg')}/{v('un_n')}", f"{v('un_medD')} [{v('un_ciLo')}, {v('un_ciHi')}]", v("un_p")],
        ["A4 vs $k{=}1$ baseline", "N-BaIoT", f"{v('nb_base_neg')}/{v('nb_base_n')}", v("nb_base_medD"), v("nb_base_p")],
        ["", "UNSW-IoTraffic", f"{v('un_base_neg')}/{v('un_base_n')}", v("un_base_medD"), v("un_base_p")],
        ["A2 vs C2", "N-BaIoT", f"{v('nb_A2C2_neg')}/{v('nb_A2C2_n')}", v("nb_A2C2_medD"), v("nb_A2C2_p")],
        ["", "UNSW-IoTraffic", f"{v('un_A2C2_neg')}/{v('un_A2C2_n')}", v("un_A2C2_medD"), v("un_A2C2_p")],
        ["A4 vs T1000 (target data)", "N-BaIoT", f"{v('nb_T1000_neg')}/{v('nb_T1000_n')}", v("nb_T1000_medD"), v("nb_T1000_p")],
        ["", "UNSW-IoTraffic", f"{v('un_T1000_neg')}/{v('un_T1000_n')}", v("un_T1000_medD"), v("un_T1000_p")],
        ["A4 vs T1000, dedup-T", "N-BaIoT", f"{v('nb_Tdd_neg')}/{v('nb_Tdd_n')}", v("nb_Tdd_medD"), v("nb_Tdd_p")],
        ["A4 vs T300", "N-BaIoT", f"{v('nb_T300_neg')}/{v('nb_T300_n')}", v("nb_T300_medD"), v("nb_T300_p")],
        ["", "UNSW-IoTraffic", f"{v('un_T300_neg')}/{v('un_T300_n')}", v("un_T300_medD"), v("un_T300_p")],
        ["A4 vs T300, dedup-T", "N-BaIoT", f"{v('nb_T300dd_neg')}/{v('nb_T300dd_n')}", v("nb_T300dd_medD"), v("nb_T300dd_p")],
        ["A4 vs T100", "N-BaIoT", f"{v('nb_T100_neg')}/{v('nb_T100_n')}", v("nb_T100_medD"), v("nb_T100_p")],
        ["", "UNSW-IoTraffic", f"{v('un_T100_neg')}/{v('un_T100_n')}", v("un_T100_medD"), v("un_T100_p")],
        ["A4 vs T100, dedup-T", "N-BaIoT", f"{v('nb_T100dd_neg')}/{v('nb_T100dd_n')}", v("nb_T100dd_medD"), v("nb_T100dd_p")],
    ]
    body = "\n".join(" & ".join(r) + " \\\\" + ("\n\\addlinespace" if i in (1, 3, 5, 7, 8, 10) else "") for i, r in enumerate(rows))
    tex = ("\\begin{tabular}{llccc}\n\\toprule\n" + " & ".join(hdr) + " \\\\\n\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}\n")
    write("Table2_contrasts", tex, [hdr] + rows)


def table_profile():
    arms = [("base1", "$k{=}1$ baseline"), ("C4", "C4"), ("A4", "A4"), ("T100", "T100"), ("T300", "T300"), ("T1000", "T1000")]
    hdr = ["Arm", "N-BaIoT: mean FPR (\\%)", "N-BaIoT: draws with FPR $<\\alpha/2$ (\\%)", "N-BaIoT: draws with FPR $>2\\alpha$ (\\%)",
           "UNSW: mean FPR (\\%)", "UNSW: draws with FPR $<\\alpha/2$ (\\%)", "UNSW: draws with FPR $>2\\alpha$ (\\%)"]
    rows = [[lab, v(f"nb_fpr_{a}"), v(f"nb_underhalf_{a}"), v(f"nb_over2a_{a}"), v(f"un_fpr_{a}"), v(f"un_underhalf_{a}"),
             v(f"un_over2a_{a}")] for a, lab in arms]
    head = ("& \\multicolumn{3}{c}{N-BaIoT (" + v("nb_n") + " devices)} & \\multicolumn{3}{c}{UNSW-IoTraffic (" + v("un_n") +
            " devices)} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n"
            "& mean & \\multicolumn{2}{c}{share of draws (\\%)} & mean & \\multicolumn{2}{c}{share of draws (\\%)} \\\\\n"
            "Arm & FPR (\\%) & $<\\alpha/2$ & $>2\\alpha$ & FPR (\\%) & $<\\alpha/2$ & $>2\\alpha$ \\\\")
    body = "\n".join(" & ".join(r) + " \\\\" for r in rows)
    tex = "\\begin{tabular}{lcccccc}\n\\toprule\n" + head + "\n\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}\n"
    write("Table3_fpr_profile", tex, [hdr] + rows)


def table_nbaiot_devices():
    hdr = ["Device", "Normal rows (cleaned)", "Pipeline check AUC"]
    rows = [[f"{d}", v(f"nb_rows_dev{d}"), v(f"nb_auc_dev{d}")] for d in range(1, int(NUM["nb_devices"]["raw"]) + 1)]
    body = "\n".join(" & ".join(r) + " \\\\" for r in rows)
    tex = "\\begin{tabular}{ccc}\n\\toprule\n" + " & ".join(hdr) + " \\\\\n\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}\n"
    write("TableA1_nbaiot_devices", tex, [hdr] + rows)


if __name__ == "__main__":
    table_contrasts()
    table_profile()
    table_nbaiot_devices()
    print(sorted(p.name for p in OUT.glob(f"*_{V}.*")))
