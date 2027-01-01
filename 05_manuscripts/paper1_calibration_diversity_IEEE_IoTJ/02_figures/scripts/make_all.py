"""Make every Paper 1 figure and write 02_figures/figure_check.json.

Run: .venv/bin/python -I 05_manuscripts/paper1_calibration_diversity/02_figures/scripts/make_all.py [--inspected Fig1,Fig2,...]
Build first (figure_check.json then says passed: false). After looking at every PNG, run again with
--inspected Fig1,Fig2,... : it checks each PNG is byte-identical to its build record and marks figure_check passed.
Outputs are versioned per figure (VERSIONS); an existing version is never rebuilt: its record is reused from figure_check.json
after checking that its PNG is unchanged. Old figure_check/figure_values files go to 02_figures/_superseded/checks/.
"""
import argparse
import datetime
import shutil
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figlib as F  # noqa: E402
import paperdata as D  # noqa: E402

# v1 (layout errors): _superseded/2026-12-15_figures_v1_layout_errors/. Fig1 v3 (2026-12-16): style of the user's sample papers.
VERSIONS = {"Fig1_study_design": "v3", "Fig2_false_alarm_rates": "v2", "Fig3_per_device_difference": "v2", "Fig4_robustness_grid": "v5"}  # Fig4 v3: note "primary setting"; v4: § marks cells with < 500 C4 draws (A03 §3(e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspected", default="", help="sign-off mode: figures looked at by eye; no rebuild")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    if args.inspected:
        return sign_off(args.inspected)
    import fig_design_v3
    import fig_results as R
    figs = {"Fig1_study_design": fig_design_v3.fig1, "Fig2_false_alarm_rates": R.fig2,
            "Fig3_per_device_difference": R.fig3, "Fig4_robustness_grid": R.fig4}
    only = [s for s in args.only.split(",") if s]
    recs, values = [], {}
    old_chk = D.FIGDIR / "figure_check.json"
    old_recs = {r["figure"]: r for r in json.loads(old_chk.read_text())["figures"]} if old_chk.exists() else {}
    old_vals = json.loads((D.FIGDIR / "figure_values.json").read_text())["values"] if (D.FIGDIR / "figure_values.json").exists() else {}
    for name, fn in figs.items():
        stem = D.FIGDIR / f"{name}_{VERSIONS[name]}"
        if only and not any(name.startswith(o) for o in only):
            continue
        if stem.with_suffix(".pdf").exists():
            r = old_recs.get(stem.name)
            if r is None or r.get("png_sha256") != sha(stem.with_suffix(".png")):
                sys.exit(f"{stem.name} exists but has no matching record: never overwrite; bump its version")
            recs.append(r)
            values[name] = old_vals.get(name)
            print(name, "reused", VERSIONS[name])
            continue
        pre, vals = fn(stem)
        recs.append(F.check_saved(stem, pre=pre))
        recs[-1]["png_sha256"] = sha(stem.with_suffix(".png"))
        values[name] = vals
        r = recs[-1]
        print(name, r["passed"], r["problems"], f"{r['width_mm']}x{r['height_mm']} mm, min font {r['min_font_pt']}")
    if not only:
        backup(D.FIGDIR / "figure_check.json")
        backup(D.FIGDIR / "figure_values.json")
        ok = F.write_check(recs, D.FIGDIR / "figure_check.json", set())  # passes only after sign_off
        (D.FIGDIR / "figure_values.json").write_text(json.dumps({"versions": VERSIONS, "sources": D.sources(), "values": values},
                                                                indent=1, default=float))
        print("figure_check passed:", ok)


def backup(path):
    if path.exists():
        dest = D.FIGDIR / "_superseded" / "checks"
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest / f"{path.stem}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}{path.suffix}")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sign_off(names):
    """Record which figures were looked at by eye. Refuses if a PNG changed after the build that measured it."""
    chk = json.loads((D.FIGDIR / "figure_check.json").read_text())
    recs = chk["figures"]
    for r in recs:
        if sha(D.FIGDIR / f"{r['figure']}.png") != r["png_sha256"]:
            sys.exit(f"{r['figure']}.png changed after its build record: rebuild, look again, then sign off")
    inspected = {f"{n}_{VERSIONS[n]}" for s in names.split(",") if s for n in VERSIONS if n.startswith(s)}
    backup(D.FIGDIR / "figure_check.json")
    ok = F.write_check(recs, D.FIGDIR / "figure_check.json", inspected)
    print("figure_check passed:", ok, "| inspected:", sorted(inspected))


if __name__ == "__main__":
    main()
