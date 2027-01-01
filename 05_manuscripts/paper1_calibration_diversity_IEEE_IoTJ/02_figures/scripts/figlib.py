"""House style and checks for Paper 1 figures (tested by tests/test_s8.py, written first).

- Widths: at most the TMLR text width (6.5 in = 165.1 mm), so figures are never scaled down in the PDF.
- Fonts: one sans-serif family, >= 8 pt at print size, embedded as TrueType (fonttype 42).
- Output: vector PDF + PNG and TIFF at 600 dpi.
- Palette: the dataviz reference palette, validated (light mode: ALL CHECKS PASS; contrast WARN relieved by direct labels).
"""
import json
import re
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

TEXTWIDTH_MM = 165.1
MM = 1 / 25.4
PALETTE = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "yellow": "#f2a600",
           "darkgray": "#4d4d4d", "lightgray": "#9e9e9e", "ink": "#191919", "ink2": "#555555", "grid": "#e8e8e8"}
CATEGORICAL_ORDER = ["blue", "orange", "aqua", "yellow"]
ARM_COLOUR = {"A": PALETTE["blue"], "C": PALETTE["orange"], "T": PALETTE["darkgray"], "base": PALETTE["lightgray"]}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.edgecolor": PALETTE["ink2"],
    "axes.labelcolor": PALETTE["ink"], "xtick.color": PALETTE["ink2"], "ytick.color": PALETTE["ink2"],
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "normal",
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold", "mathtext.fallback": "cm", "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600, "figure.dpi": 150, "axes.unicode_minus": True})


def size_mm(w, h):
    return (w * MM, h * MM)


def panel_letter(ax, s, dx=-24, dy=8):
    ax.annotate(s, xy=(0, 1), xycoords="axes fraction", xytext=(dx, dy), textcoords="offset points",
                fontsize=10, fontweight="bold", va="bottom", ha="left", color=PALETTE["ink"])


def min_font_pt(fig):
    """Smallest font size among visible, non-empty text in the figure (ticks, labels, titles, legends, annotations)."""
    fig.canvas.draw()
    sizes = [t.get_fontsize() for t in fig.findobj(matplotlib.text.Text)
             if t.get_visible() and t.get_text().strip() and t.get_alpha() != 0]
    return float(min(sizes)) if sizes else float("inf")


def save(fig, stem):
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    out = {"pdf": stem.with_suffix(".pdf"), "png": stem.with_suffix(".png"), "tiff": stem.with_suffix(".tiff")}
    fig.savefig(out["pdf"])
    fig.savefig(out["png"], dpi=600)
    fig.savefig(out["tiff"], dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    return {k: str(v) for k, v in out.items()}


def _pdf_size_mm(pdf):
    txt = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout
    m = re.search(r"Page size:\s+([\d.]+) x ([\d.]+) pts", txt)
    return float(m.group(1)) / 72 * 25.4, float(m.group(2)) / 72 * 25.4


def _fonts_embedded(pdf):
    lines = subprocess.run(["pdffonts", str(pdf)], capture_output=True, text=True).stdout.splitlines()[2:]
    return bool(lines) and all(ln.split()[-5] == "yes" for ln in lines if ln.strip())


def _dpi(path):
    with Image.open(path) as im:
        d = im.info.get("dpi")
    return int(round(d[0])) if d else None


def _undrawn_tick_labels(fig):
    """Tick labels whose tick lies outside the axis view range: matplotlib keeps them visible but never draws them."""
    skip = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            eps = 1e-9 * max(abs(hi - lo), 1e-300)
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                loc = tick.get_loc()
                if loc is None or not (lo - eps <= loc <= hi + eps):
                    skip.update({id(tick.label1), id(tick.label2)})
    return skip


def _texts(fig):
    skip = _undrawn_tick_labels(fig)
    return [t for t in fig.findobj(matplotlib.text.Text)
            if t.get_visible() and t.get_text().strip() and t.get_alpha() != 0 and id(t) not in skip]


def _label(t):
    return t.get_text().strip().replace("\n", " ")[:40]


def finish(fig, stem, boxes=(), tol_px=0.5):
    """Measure the drawn figure, then save it. boxes: (text, ax, (x0, y0, x1, y1) in data units) that must hold the text."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    items = [(t, t.get_window_extent(r)) for t in _texts(fig)]
    fb = fig.bbox
    overlaps, outside = [], []
    for i, (t1, b1) in enumerate(items):
        if b1.x0 < fb.x0 - tol_px or b1.y0 < fb.y0 - tol_px or b1.x1 > fb.x1 + tol_px or b1.y1 > fb.y1 + tol_px:
            outside.append(_label(t1))
        for t2, b2 in items[i + 1:]:
            w = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
            h = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
            if w > tol_px and h > tol_px:
                overlaps.append(f"{_label(t1)} <-> {_label(t2)}")
    outside_box = []
    for t, ax, (x0, y0, x1, y1) in boxes:
        tb = t.get_window_extent(r)
        (X0, Y0), (X1, Y1) = ax.transData.transform([(x0, y0), (x1, y1)])
        if tb.x0 < X0 - tol_px or tb.y0 < Y0 - tol_px or tb.x1 > X1 + tol_px or tb.y1 > Y1 + tol_px:
            outside_box.append(_label(t))
    pre = {"min_font_pt": min_font_pt(fig), "overlaps": overlaps, "outside": outside, "outside_box": outside_box}
    save(fig, stem)
    return pre


def check_saved(stem, min_font=None, max_width_mm=TEXTWIDTH_MM, min_font_required=8.0, pre=None):
    stem = Path(stem)
    if pre is not None:
        min_font = pre["min_font_pt"]
    w, h = _pdf_size_mm(stem.with_suffix(".pdf"))
    rec = {"figure": stem.name, "width_mm": round(w, 2), "height_mm": round(h, 2),
           "png_dpi": _dpi(stem.with_suffix(".png")), "tiff_dpi": _dpi(stem.with_suffix(".tiff")),
           "fonts_embedded": _fonts_embedded(stem.with_suffix(".pdf")), "min_font_pt": min_font}
    problems = []
    if w > max_width_mm + 0.5:
        problems.append(f"width {w:.1f} mm > {max_width_mm} mm")
    if rec["png_dpi"] != 600 or rec["tiff_dpi"] != 600:
        problems.append("raster dpi is not 600")
    if not rec["fonts_embedded"]:
        problems.append("fonts not embedded")
    if min_font < min_font_required - 1e-9:
        problems.append(f"font {min_font} pt < {min_font_required} pt")
    if pre is not None:
        rec.update({k: pre[k] for k in ("overlaps", "outside", "outside_box")})
        problems += [f"text overlap: {x}" for x in pre["overlaps"]] + [f"text outside figure: {x}" for x in pre["outside"]]
        problems += [f"text outside its box: {x}" for x in pre["outside_box"]]
    rec["problems"], rec["passed"] = problems, not problems
    return rec


def write_check(records, path, inspected):
    """figure_check.json: every figure must pass, include the layout checks, and have been inspected as a rendered image."""
    ok = all(r["passed"] and "overlaps" in r for r in records) and all(r["figure"] in inspected for r in records)
    Path(path).write_text(json.dumps({"passed": ok, "figures": records, "inspected_by_eye": sorted(inspected)}, indent=1))
    return ok
