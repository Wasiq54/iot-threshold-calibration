"""Paper 1 result figures (v2, 2026-12-15). Every value is read from the study's result files.

Fig2: mean false-alarm rate on each held-out device, per calibration arm (log scale), medians, alpha line.
Fig3: per-device D_d = mean|FPR-a|(A4) - mean|FPR-a|(C4) with +-2 Monte Carlo SE, median and bootstrap 95% CI.
Fig4: robustness grid: median D over devices and the count of devices with D < 0, in every pre-registered setting.
v2 fixes (seen on the v1 renders): alpha label on the line, panel title into the next panel letter, coloured text,
overlapping column headers, clipped row labels, unequal cell heights.
"""
import json
import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

import figlib as F
import paperdata as D

C = F.PALETTE
TITLE = {"nbaiot": "N-BaIoT (9 devices)", "unsw": "UNSW-IoTraffic (25 devices)"}
ARMS = [("base", 1, "k = 1\nbaseline"), ("C", 4, "C4\n1 device,\n4 segments"), ("A", 4, "A4\n4 devices"),
        ("T", 1000, "T1000\ntarget\nreserve")]
WHITE_BOX = dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.9)


def fig2(stem):
    fig, axes = plt.subplots(1, 2, figsize=F.size_mm(F.TEXTWIDTH_MM, 72), sharey=True)
    out = {}
    for ax, ds in zip(axes, ("nbaiot", "unsw")):
        wide = D.primary_summary(ds).pivot_table(index="d", columns=["arm", "k"], values="mean_fpr")
        Y = 100 * wide[[(a, k) for a, k, _ in ARMS]].to_numpy()
        assert Y.min() > 0.002 and Y.max() < 80, "value outside the axis range"
        jit = np.random.default_rng(0).uniform(-0.12, 0.12, size=Y.shape[0])
        for row, j in zip(Y, jit):
            ax.plot(np.arange(4) + j, row, color="#dadada", linewidth=0.45, zorder=1)
        meds = {}
        for i, (a, k, _) in enumerate(ARMS):
            ax.scatter(i + jit, Y[:, i], s=10, color=F.ARM_COLOUR[a], edgecolors="white", linewidths=0.35, zorder=3)
            m = float(np.median(Y[:, i]))
            meds[f"{a}{k}"] = m
            ax.plot([i - 0.27, i + 0.27], [m, m], color=C["ink"], linewidth=1.3, zorder=4, solid_capstyle="butt")
            ax.text(i + 0.31, m, f"{m:.1f}%", va="center", ha="left", fontsize=8, color=C["ink"], zorder=5, bbox=WHITE_BOX)
        out[ds] = meds
        ax.axhline(1.0, color=C["ink"], linestyle=(0, (4, 2)), linewidth=0.7, zorder=2)
        ax.set_yscale("log")
        ax.set_ylim(0.002, 80)
        ax.yaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "α = 1%" if v == 1 else f"{v:g}%"))
        ax.set_xticks(range(4), [lab for _, _, lab in ARMS])
        ax.set_xlim(-0.5, 3.9)
        ax.yaxis.grid(True, color=C["grid"], linewidth=0.5)
        ax.set_axisbelow(True)
        ax.set_title(TITLE[ds], color=C["ink"])
    axes[0].set_ylabel("Mean false-alarm rate on the\nheld-out device (log scale)")
    F.panel_letter(axes[0], "a", dx=-40)
    F.panel_letter(axes[1], "b", dx=-14)
    fig.tight_layout(w_pad=1.5)
    return F.finish(fig, stem), out


def fig3(stem):
    fig, axes = plt.subplots(1, 2, figsize=F.size_mm(F.TEXTWIDTH_MM, 70), gridspec_kw={"width_ratios": [9, 25]}, sharey=True)
    out = {}
    for ax, ds in zip(axes, ("nbaiot", "unsw")):
        dec, se_d = D.decision(ds), D.mc_se(ds)
        keys = sorted(dec["D_d"], key=lambda k: dec["D_d"][k])
        d = np.array([100 * dec["D_d"][k] for k in keys])
        se = np.array([100 * se_d[k] for k in keys])
        lo, hi = (100 * v for v in dec["boot95_CI_median_D"])
        medv = 100 * dec["median_D"]
        assert (d - 2 * se).min() > -26 and (d + 2 * se).max() < 4, "error bar outside the axis range"
        x = np.arange(1, len(d) + 1)
        ax.axhspan(lo, hi, color=C["blue"], alpha=0.10, linewidth=0, zorder=0)
        ax.axhline(medv, color=C["blue"], linewidth=0.9, zorder=1)
        ax.axhline(0, color=C["ink2"], linewidth=0.6, zorder=1)
        ax.errorbar(x, d, yerr=2 * se, fmt="none", ecolor=C["lightgray"], elinewidth=0.6, capsize=0, zorder=2)
        ax.scatter(x, d, s=14, c=[C["blue"] if v < 0 else C["orange"] for v in d], edgecolors="white", linewidths=0.35, zorder=3)
        n_neg = int((d < 0).sum())
        out[ds] = {"n_negative": n_neg, "n": len(d), "median_pp": medv, "ci_pp": [lo, hi]}
        ax.set_title(f"{TITLE[ds]}\n{n_neg} of {len(d)} devices below 0", color=C["ink"])
        ax.set_xticks([])
        ax.set_xlim(0.3, len(d) + 0.7)
        ax.set_xlabel("held-out devices, sorted", color=C["ink2"])
        ax.yaxis.grid(True, color=C["grid"], linewidth=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylim(-26, 4)
    axes[0].set_ylabel("$D_d$ (percentage points)")
    axes[1].text(1, 1.2, "above 0: C4 closer to α", color=C["ink2"], fontsize=8, ha="left", va="bottom")
    axes[1].text(25.5, -25.3, "below 0: A4 closer to α", color=C["ink2"], fontsize=8, ha="right", va="bottom")
    axes[1].legend(handles=[Line2D([], [], color=C["blue"], linewidth=0.9, label="median over devices"),
                            Patch(facecolor=C["blue"], alpha=0.10, label="bootstrap 95% CI of the median"),
                            Line2D([], [], color=C["lightgray"], linewidth=0.6, label="±2 Monte Carlo SE")],
                   loc="lower right", bbox_to_anchor=(1.0, 0.09), frameon=False, handlelength=1.6)
    F.panel_letter(axes[0], "a", dx=-34, dy=16)
    F.panel_letter(axes[1], "b", dx=-14, dy=16)
    fig.tight_layout(w_pad=1.5)
    return F.finish(fig, stem), out


def _cells(ds):
    """Rows (setting) x columns (N, alpha) of median D (pp) and counts, from the pre-registered secondary cells."""
    sec = D.decision(ds)["secondary_descriptive"]
    cols = [(1000, "0.01"), (5000, "0.01"), (1000, "0.001"), (5000, "0.001")]
    if ds == "nbaiot":
        rows = [(v, m, s, r) for v, m, s in [("F100", "AE", "S1"), ("F100", "IF", "S1"), ("F100", "AE", "S2"), ("F100", "IF", "S2"),
                                            ("F115", "AE", "S1"), ("F100_E30", "AE", "S1")] for r in ("R1", "R2")]
        key = lambda row, c: f"A4_vs_C4_{row[0]}_{row[1]}_{row[2]}_{row[3]}_N{c[0]}_a{c[1]}"  # noqa: E731
        label = lambda row: f"{row[0].replace('_E30', '†')} {row[1]} {row[2]} {row[3]}"  # noqa: E731
    else:
        rows = [(f, r) for f in ("F100", "F90", "F65") for r in ("R1", "R2")]
        key = lambda row, c: f"A4_vs_C4_{row[0]}_{row[1]}_N{c[0]}_a{c[1]}"  # noqa: E731
        label = lambda row: f"{row[0]}{'' if row[0] == 'F100' else '‡'} AE {row[1]}"  # noqa: E731
    M = np.full((len(rows), len(cols)), np.nan)
    T = [["" for _ in cols] for _ in rows]
    part = _partial(ds)
    for i, row in enumerate(rows):
        for j, c in enumerate(cols):
            e = sec[key(row, c)]
            n = len(e["devices"]) if "devices" in e else e.get("n")
            M[i, j] = 100 * e["median_D"]
            mark = "§" if ds == "nbaiot" and (*row, c[0], c[1]) in part else ""
            T[i][j] = f"{100 * e['median_D']:.1f}\n{e['n_negative']}/{n}{mark}".replace("-", "−")
    return [label(r) for r in rows], M, T


def _partial(ds):
    """Fig. 4 v4 (2026-12-16): N-BaIoT cells in which an A4 or C4 arm had fewer than the full number of eligible draws
    on some device (amendment 03 §3(e): results/s6_nbaiot.json → e_partial_cells)."""
    if ds != "nbaiot":
        return set()
    cells = json.loads((D.STUDY / "results" / "s6_nbaiot.json").read_text())["e_partial_cells"]
    return {(c["variant"], c["model"], c["scen"], c["rule"], c["N"], f"{c['alpha']:g}") for c in cells
            if c["arm"] in ("A", "C") and c["k"] == 4}


def _text_colour(rgba):
    """White or ink, whichever has the higher WCAG contrast on the cell colour (Fig4 v5, review of IEEE v7)."""
    from matplotlib.colors import to_rgb
    lum = lambda c: sum(w * (v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4) for w, v in zip((0.2126, 0.7152, 0.0722), c[:3]))  # noqa: E731
    con = lambda a, b: (max(a, b) + 0.05) / (min(a, b) + 0.05)  # noqa: E731
    bg = lum(rgba)
    return "white" if con(bg, 1.0) > con(bg, lum(to_rgb(C["ink"]))) else C["ink"]


def _grid(fig, rect, labels, M, T, cmap, norm, vmax, title, letter, W, H):
    x, y, w, h = rect
    ax = fig.add_axes([x / W, y / H, w / W, h / H])
    im = ax.imshow(M, cmap=cmap, norm=norm, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, T[i][j], ha="center", va="center", fontsize=8, linespacing=1.05,
                    color=_text_colour(cmap(norm(M[i, j]))))
    ax.add_patch(Rectangle((-0.5, -0.5), 1, 1, fill=False, edgecolor=C["ink"], linewidth=1.4))
    ax.set_xticks([])
    ax.set_yticks(range(M.shape[0]), labels)
    ax.tick_params(length=0, pad=3)
    for s in ax.spines.values():
        s.set_visible(False)
    for j, n in enumerate(["1,000", "5,000", "1,000", "5,000"]):
        ax.annotate(n, xy=(j, 1), xycoords=("data", "axes fraction"), xytext=(0, 1), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8, color=C["ink2"])
    for j0, s in [(0.5, "α = 1%"), (2.5, "α = 0.1%")]:
        ax.annotate(s, xy=(j0, 1), xycoords=("data", "axes fraction"), xytext=(0, 13), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8, color=C["ink"])
        yf = 1 + 11.5 / (h * 72 / 25.4)  # 11.5 pt above the top of the cells
        ax.plot([j0 - 0.9, j0 + 0.9], [yf, yf], transform=ax.get_xaxis_transform(), clip_on=False, color=C["ink2"], lw=0.6)
    ax.annotate("N", xy=(-0.5, 1), xycoords=("data", "axes fraction"), xytext=(-4, 1), textcoords="offset points",
                ha="right", va="bottom", fontsize=8, color=C["ink2"])
    ax.annotate(title, xy=(-0.5, 1), xycoords=("data", "axes fraction"), xytext=(0, 28), textcoords="offset points",
                ha="left", va="bottom", fontsize=8, color=C["ink"])
    ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(-62 if letter == "a" else -48, 27),
                textcoords="offset points", fontsize=10, fontweight="bold", va="bottom", ha="left", color=C["ink"])
    return ax, im


def fig4(stem):
    cmap = LinearSegmentedColormap.from_list("div", ["#1b5fae", C["blue"], "#efefef", "#ec4647", "#a52a2b"])
    lab_n, M_n, T_n = _cells("nbaiot")
    lab_u, M_u, T_u = _cells("unsw")
    vmax = math.ceil(np.nanmax(np.abs(np.concatenate([M_n.ravel(), M_u.ravel()]))))
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    W, H = F.TEXTWIDTH_MM, 126.0
    cw, ch, top = 14.0, 8.0, 108.0
    fig = plt.figure(figsize=F.size_mm(W, H))
    ax_a, im = _grid(fig, (27, top - 12 * ch, 4 * cw, 12 * ch), lab_n, M_n, T_n, cmap, norm, vmax, TITLE["nbaiot"], "a", W, H)
    ax_b, _ = _grid(fig, (107, top - 6 * ch, 4 * cw, 6 * ch), lab_u, M_u, T_u, cmap, norm, vmax, TITLE["unsw"], "b", W, H)
    cax = fig.add_axes([92 / W, 44 / H, 70 / W, 3 / H])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=list(range(-10, 11, 5)))
    cb.outline.set_visible(False)
    cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace("-", "−")))
    cb.set_label("median $D_d$ (percentage points)", color=C["ink"], labelpad=2)
    fig.text(92 / W, 49 / H, "← A4 closer to α", fontsize=8, color=C["ink2"], ha="left", va="bottom")
    fig.text(162 / W, 49 / H, "C4 closer to α →", fontsize=8, color=C["ink2"], ha="right", va="bottom")
    notes = ["Cell: median $D_d$ (pp); devices with $D_d$ < 0.",
             "Black frame: primary setting.",
             "S1: separate calibration devices.",
             "S2: last 30% of the training devices' rows.",
             "R1, R2: the two threshold rules.",
             "† original 30-epoch training rule.",
             "‡ 5 partitions per device (others: 20).",
             "§ C4 had < 500 draws on some devices."]
    for i, s in enumerate(notes):
        fig.text(92 / W, (30.0 - 3.9 * i) / H, s, fontsize=8, color=C["ink2"], ha="left", va="bottom")
    out = {"nbaiot": {"cells": int(np.isfinite(M_n).sum()), "cells_negative_median": int((M_n < 0).sum()),
                      "cells_marked_partial": sum(t.endswith("§") for r in T_n for t in r)},
           "unsw": {"cells": int(np.isfinite(M_u).sum()), "cells_negative_median": int((M_u < 0).sum())}, "vmax_pp": vmax}
    return F.finish(fig, stem), out
