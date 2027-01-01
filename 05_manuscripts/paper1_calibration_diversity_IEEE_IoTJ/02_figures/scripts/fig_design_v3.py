"""Fig1 v3: study framework for one held-out device d, in the style of the user's sample papers (2026-12-16).

Why v3: the user put sample papers in 09_templates/research papers sample/ (Kitsune NDSS 2018, DeepLog CCS 2017,
CICIoT2023 Sensors 2023, CIC-YNU-IoTMal Information Systems 2026). Their main diagrams use titled stage containers,
numbered stages, glyphs for the parts (devices, the autoencoder), bold box titles with grey subtitles, and clear arrows.
v2 was correct but read like a table of grey text boxes, and it said "benign rows" where the paper says "normal rows".
Content is unchanged: protocol.md §4–5 and amendment 02 §4 (UNSW roles); nothing in it is a result.
Every text is registered with the box that must hold it; figlib.finish() fails the figure if any text leaves its box.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

import figlib as F

C = F.PALETTE
W, H = F.TEXTWIDTH_MM, 96.0
S1, S2, S3 = (0.6, 47.5), (55.0, 110.0), (117.5, 164.5)   # stage containers (x0, x1); 7.5 mm gaps for arrows
Y0, Y1, HEAD = 1.0, 95.0, 7.5                             # container bottom, top, header height
HEAD_FC = "#ececec"
TINT = "#eef4fb"                                          # the outcome box (same tint as v2)


class Canvas:
    def __init__(self):
        self.fig = plt.figure(figsize=F.size_mm(W, H))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(0, H)
        self.ax.axis("off")
        self.boxes = []

    def text(self, x, y, s, within, ha="left", va="center", bold=False, color=None):
        t = self.ax.text(x, y, s, ha=ha, va=va, fontsize=8, fontweight="bold" if bold else "normal",
                         color=color or C["ink"], linespacing=1.25, zorder=6)
        self.boxes.append((t, self.ax, within))
        return t

    def box(self, x0, y0, x1, y1, fc="white", lw=0.6, ec=None, z=2):
        p = FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.2",
                           fc=fc, ec=ec or C["ink2"], lw=lw, zorder=z)
        self.ax.add_patch(p)
        return p

    def stage(self, x0, x1, num, title):
        """Titled stage container: grey header band (clipped to the rounded box) with a numbered disc."""
        frame = self.box(x0, Y0, x1, Y1, fc="white", lw=0.7, z=1)
        band = Rectangle((x0, Y1 - HEAD), x1 - x0, HEAD, fc=HEAD_FC, ec="none", zorder=1.5)
        self.ax.add_patch(band)
        band.set_clip_path(frame)
        self.ax.plot([x0, x1], [Y1 - HEAD] * 2, color=C["ink2"], lw=0.5, zorder=1.6)
        cy = Y1 - HEAD / 2
        self.ax.add_patch(Circle((x0 + 4.2, cy), 2.4, fc=C["ink"], ec="none", zorder=5))
        hb = (x0, Y1 - HEAD, x1, Y1)
        self.text(x0 + 4.2, cy, str(num), hb, ha="center", bold=True, color="white")
        self.text(x0 + 8.2, cy, title, hb, bold=True)
        return (x0, Y0, x1, Y1 - HEAD)

    def device(self, x, y, fc, w=7.6, h=5.6, lw=0.6, label=None, within=None):
        """IoT device glyph: rounded body with a small antenna."""
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9", fc=fc,
                                         ec=C["ink"], lw=lw, zorder=3))
        self.ax.plot([x + w - 1.6, x + w - 1.6], [y + h, y + h + 1.4], color=C["ink"], lw=0.6, zorder=3)
        self.ax.add_patch(Circle((x + w - 1.6, y + h + 1.6), 0.45, fc=C["ink"], ec="none", zorder=3))
        if label:
            self.text(x + w / 2, y + h / 2, label, within, ha="center", bold=True)

    def rect(self, x0, y0, w, h, fc, ec=None, hatch=None, z=3):
        self.ax.add_patch(Rectangle((x0, y0), w, h, fc=fc, ec=ec or "none", lw=0.5, hatch=hatch, zorder=z))

    def line(self, xs, ys, lw=0.8, color=None):
        self.ax.plot(xs, ys, color=color or C["ink2"], lw=lw, solid_capstyle="butt", zorder=4)

    def arrow(self, p, q, rad=0.0, lw=1.0, color=None):
        self.ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=lw, color=color or C["ink"],
                                          connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=4))

    def autoencoder(self, x, yc, dx=2.45, dy=1.75, r=0.55):
        """Schematic autoencoder: node columns that narrow to a bottleneck and widen again."""
        cols = [5, 4, 3, 2, 3, 4, 5]
        pts = [[(x + i * dx, yc + (j - (n - 1) / 2) * dy) for j in range(n)] for i, n in enumerate(cols)]
        for a, b in zip(pts[:-1], pts[1:]):
            for p in a:
                for q in b:
                    self.ax.plot([p[0], q[0]], [p[1], q[1]], color=C["lightgray"], lw=0.25, zorder=3)
        for col in pts:
            for p in col:
                self.ax.add_patch(Circle(p, r, fc=C["aqua"], ec=C["ink"], lw=0.35, zorder=3.5))
        return x + (len(cols) - 1) * dx


def fig1(stem):
    with plt.rc_context({"hatch.linewidth": 0.4}):
        return _fig1(stem)


def _fig1(stem):
    c = Canvas()
    st1 = c.stage(*S1, 1, "Roles for held-out device d")
    st2 = c.stage(*S2, 2, "Detector and calibration rows")
    st3 = c.stage(*S3, 3, "Threshold and outcome")

    # ---- stage 1: roles -------------------------------------------------------------------------------------
    x0 = S1[0] + 3
    c.text(x0, 83.0, "Other devices", st1, bold=True)
    c.text(x0, 79.2, "(N-BaIoT: 8; UNSW: 24)", st1, color=C["ink2"])
    c.text(x0, 74.0, "4 training devices", st1)
    for i in range(4):
        c.device(x0 + i * 10.6, 64.6, fc="#d4d4d4")
    c.text(x0, 58.6, "4 calibration devices", st1)
    for i in range(4):
        c.device(x0 + i * 10.6, 49.2, fc="white")
    c.text(x0, 43.4, "20 random partitions per d", st1)
    c.text(x0, 39.6, "(UNSW: 16 devices unused)", st1, color=C["ink2"])
    c.line([S1[0] + 2, S1[1] - 2], [35.2, 35.2], lw=0.4, color=C["lightgray"])

    c.device(x0, 26.0, fc="white", w=8.6, h=6.2, lw=1.2, label="d", within=st1)
    c.text(x0 + 11.5, 30.8, "Held-out device d", st1, bold=True)
    c.text(x0 + 11.5, 27.0, "never used for training", st1, color=C["ink2"])
    bar_y, bar_h = 14.0, 6.0
    c.rect(x0, bar_y, 12.9, bar_h, fc="#d4d4d4", ec=C["ink2"])
    c.rect(x0 + 12.9, bar_y, 30.1, bar_h, fc="white", ec=C["ink2"], hatch="////")
    c.text(x0 + 6.45, bar_y + bar_h / 2, "30%", st1, ha="center")
    lab = c.text(x0 + 28.0, bar_y + bar_h / 2, "70%", st1, ha="center")
    lab.set_bbox(dict(fc="white", ec="none", pad=0.6))
    c.text(x0, 9.2, "first 30%: reserve (T only)", st1)
    c.text(x0, 5.2, "last 70%: evaluation rows", st1)

    # ---- stage 2: detector and the four arms ------------------------------------------------------------------
    x2 = S2[0] + 2.5
    ae_right = c.autoencoder(S2[1] - 2.5 - 6 * 2.45, 79.6)
    c.text(x2, 83.6, "Autoencoder (fixed)", st2, bold=True)
    c.text(x2, 77.6, "trained on normal rows\nof the training devices", st2, color=C["ink2"])
    c.line([S2[0] + 2, S2[1] - 2], [70.2, 70.2], lw=0.4, color=C["lightgray"])
    arms = [(65.6, "A4", "4 devices × 250 rows", "A"), (51.0, "C4", "1 device, 4 parts × 250 rows", "C"),
            (36.4, "k = 1", "1 device × 1,000 rows", "base"), (21.8, "T1000", "1,000 rows of d's reserve", "T")]
    bar_mid, bar_end = [], []
    for y, name, desc, key in arms:
        c.text(x2, y, name, st2, bold=True)
        c.text(x2 + 11.5, y, desc, st2)
        yb, L = y - 7.2, 50.0
        bar_mid.append(yb + 1.7)
        if key == "A":
            for i, s in enumerate([0.15, 0.55, 0.05, 0.7]):
                bx = x2 + i * 13.0
                c.rect(bx, yb, 11.0, 3.4, fc="white", ec=C["ink2"])
                c.rect(bx + 0.5 + s * 7.0, yb, 3.0, 3.4, fc=F.ARM_COLOUR["A"])
            bar_end.append(x2 + 3 * 13.0 + 11.0)
        elif key == "C":
            c.rect(x2, yb, L, 3.4, fc="white", ec=C["ink2"])
            for i, s in enumerate([0.3, 0.65, 0.1, 0.5]):
                if i:
                    c.line([x2 + i * 12.5] * 2, [yb - 0.8, yb + 4.2], lw=0.6)
                c.rect(x2 + i * 12.5 + 0.5 + s * 8.5, yb, 3.0, 3.4, fc=F.ARM_COLOUR["C"])
            bar_end.append(x2 + L)
        elif key == "base":
            c.rect(x2, yb, L, 3.4, fc="white", ec=C["ink2"])
            c.rect(x2 + 15.0, yb, 12.0, 3.4, fc=F.ARM_COLOUR["base"])
            bar_end.append(x2 + L)
        else:
            c.rect(x2, yb, 15.0, 3.4, fc="#d4d4d4", ec=C["ink2"])
            c.rect(x2 + 1.5, yb, 12.0, 3.4, fc=F.ARM_COLOUR["T"])
            bar_end.append(x2 + 15.0)
    c.text(x2, 7.8, "Every arm: N = 1,000 normal rows", st2, color=C["ink2"])
    c.text(x2, 3.9, "Each unit: contiguous rows, random start", st2, color=C["ink2"])

    # ---- stage 3: threshold and outcome -----------------------------------------------------------------------
    x3 = S3[0] + 2.0
    steps = [((x3, 70.5, S3[1] - 2.0, 85.0), "Threshold τ (rule R1)",
              "rank $\\lceil (N{+}1)(1{-}\\alpha) \\rceil$ of the\nN calibration scores"),
             ((x3, 50.0, S3[1] - 2.0, 64.5), "False-alarm rate on d",
              "share of d's evaluation rows\nwith score > τ"),
             ((x3, 29.5, S3[1] - 2.0, 44.0), "Error of each arm",
              "mean |FPR − α| over 500\ndraws (20 partitions × 25)"),
             ((x3, 3.0, S3[1] - 2.0, 23.5), "Contrast $D_d$",
              "error(A4) − error(C4)\n$D_d$ < 0: A4 closer to α\none-sided Wilcoxon test\nover devices")]
    for (bx0, by0, bx1, by1), title, sub in steps:
        bb = (bx0, by0, bx1, by1)
        c.box(*bb, fc=TINT if by0 < 10 else "white")
        c.text(bx0 + 2.0, by1 - 3.4, title, bb, bold=True)
        c.text(bx0 + 2.0, by1 - 5.9, sub, bb, va="top", color=C["ink2"])
    xm = (x3 + S3[1] - 2.0) / 2
    for (_, lo, _, _), (_, _, _, hi) in zip([s[0] for s in steps[:-1]], [s[0] for s in steps[1:]]):
        c.arrow((xm, lo), (xm, hi))
    # small hatched bar in the FPR box repeats the "evaluation rows" pattern of stage 1 (visual link, no long line)
    c.rect(S3[1] - 12.0, 59.3, 8.0, 3.0, fc="white", ec=C["ink2"], hatch="////", z=5)

    # ---- connections between stages ---------------------------------------------------------------------------
    c.arrow((S1[1] - 3.0, 67.4), (x2 - 0.8, 79.0), rad=-0.3)     # training devices -> autoencoder
    c.arrow((S1[1] - 3.0, 52.0), (x2 - 0.4, 60.0), rad=-0.25)    # calibration devices -> arms
    rx, ry, gx = x0 + 12.9 / 2, bar_y + bar_h + 2.0, (S1[1] + S2[0]) / 2   # reserve of d -> arm T (right angles)
    c.line([rx, rx], [bar_y + bar_h, ry], lw=1.0, color=C["ink"])
    c.line([rx, gx], [ry, ry], lw=1.0, color=C["ink"])
    c.line([gx, gx], [ry, bar_mid[3]], lw=1.0, color=C["ink"])
    c.arrow((gx, bar_mid[3]), (x2 - 0.4, bar_mid[3]))
    c.arrow((ae_right + 0.9, 79.6), (S3[0] + 2.0, 79.6))         # autoencoder scores -> threshold
    bus = S2[1] + 3.75
    for y, xe in zip(bar_mid, bar_end):                          # every arm -> threshold (bus line)
        c.line([xe + 0.4, bus], [y, y])
    c.line([bus, bus], [bar_mid[3], 73.6])
    c.arrow((bus, 73.6), (S3[0] + 2.0, 73.6))
    pre = F.finish(c.fig, stem, boxes=c.boxes)
    return pre, {"content": "design only (protocol §4–5, amendment 02 §4); v3 layout after the user's sample papers"}
