"""Colours and building blocks for the figures. One unit is half an inch, a full figure is 12.6 units (6.3 inches) wide."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle, Wedge

# every colour has one meaning in all figures
PYTHON, CPP, AGENT, FAULT = "#0B3156", "#66722A", "#5B3F8C", "#7B1E3A"  # navy, olive, purple, burgundy
FILES, INK, SOFT, LINE = "#4A5568", "#1F2430", "#5F6875", "#D5DAE3"  # slate, text, second text, thin lines
ALONE = "#B4BBC7"  # grey: the comparison without the simulation codes
TINT = {PYTHON: "#E8EFF7", CPP: "#F1F3E4", AGENT: "#EFEAF7", FAULT: "#F8E9EE", FILES: "#F2F4F8"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 9,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": LINE, "axes.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": SOFT, "ytick.color": SOFT, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.axisbelow": True, "grid.color": "#E9ECF1", "grid.linewidth": 0.8, "savefig.dpi": 300,
})


def canvas(height: float, width: float = 12.6):
    f, ax = plt.subplots(figsize=(width / 2, height / 2))
    ax.set(xlim=(0, width), ylim=(0, height))
    ax.axis("off")
    f.subplots_adjust(0, 0, 1, 1)
    return f, ax


def _round(ax, x, y, w, h, r=0.16, **style):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", **style))


def card(ax, x, y, w, h, title, text="", color=FILES, size=8.6):
    """A box with a coloured title bar, a light body and a soft shadow."""
    _round(ax, x + 0.05, y - 0.07, w, h, fc="#DFE3EA", ec="none", zorder=2)
    _round(ax, x, y, w, h, fc=color, ec="none", zorder=3)
    bar = 0.62
    if text:
        _round(ax, x + 0.045, y + 0.045, w - 0.09, h - bar - 0.045, r=0.12, fc=TINT[color], ec="none", zorder=4)
        ax.add_patch(Rectangle((x + 0.045, y + h - bar - 0.15), w - 0.09, 0.15, fc=TINT[color], ec="none", zorder=4))
        ax.text(x + w / 2, y + (h - bar) / 2, text, ha="center", va="center", fontsize=size, linespacing=1.4, zorder=6)
    ax.text(x + w / 2, y + (h - bar / 2 if text else h / 2) - 0.02, title, ha="center", va="center", color="white", weight="bold",
            fontsize=9.4, zorder=6)


def panel(ax, x, y, w, h, title="", color=FILES):
    """A quiet background area that groups things."""
    _round(ax, x, y, w, h, r=0.25, fc="#F7F8FB", ec=LINE, lw=1, zorder=1)
    if title:
        ax.text(x + w / 2, y + h - 0.36, title, ha="center", va="center", color=color, weight="bold", fontsize=9.4, zorder=6)


def arrow(ax, a, b, color=FILES, bend=0.0, both=False, lw=1.9):
    ax.annotate("", xy=b, xytext=a, zorder=5, arrowprops=dict(
        arrowstyle="<|-|>" if both else "-|>", color=color, lw=lw, mutation_scale=13, shrinkA=0, shrinkB=0,
        joinstyle="round", connectionstyle=f"arc3,rad={bend}"))


def note(ax, x, y, text, color=SOFT, size=8.4, **kw):
    ax.text(x, y, text, **{"ha": "center", "va": "center", "color": color, "fontsize": size, "linespacing": 1.35, "zorder": 7} | kw)


def page(ax, x, y, w, h, lines=(), size=8.4, color=FILES):
    """A text file with a folded corner. Without `lines` it shows short grey strokes."""
    c = min(0.24 * w, 0.42)
    ax.add_patch(Polygon([(x + 0.05, y - 0.07), (x + w + 0.05, y - 0.07), (x + w + 0.05, y + h - c), (x + w - c, y + h), (x + 0.05, y + h)],
                         fc="#DFE3EA", ec="none", zorder=3))
    ax.add_patch(Polygon([(x, y), (x + w, y), (x + w, y + h - c), (x + w - c, y + h), (x, y + h)], fc="white", ec=color, lw=1.3,
                         joinstyle="round", zorder=4))
    ax.add_patch(Polygon([(x + w - c, y + h), (x + w - c, y + h - c), (x + w, y + h - c)], fc=TINT.get(color, "#F2F4F8"), ec=color, lw=1.3,
                         joinstyle="round", zorder=5))
    step = (h - 0.5) / max(len(lines), 1)
    for i, t in enumerate(lines):
        ax.text(x + 0.3, y + h - 0.35 - (i + 0.5) * step, t, family="Menlo", fontsize=size, va="center", zorder=6)
    if not lines:
        for i, part in enumerate((0.45, 0.72, 0.6, 0.72)):
            yy = y + h * (0.74 - 0.17 * i)
            ax.plot([x + 0.16 * w, x + (0.16 + 0.9 * part) * w], [yy, yy], color="#B9C0CC", lw=1.6, solid_capstyle="round", zorder=6)


def mark(ax, x, y, ok: bool, r=0.27, color=None):
    """A round sign: tick or cross."""
    color = color or (CPP if ok else FAULT)
    ax.add_patch(Circle((x, y), r, fc=color, ec="white", lw=1.5, zorder=8))
    if ok:
        strokes = [([-0.45, -0.1, 0.5], [0.02, -0.38, 0.38])]
    else:
        strokes = [([-0.38, 0.38], [-0.38, 0.38]), ([-0.38, 0.38], [0.38, -0.38])]
    for dx, dy in strokes:
        ax.plot(x + r * np.array(dx), y + r * np.array(dy), color="white", lw=2, solid_capstyle="round", solid_joinstyle="round", zorder=9)


def person(ax, x, y, s=1.0, color=FILES):
    ax.add_patch(Circle((x, y + 0.42 * s), 0.23 * s, fc=color, ec="none", zorder=6))
    ax.add_patch(Wedge((x, y - 0.25 * s), 0.46 * s, 0, 180, fc=color, ec="none", zorder=6))


def lock(ax, x, y, s=1.0, color=FAULT):
    t = np.linspace(0, np.pi, 30)
    ax.plot(x + 0.14 * s * np.cos(t), y + 0.1 * s + 0.17 * s * np.sin(t), color=color, lw=2 * s, zorder=8)
    _round(ax, x - 0.22 * s, y - 0.24 * s, 0.44 * s, 0.35 * s, r=0.05, fc=color, ec="none", zorder=8)


def wave(ax, x0, x1, y, size, color, period=0.62):
    """A light wave with an arrow head at x1."""
    way = np.sign(x1 - x0)
    x = np.linspace(x0, x1 - way * 0.3, 300)
    fade = np.clip(np.minimum(abs(x - x0), abs(x - x[-1])) / 0.35, 0, 1)
    ax.plot(x, y + size * fade * np.sin(2 * np.pi * (x - x0) / period), color=color, lw=1.9, zorder=6)
    ax.add_patch(Polygon([(x1, y), (x1 - way * 0.32, y + 0.15), (x1 - way * 0.32, y - 0.15)], fc=color, ec="none", zorder=6))
