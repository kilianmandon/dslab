"""Drawing container shared by all primitives: a matplotlib figure + named anchor points + derived facts."""
from __future__ import annotations

import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Ellipse
import numpy as np

FONT = "DejaVu Sans"
plt.rcParams.update({"font.family": FONT, "mathtext.fontset": "dejavusans",
                     "svg.fonttype": "none", "savefig.facecolor": "white"})

INTERACTION_COLOR = "#c0392b"


class Drawing:
    """Result of every ocdraw primitive.

    Attributes
    ----------
    fig, ax : matplotlib Figure / Axes the drawing lives in (data coordinates are arbitrary
              but isotropic for structural drawings).
    anchors : dict name -> (x, y) in data coordinates (atoms, substituent tips, levels ...).
    facts   : dict with chemically derived information (CIP labels, ax/eq assignment, ...).
    """

    def __init__(self, fig, ax, anchors=None, facts=None, kind="drawing"):
        self.fig, self.ax = fig, ax
        self.anchors = dict(anchors or {})
        self.facts = dict(facts or {})
        self.kind = kind

    # ------------------------------------------------------------------ output
    def save(self, path, dpi=200):
        """Save as PNG (or any matplotlib format) with a tight white border. Returns path."""
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        self.fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.08)
        return path

    def close(self):
        plt.close(self.fig)

    def to_array(self, dpi=150):
        """Render to an RGB numpy array (used by grid/scheme composition)."""
        import io
        from PIL import Image
        buf = io.BytesIO()
        self.fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.05)
        buf.seek(0)
        return np.asarray(Image.open(buf).convert("RGB"))

    # ------------------------------------------------------------------ anchors
    def xy(self, a):
        """Anchor name, (x, y) tuple, or list of those (-> centroid)."""
        if isinstance(a, str):
            if a not in self.anchors:
                raise KeyError(f"unknown anchor {a!r}; available: {sorted(self.anchors)[:40]}")
            return np.asarray(self.anchors[a], float)
        a = np.asarray(a, float)
        return a if a.ndim == 1 else a.mean(axis=0)

    def _scale(self):
        x0, x1 = self.ax.get_xlim()
        return abs(x1 - x0)

    # ------------------------------------------------------------------ annotations
    def arrow(self, a, b, style="->", label=None, color="black", curve=0.0, lw=1.4,
              shrink=0.0, fontsize=10, label_offset=(0, 0)):
        """Arrow between two anchors/points. style: '->', '<-', '<->', '-' ; curve: arc (e.g. 0.3)."""
        p, q = self.xy(a), self.xy(b)
        if shrink:
            v = q - p
            n = np.linalg.norm(v) or 1
            p, q = p + v / n * shrink, q - v / n * shrink
        arr = FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=12, color=color, lw=lw,
                              connectionstyle=f"arc3,rad={curve}", zorder=6)
        self.ax.add_patch(arr)
        if label:
            m = (p + q) / 2
            if curve:
                v = q - p
                nrm = np.array([v[1], -v[0]])
                m = m + nrm * curve * 0.5
            self.ax.text(m[0] + label_offset[0], m[1] + label_offset[1], label, color=color,
                         fontsize=fontsize, ha="center", va="center", zorder=7,
                         bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85))
        return self

    def interaction(self, a, b, label=None, color=INTERACTION_COLOR, curve=0.35, shrink=None):
        """Double-headed (curved) arrow marking a steric interaction, e.g. label='gauche' or '1,3-diaxial'."""
        if shrink is None:
            shrink = 0.04 * self._scale()
        return self.arrow(a, b, style="<->", label=label, color=color, curve=curve, shrink=shrink,
                          fontsize=8)

    def label(self, anchor, text, offset=(0, 0), color="black", fontsize=10, ha="center", va="center",
              box=False):
        """Text near an anchor (offset in data units)."""
        p = self.xy(anchor) + np.asarray(offset, float)
        kw = dict(bbox=dict(fc="white", ec=color, pad=1.5)) if box else {}
        self.ax.text(p[0], p[1], text, color=color, fontsize=fontsize, ha=ha, va=va, zorder=8, **kw)
        return self

    def circle(self, anchors, pad=None, dashed=False, color="#1f5fbf", label=None, lw=1.5):
        """Ellipse around one or several anchors (e.g. circle a functional group / aromatic ring)."""
        pts = np.atleast_2d(np.array([self.xy(a) for a in (anchors if isinstance(anchors, (list, tuple)) and not
                                       (len(anchors) == 2 and np.isscalar(anchors[0])) else [anchors])]))
        if pad is None:
            pad = 0.06 * self._scale()
        c = pts.mean(axis=0)
        w = (pts[:, 0].max() - pts[:, 0].min()) + 2 * pad
        h = (pts[:, 1].max() - pts[:, 1].min()) + 2 * pad
        e = Ellipse(c, w * 1.15, h * 1.15, fill=False, ec=color, lw=lw, ls="--" if dashed else "-", zorder=5)
        self.ax.add_patch(e)
        if label:
            self.ax.text(c[0], c[1] + h * 0.62, label, color=color, fontsize=9, ha="center", va="bottom")
        return self

    def dipole(self, a, b, color="black", label=None):
        """Dipole moment arrow (crossed tail) from the positive end a to the negative end b."""
        p, q = self.xy(a), self.xy(b)
        self.arrow(p, q, style="-|>", color=color, lw=1.6)
        v = q - p
        n = np.linalg.norm(v) or 1
        u = v / n
        perp = np.array([-u[1], u[0]])
        t = p + u * 0.15 * n
        s = 0.06 * n
        self.ax.plot([t[0] - perp[0] * s, t[0] + perp[0] * s], [t[1] - perp[1] * s, t[1] + perp[1] * s],
                     color=color, lw=1.6, zorder=6)
        if label:
            m = (p + q) / 2 + perp * 0.12 * n
            self.ax.text(m[0], m[1], label, fontsize=9, ha="center", color=color)
        return self

    def title(self, text, fontsize=11):
        self.ax.set_title(text, fontsize=fontsize)
        return self

    def __repr__(self):
        return f"<Drawing {self.kind}: {len(self.anchors)} anchors, facts={list(self.facts)}>"


def new_canvas(figsize=(4, 3), ax=None, equal=True, axis_off=True):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    if equal:
        ax.set_aspect("equal")
    if axis_off:
        ax.set_axis_off()
    return fig, ax


def fit(ax, pts, pad=0.6):
    pts = np.asarray(pts, float)
    ax.set_xlim(pts[:, 0].min() - pad, pts[:, 0].max() + pad)
    ax.set_ylim(pts[:, 1].min() - pad, pts[:, 1].max() + pad)


def text_label(ax, xy, text, fontsize=11, ha="center", va="center", color="black", zorder=4):
    """Chemistry-friendly label: digits after letters become subscripts (CH3 -> CH$_3$)."""
    ax.text(xy[0], xy[1], chem_tex(text), fontsize=fontsize, ha=ha, va=va, color=color, zorder=zorder,
            bbox=dict(fc="white", ec="none", pad=0.15))


def chem_tex(s):
    """'CH2OH' -> 'CH$_2$OH', keeps existing $...$ untouched; '+'/'-' at end -> superscript."""
    import re
    if "$" in s or not s:
        return s
    out = re.sub(r"(?<=[A-Za-z\)])(\d+)", r"$_{\1}$", s)
    out = re.sub(r"(?<=[A-Za-z\d\}\$])([+\-−])$", r"$^{\1}$", out)
    return out
