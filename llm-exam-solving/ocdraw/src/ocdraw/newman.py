"""Newman projections (single, series, and the double Newman projection of a cyclohexane chair)."""
from __future__ import annotations

import numpy as np

from ._base import Drawing, new_canvas, fit, text_label
from matplotlib.patches import Circle

R_CIRCLE = 1.0
BOND = 1.75
LABEL = 2.15


def _pol(deg, r, c=(0, 0)):
    t = np.deg2rad(deg)
    return np.array([c[0] + r * np.cos(t), c[1] + r * np.sin(t)])


def newman(front, back, dihedral=180, ax=None, front_start=90, eclipse_offset=22, caption=None,
           fontsize=11, center=(0, 0), front_atom=None, back_atom=None, color="black"):
    """Newman projection.

    front, back : 3 labels each, listed CLOCKWISE (as seen by the viewer) starting with the reference
                  group. Example butane along C2-C3: front=['CH3','H','H'], back=['CH3','H','H'].
    dihedral    : angle (deg) from front[0] to back[0], measured clockwise as seen by the viewer
                  (0 = synperiplanar/eclipsed, 60 = gauche, 180 = anti). Eclipsed conformations
                  (dihedral multiple of 120 relative to the staggered grid) are drawn slightly offset so
                  both groups stay visible.
    front_start : screen angle (deg, counter-clockwise from +x) of front[0]; default 90 = straight up.
    caption     : text under the projection (e.g. 'θ = 60°, gauche').
    Anchors: 'f0','f1','f2' (front labels), 'b0','b1','b2' (back labels), 'center'.
    """
    fig, ax = new_canvas(figsize=(2.6, 2.8), ax=ax)
    c = np.asarray(center, float)
    ax.add_patch(Circle(c, R_CIRCLE, fill=False, lw=1.8, ec=color, zorder=2))
    anchors = {"center": tuple(c)}
    eclipsed = abs(dihedral % 120) < 1e-6 or abs(dihedral % 120 - 120) < 1e-6
    off = eclipse_offset if eclipsed else 0
    for i, lab in enumerate(front):
        ang = front_start - 120 * i  # clockwise on screen
        p = _pol(ang, BOND, c)
        ax.plot([c[0], p[0]], [c[1], p[1]], color=color, lw=1.8, zorder=3)
        lp = _pol(ang, LABEL, c)
        if lab:
            text_label(ax, lp, lab, fontsize, color=color)
        anchors[f"f{i}"] = tuple(lp)
    for i, lab in enumerate(back):
        ang = front_start - dihedral - 120 * i - off
        p0, p1 = _pol(ang, R_CIRCLE, c), _pol(ang, BOND, c)
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=color, lw=1.8, zorder=1)
        lp = _pol(ang, LABEL + (0.25 if eclipsed else 0), c)
        if lab:
            text_label(ax, lp, lab, fontsize, color=color)
        anchors[f"b{i}"] = tuple(lp)
    if caption:
        ax.text(c[0], c[1] - LABEL - 0.75, caption, ha="center", va="top", fontsize=fontsize * 0.85)
    fit(ax, [c + (-2.7, -2.7 - (0.9 if caption else 0)), c + (2.7, 2.7)], pad=0.05)
    facts = {"dihedral_front0_back0": dihedral % 360,
             "relationship_front0_back0": _relation(dihedral)}
    if front_atom or back_atom:
        facts["axis"] = f"{front_atom} (front) - {back_atom} (back)"
    return Drawing(fig, ax, anchors, facts, kind="newman")


def _relation(d):
    d = d % 360
    d = min(d, 360 - d)
    return {0: "synperiplanar (eclipsed)", 60: "gauche (synclinal)", 120: "anticlinal (eclipsed)",
            180: "antiperiplanar (anti)"}.get(round(d), f"{d:.0f} deg")


def newman_series(front, back, dihedrals=(0, 60, 120, 180, 240, 300), captions=None, ncols=None,
                  interactions=None, fontsize=10, title=None):
    """Grid of Newman projections for several dihedral angles (rotation of the back carbon).

    captions     : list of strings (default 'θ = <angle>°')
    interactions : optional dict {dihedral: [(anchor_a, anchor_b, label), ...]} to mark e.g. gauche pairs
    Returns Drawing (kind 'grid') with anchors '<k>:f0' ... for panel k, and per-panel facts.
    """
    import matplotlib.pyplot as plt
    n = len(dihedrals)
    ncols = ncols or min(n, 6)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.3 * ncols, 2.6 * nrows))
    axes = np.atleast_1d(axes).ravel()
    anchors, facts = {}, {}
    panels = []
    for k, th in enumerate(dihedrals):
        cap = captions[k] if captions else f"θ = {th}°"
        d = newman(front, back, th, ax=axes[k], caption=cap, fontsize=fontsize)
        for name, p in d.anchors.items():
            anchors[f"{k}:{name}"] = p
        facts[f"panel{k}"] = d.facts
        if interactions and th in interactions:
            for a, b, lab in interactions[th]:
                d.interaction(a, b, lab)
        panels.append(d)
    for ax in axes[n:]:
        ax.set_axis_off()
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    g = Drawing(fig, axes[0], anchors, facts, kind="grid")
    g.panels = panels
    return g


def double_newman(c1, c2, c4, c5, c1_axial="up", c3=None, c6=None, ax=None, fontsize=10,
                  numbers=True, caption=None, color="black"):
    """Double Newman projection of a cyclohexane chair viewed along C1->C2 and C5->C4.

    Left projection: C1 in front, C2 behind. Right projection: C5 in front, C4 behind.
    C6 (front bridge, below) and C3 (back bridge, above) connect the two projections.
    c1, c2, c4, c5 : dict(ax=<label>, eq=<label>) substituents on these carbons ('H' default)
    c3, c6         : optional dict(ax=..., eq=...) for the bridge carbons
    c1_axial       : 'up' or 'down' - direction of the axial bond on C1. Axial bonds alternate:
                     C1, C3, C5 point one way, C2, C4, C6 the other. The ring flip of a chair = switching
                     c1_axial AND swapping ax/eq labels of every carbon.
    Anchors: 'C1'..'C6' (ring atoms), 'C1ax', 'C1eq', ... (substituent label positions) for
    interaction(), e.g. d.interaction('C1ax', 'C5ax', '1,3-diaxial').
    """
    fig, ax = new_canvas(figsize=(5.2, 3.3), ax=ax)
    s = 1 if c1_axial == "up" else -1
    L, Rc = np.array([0.0, 0.0]), np.array([4.2, 0.0])
    dflt = lambda d: {"ax": "H", "eq": "H", **(d or {})}
    subs = {"C1": dflt(c1), "C2": dflt(c2), "C4": dflt(c4), "C5": dflt(c5)}
    base = {  # screen angles for C1 axial up; mirrored vertically (angle * -1) for down
        "C1": (L, True, 90, 210, 330), "C2": (L, False, 270, 150, 30),
        "C5": (Rc, True, 90, 330, 210), "C4": (Rc, False, 270, 30, 150)}
    anchors, rays = {}, {}
    for c in (L, Rc):
        ax.add_patch(Circle(c, R_CIRCLE, fill=False, lw=1.8, ec=color, zorder=2))
    for name, (c, front, a_ax, a_eq, a_ring) in base.items():
        a_ax, a_eq, a_ring = s * a_ax, s * a_eq, s * a_ring
        for key, ang in (("ax", a_ax), ("eq", a_eq)):
            p0 = c if front else _pol(ang, R_CIRCLE, c)
            p1 = _pol(ang, BOND, c)
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=color, lw=1.6, zorder=3 if front else 1)
            lp = _pol(ang, LABEL, c)
            text_label(ax, lp, subs[name][key], fontsize, color=color)
            anchors[f"{name}{key}"] = tuple(lp)
        p0 = c if front else _pol(a_ring, R_CIRCLE, c)
        rays[name] = (p0, _pol(a_ring, 1.0, c) - c)
        anchors[name] = tuple(p0)
    for bridge, (a, b), sgn, extra in (("C6", ("C1", "C5"), -s, c6), ("C3", ("C2", "C4"), s, c3)):
        (pa, da), (pb, db) = rays[a], rays[b]
        t = np.linalg.solve(np.array([da, -db]).T, pb - pa)
        X = pa + da * t[0]
        ax.plot([pa[0], X[0], pb[0]], [pa[1], X[1], pb[1]], color=color, lw=1.6, zorder=3 if bridge == "C6" else 1)
        anchors[bridge] = tuple(X)
        if extra:
            for key, ang in (("ax", 90 * sgn), ("eq", 90 * sgn - 50 * sgn)):
                if key in extra:
                    p1 = _pol(ang, 0.7, X)
                    ax.plot([X[0], p1[0]], [X[1], p1[1]], color=color, lw=1.6)
                    lp = _pol(ang, 1.05, X)
                    text_label(ax, lp, extra[key], fontsize, color=color)
                    anchors[f"{bridge}{key}"] = tuple(lp)
    if numbers:
        g = "#666"
        ax.text(*(L + np.array([0.15, -0.42 * s])), "1", fontsize=7, color=g, ha="left", va="center")
        ax.text(*(Rc + np.array([-0.15, -0.42 * s])), "5", fontsize=7, color=g, ha="right", va="center")
        ax.text(*(np.array(anchors["C2"]) + np.array([0.0, 0.22 * s])), "2", fontsize=7, color=g, ha="center")
        ax.text(*(np.array(anchors["C4"]) + np.array([0.0, 0.22 * s])), "4", fontsize=7, color=g, ha="center")
        ax.text(*(np.array(anchors["C6"]) + np.array([0.0, 0.25 * s])), "6", fontsize=7, color=g, ha="center", va="center")
        ax.text(*(np.array(anchors["C3"]) + np.array([0.0, -0.25 * s])), "3", fontsize=7, color=g, ha="center", va="center")
    if caption:
        ax.text(2.1, -3.0, caption, ha="center", va="top", fontsize=fontsize * 0.9)
    fit(ax, [(-2.6, -2.9 - (0.6 if caption else 0)), (6.8, 2.9)], pad=0.05)
    facts = {"view": "C1->C2 (left), C5->C4 (right)", "C1_axial": c1_axial,
             "axial": {k: v["ax"] for k, v in subs.items()}, "equatorial": {k: v["eq"] for k, v in subs.items()}}
    return Drawing(fig, ax, anchors, facts, kind="double_newman")
