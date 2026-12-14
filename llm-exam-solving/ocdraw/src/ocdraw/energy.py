"""Reaction energy profiles and conformational energy curves."""
from __future__ import annotations

import numpy as np

from ._base import Drawing, new_canvas


def _smooth_path(xs, ys, n=60):
    """Cosine interpolation between stationary points (horizontal tangent at every point)."""
    X, Y = [], []
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        t = np.linspace(0, 1, n)
        s = (1 - np.cos(np.pi * t)) / 2
        X.append(x0 + (x1 - x0) * t)
        Y.append(y0 + (y1 - y0) * s)
    return np.concatenate(X), np.concatenate(Y)


def energy_profile(states, ax=None, ylabel="Energie", xlabel="Reaktionskoordinate", color="black",
                   label_states=True, show_values=False, unit="kJ/mol", plateau=0.35, figsize=(6, 4),
                   arrows=None, curve_label=None, ylim=None, axes_style="arrows", fontsize=10):
    """Energy profile through stationary points.

    states : list of (label, energy) or (label, energy, kind) with kind 'min' (default) or 'ts'.
             Example: [('A + B', 0), ('ÜZ1', 60, 'ts'), ('I', 20), ('ÜZ2', 45, 'ts'), ('P', -30)]
             Minima are drawn with a short flat plateau, transition states as smooth maxima.
    arrows : list of (from_state, to_state, label) vertical double arrows between energy levels,
             e.g. [(0, 1, '$E_{a,1}$'), (0, 4, '$\\Delta H$')] (indices or state labels).
    Call again with ax=<same axes> to overlay a second pathway (e.g. catalysed vs. uncatalysed).
    Anchors: '<label>' (point on the curve) and 's<i>' for every state.
    """
    fig, ax = new_canvas(figsize=figsize, ax=ax, equal=False, axis_off=False)
    norm = [(s[0], float(s[1]), s[2] if len(s) > 2 else "min") for s in states]
    xs, ys = [], []
    anchors = {}
    kinds = {}
    x = 0.0
    for i, (lab, e, kind) in enumerate(norm):
        if kind == "min" and plateau:
            xs += [x - plateau / 2, x + plateau / 2]
            ys += [e, e]
        else:
            xs.append(x)
            ys.append(e)
        anchors[f"s{i}"] = (x, e)
        anchors[lab] = (x, e)
        kinds[f"s{i}"] = kind
        kinds[lab] = kind
        x += 1.0
    X, Y = _smooth_path(xs, ys)
    ax.plot(X, Y, color=color, lw=2, label=curve_label)
    span = (max(ys) - min(ys)) or 1.0
    if label_states:
        for i, (lab, e, kind) in enumerate(norm):
            dy = 0.05 * span if kind == "ts" else -0.05 * span
            txt = lab + (f"\n{e:g} {unit}" if show_values else "")
            ax.text(i, e + dy, txt, ha="center", va="bottom" if kind == "ts" else "top", fontsize=fontsize,
                    color=color)
    anchors["_kinds"] = kinds
    for a, b, lab in (arrows or []):
        _level_arrow(ax, anchors, a, b, lab, span)
    del anchors["_kinds"]
    _style_axes(ax, xlabel, ylabel, axes_style)
    ax.set_xlim(-0.6, len(norm) - 0.2)
    if ylim:
        ax.set_ylim(*ylim)
    else:
        lo, hi = ax.get_ylim()
        ax.set_ylim(min(lo, min(ys) - 0.18 * span), max(hi, max(ys) + 0.18 * span))
    if curve_label:
        ax.legend(frameon=False, fontsize=fontsize * 0.9)
    facts = {"states": [{"label": l, "E": e, "kind": k} for l, e, k in norm]}
    dr_kinds = kinds
    mins = [e for l, e, k in norm if k == "min"]
    if len(mins) >= 2:
        facts["DeltaE_overall"] = mins[-1] - mins[0]
        facts["exo_or_endo"] = "exotherm/exergon" if mins[-1] < mins[0] else "endotherm/endergon"
    ea = []
    for i, (l, e, k) in enumerate(norm):
        if k == "ts":
            prev = [n[1] for n in norm[:i] if n[2] == "min"]
            nxt = [n[1] for n in norm[i + 1:] if n[2] == "min"]
            ea.append({"TS": l, "Ea_forward": e - prev[-1] if prev else None,
                       "Ea_backward": e - nxt[0] if nxt else None})
    if ea:
        facts["activation_energies"] = ea
    d = Drawing(fig, ax, anchors, facts, kind="energy_profile")
    d._kinds = dr_kinds
    return d


def _level_arrow(ax, anchors, a, b, lab, span):
    pa = anchors[a if isinstance(a, str) else f"s{a}"]
    pb = anchors[b if isinstance(b, str) else f"s{b}"]
    kinds = anchors.get("_kinds", {})
    kb = kinds.get(b if isinstance(b, str) else f"s{b}", "min")
    x = pb[0] + (0.0 if kb == "ts" else 0.32)
    # dotted helper lines from both levels to the arrow position
    ax.plot([pa[0], x], [pa[1], pa[1]], ls=":", color="gray", lw=1)
    if kb != "ts":
        ax.plot([pb[0], x], [pb[1], pb[1]], ls=":", color="gray", lw=1)
    ax.annotate("", xy=(x, pb[1]), xytext=(x, pa[1]),
                arrowprops=dict(arrowstyle="<->", lw=1.3, color="#1f5fbf", shrinkA=0, shrinkB=0))
    ax.text(x + 0.06, (pa[1] + pb[1]) / 2, lab, color="#1f5fbf", fontsize=10, va="center", ha="left")


def _style_axes(ax, xlabel, ylabel, style):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xticks([])
    if style == "arrows":
        ax.set_yticks([])
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.plot(1, 0, ">k", transform=ax.transAxes, clip_on=False, ms=5)
        ax.plot(0, 1, "^k", transform=ax.transAxes, clip_on=False, ms=5)
    else:
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)


def level_arrow(drawing, a, b, label):
    """Add a vertical double arrow between two states of an energy_profile drawing."""
    ys = [p[1] for p in drawing.anchors.values()]
    anchors = dict(drawing.anchors)
    anchors["_kinds"] = getattr(drawing, "_kinds", {})
    _level_arrow(drawing.ax, anchors, a, b, label, (max(ys) - min(ys)) or 1)
    return drawing


def dihedral_energy(energies, ax=None, angles=None, labels=None, xlabel="Diederwinkel θ / °",
                    ylabel="E / (kcal/mol)", color="black", show_points=True, figsize=(6, 3.6),
                    start_angle=0, value_labels=False, ylim=None):
    """Conformational energy vs dihedral angle (one full rotation).

    energies : list of energies at angles (default every 60° starting at start_angle: 0, 60, ..., 300);
               the curve is closed periodically (360° = 0°) with horizontal tangents at every point.
    labels   : optional names under/over the points (e.g. 'anti', 'gauche', 'ekliptisch').
    Anchors: 'p<i>' for each point.
    """
    fig, ax = new_canvas(figsize=figsize, ax=ax, equal=False, axis_off=False)
    n = len(energies)
    if angles is None:
        angles = [start_angle + i * 360 / n for i in range(n)]
    pairs = sorted(((a % 360, e, (labels[i] if labels else None)) for i, (a, e) in enumerate(zip(angles, energies))))
    angles = [p[0] for p in pairs]
    energies = [p[1] for p in pairs]
    labels = [p[2] for p in pairs] if labels else None
    xs = list(angles) + [angles[0] + 360]
    ys = list(energies) + [energies[0]]
    X, Y = _smooth_path(xs, ys)
    ax.plot(X, Y, color=color, lw=2)
    anchors = {}
    span = (max(ys) - min(ys)) or 1
    for i, (a, e) in enumerate(zip(angles, energies)):
        anchors[f"p{i}"] = (a, e)
        if show_points:
            ax.plot(a, e, "o", color=color, ms=4)
        if labels:
            ax.text(a, e + 0.06 * span, labels[i], ha="center", va="bottom", fontsize=8)
        if value_labels:
            ax.text(a, e - 0.06 * span, f"{e:g}", ha="center", va="top", fontsize=8)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{a:g}" for a in xs])
    ax.set_xlim(xs[0] - 15, xs[-1] + 15)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if ylim:
        ax.set_ylim(*ylim)
    else:
        ax.set_ylim(min(ys) - 0.15 * span, max(ys) + 0.25 * span)
    i_min, i_max = int(np.argmin(energies)), int(np.argmax(energies))
    facts = {"minimum_at": angles[i_min], "maximum_at": angles[i_max], "barrier": max(energies) - min(energies)}
    return Drawing(fig, ax, anchors, facts, kind="dihedral_energy")
