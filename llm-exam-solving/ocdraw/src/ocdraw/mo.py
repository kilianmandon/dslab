"""MO correlation diagrams (LCAO) and Hückel π-orbital diagrams."""
from __future__ import annotations

import numpy as np
from matplotlib.patches import Ellipse, Circle, Polygon

from ._base import Drawing, new_canvas

W_LEVEL = 0.55
GAP = 0.18


# --------------------------------------------------------------------------- electron filling
def fill(levels, n_electrons):
    """Aufbau + Hund: levels = list of (energy, degeneracy); returns electrons per orbital
    as list (per level) of lists (per degenerate orbital), e.g. [[2], [1, 1]]."""
    order = sorted(range(len(levels)), key=lambda i: levels[i][0])
    occ = [[0] * int(levels[i][1]) for i in range(len(levels))]
    left = n_electrons
    for i in order:
        g = len(occ[i])
        for rnd in (0, 1):  # first one electron in each orbital, then pair up
            for k in range(g):
                if left and occ[i][k] == rnd:
                    occ[i][k] += 1
                    left -= 1
    if left:
        raise ValueError("more electrons than orbital capacity")
    return occ


def _draw_level(ax, x, y, deg, occ=None, width=W_LEVEL, color="black", lw=2.2, arrow_h=0.32):
    total = deg * width + (deg - 1) * GAP
    x0 = x - total / 2
    centers = []
    for k in range(deg):
        a = x0 + k * (width + GAP)
        ax.plot([a, a + width], [y, y], color=color, lw=lw, solid_capstyle="butt", zorder=3)
        c = a + width / 2
        centers.append(c)
        n = occ[k] if occ else 0
        h = arrow_h
        if n >= 1:
            ax.annotate("", xy=(c - 0.09 if n == 2 else c, y + h / 2), xytext=(c - 0.09 if n == 2 else c, y - h / 2),
                        arrowprops=dict(arrowstyle="-|>", lw=1.5, color="#c0392b", mutation_scale=10), zorder=4)
        if n == 2:
            ax.annotate("", xy=(c + 0.09, y - h / 2), xytext=(c + 0.09, y + h / 2),
                        arrowprops=dict(arrowstyle="-|>", lw=1.5, color="#c0392b", mutation_scale=10), zorder=4)
    return x0, x0 + total, centers


def mo_diagram(left, right, mos, links=None, ax=None, left_label=None, right_label=None, mo_label=None,
               electrons=None, energy_scale=1.0, figsize=(6, 6), show_axis=True, fontsize=10,
               x_left=0.0, x_mo=2.6, x_right=5.2, title=None, ylabel="E"):
    """Generic LCAO correlation diagram.

    left / right : list of AO levels (name, energy, degeneracy[, electrons]) e.g.
                   [('2s', -19.4, 1, 2), ('2p', -10.7, 3, 2)]  (electrons optional, filled by Hund)
    mos          : list of MO levels (name, energy, degeneracy), e.g. ('σ2s', -25, 1), ('π2p', -14, 2)
    links        : list of (side, ao_name, mo_name) dashed correlation lines, side 'L' or 'R'.
                   Default: every MO is linked to AOs of both sides whose name shares the same
                   shell ('2s', '2p', '1s') as in the MO name; nonbonding MOs ('n') only to their side.
    electrons    : total number of electrons in the MOs (filled by Aufbau/Hund); None = empty.
    For XH2-type molecules give the H side as e.g. right=[('2×1s', -13.6, 2, 2)].
    Anchors: 'L:<ao>', 'R:<ao>', 'MO:<mo>' (centre of each level).
    facts: MO occupation, bond order = (bonding - antibonding)/2 (antibonding = name with '*').
    """
    fig, ax = new_canvas(figsize=figsize, ax=ax, equal=False, axis_off=True)
    anchors = {}
    ends = {}
    all_e = [lv[1] * energy_scale for lv in list(left) + list(right) + list(mos)]
    ah = 0.045 * ((max(all_e) - min(all_e)) or 10)

    def side(levels, x, tag, lab):
        for lv in levels:
            name, e, deg = lv[0], lv[1] * energy_scale, int(lv[2])
            occ = None
            if len(lv) > 3 and lv[3] is not None:
                occ = fill([(0, deg)], lv[3])[0]
            a, b, _ = _draw_level(ax, x, e, deg, occ, arrow_h=ah)
            ha = "right" if tag == "L" else "left"
            ax.text(a - 0.12 if tag == "L" else b + 0.12, e, name, ha=ha, va="center", fontsize=fontsize)
            anchors[f"{tag}:{name}"] = (x, e)
            ends[(tag, name)] = (a, b, e)
        if lab:
            lo = min(lv[1] for lv in levels) * energy_scale
            ax.text(x, lo - 1.5, lab, ha="center", va="top", fontsize=fontsize + 1, weight="bold")

    side(left, x_left, "L", left_label)
    side(right, x_right, "R", right_label)
    occs = fill([(m[1], int(m[2])) for m in mos], electrons) if electrons is not None else [None] * len(mos)
    for (name, e, deg), occ in zip(mos, occs):
        e *= energy_scale
        a, b, _ = _draw_level(ax, x_mo, e, int(deg), occ, arrow_h=ah)
        ax.text(b + 0.1, e, name, ha="left", va="center", fontsize=fontsize - 1)
        anchors[f"MO:{name}"] = (x_mo, e)
        ends[("M", name)] = (a, b, e)
    if mo_label:
        lo = min(m[1] for m in mos) * energy_scale
        ax.text(x_mo, lo - 1.5, mo_label, ha="center", va="top", fontsize=fontsize + 1, weight="bold")
    if links is None:
        links = _auto_links(left, right, mos)
    for sd, ao, mo in links:
        tag = "L" if sd.upper().startswith("L") else "R"
        a, b, e1 = ends[(tag, ao)]
        ma, mb, e2 = ends[("M", mo)]
        if tag == "L":
            ax.plot([b, ma], [e1, e2], ls="--", lw=0.9, color="gray", zorder=1)
        else:
            ax.plot([a, mb], [e1, e2], ls="--", lw=0.9, color="gray", zorder=1)
    if show_axis:
        ys = [v[1] for v in anchors.values()]
        lo, hi = min(ys) - 1.0, max(ys) + 1.5
        ax.annotate("", xy=(x_left - 1.1, hi), xytext=(x_left - 1.1, lo),
                    arrowprops=dict(arrowstyle="-|>", lw=1.3, color="black"))
        ax.text(x_left - 1.25, hi, ylabel, ha="right", va="top", fontsize=fontsize + 2)
    ys = [v[1] for v in anchors.values()]
    ax.set_xlim(x_left - 1.6, x_right + 1.4)
    ax.set_ylim(min(ys) - 2.6, max(ys) + 1.8)
    if title:
        ax.set_title(title)
    facts = {}
    if electrons is not None:
        bond = sum(sum(o) for (n, e, d), o in zip(mos, occs) if "*" not in n and not n.startswith("n"))
        anti = sum(sum(o) for (n, e, d), o in zip(mos, occs) if "*" in n)
        facts = {"occupation": {n: o for (n, e, d), o in zip(mos, occs)},
                 "bonding_electrons": bond, "antibonding_electrons": anti,
                 "bond_order": (bond - anti) / 2,
                 "unpaired_electrons": sum(1 for o in occs for x in o if x == 1)}
    return Drawing(fig, ax, anchors, facts, kind="mo_diagram")


def _auto_links(left, right, mos):
    import re
    links = []
    shell = lambda s: re.findall(r"\d[spdf]", s)
    for name, e, d in mos:
        sh = shell(name)
        if name.startswith("n"):
            continue
        for tag, lv in (("L", left), ("R", right)):
            for ao in lv:
                if sh and any(x in ao[0] for x in sh):
                    links.append((tag, ao[0], name))
    return links


def diatomic_mo(atom_a, atom_b, charge=0, ax=None, sp_mixing=None, figsize=(6.2, 6.6), labels=True,
                show_ao_electrons=True, energies=None):
    """Valence MO diagram of a homo- or heteronuclear diatomic of second-row atoms (e.g. 'N','N' charge=+1,
    'C','O', 'N','O', 'C','N' charge=+1).

    The more electronegative atom is drawn on the right and lower in energy. sp_mixing (σ2p above π2p)
    defaults to True for total valence electrons <= 14 involving B, C, N (classic ordering), else False.
    energies: optional dict of AO energies {'O2s': -32.4, ...} (default: tabulated valence orbital energies, eV).
    Electrons are filled automatically; facts contain bond order and occupation.
    """
    ao_e = {"H1s": -13.6, "Li2s": -5.4, "Be2s": -9.3, "Be2p": -6.0, "B2s": -14.0, "B2p": -8.3, "C2s": -19.4,
            "C2p": -10.7, "N2s": -25.6, "N2p": -13.2, "O2s": -32.4, "O2p": -15.9, "F2s": -40.2, "F2p": -18.7}
    ao_e.update(energies or {})
    val = {"B": 3, "C": 4, "N": 5, "O": 6, "F": 7}
    en = {"B": 2.0, "C": 2.5, "N": 3.0, "O": 3.5, "F": 4.0}
    a, b = atom_a, atom_b
    if en[a] > en[b]:
        a, b = b, a
    nval = val[a] + val[b] - charge
    if sp_mixing is None:
        sp_mixing = nval <= 14 and (a in "BCN" or b in "BCN") and not (a == "O" or b == "O" and a == "O")
        if {a, b} <= {"O", "F"}:
            sp_mixing = False
    s_a, s_b, p_a, p_b = ao_e[a + "2s"], ao_e[b + "2s"], ao_e[a + "2p"], ao_e[b + "2p"]
    lo_s, hi_s = min(s_a, s_b), max(s_a, s_b)
    lo_p, hi_p = min(p_a, p_b), max(p_a, p_b)
    mos = [("σ2s", lo_s - 2.0, 1), ("σ*2s", hi_s + 2.0, 1)]
    pi_b, pi_a = lo_p - 1.6, hi_p + 2.0
    sig_b = lo_p - (0.6 if sp_mixing else 2.8)
    sig_a = hi_p + 3.6
    mos += [("π2p", pi_b, 2), ("σ2p", sig_b, 1), ("π*2p", pi_a, 2), ("σ*2p", sig_a, 1)]
    # electrons per atom (charge assigned to the less electronegative atom if +, more if -)
    ea, eb = val[a], val[b]
    if charge > 0:
        ea -= charge
    elif charge < 0:
        eb -= charge
    fl = lambda n: (min(2, n), max(0, n - 2))
    sa, pa_ = fl(ea)
    sb, pb_ = fl(eb)
    left = [("2s", s_a, 1, sa if show_ao_electrons else None), ("2p", p_a, 3, pa_ if show_ao_electrons else None)]
    right = [("2s", s_b, 1, sb if show_ao_electrons else None), ("2p", p_b, 3, pb_ if show_ao_electrons else None)]
    q = "" if charge == 0 else ("+" if charge == 1 else "−" if charge == -1 else f"{abs(charge)}{'+' if charge > 0 else '−'}")
    name = (a + b if a != b else a + "$_2$") + (f"$^{{{q}}}$" if q else "")
    d = mo_diagram(left, right, mos, ax=ax, electrons=nval, figsize=figsize,
                   left_label=a + ("$^+$" if charge > 0 and a != b else ""), right_label=b,
                   mo_label=name if labels else None)
    d.facts.update({"valence_electrons": nval, "sp_mixing": sp_mixing, "left_atom": a, "right_atom": b})
    return d


# --------------------------------------------------------------------------- Hückel
def huckel_solve(n, cyclic=False):
    """Hückel MOs: returns energies x (E = α + xβ, β<0 so larger x = lower energy) and coefficient
    vectors (columns). For rings, degenerate pairs are returned as real cos/sin combinations."""
    if cyclic:
        xs, vecs = [], []
        js = np.arange(n)
        for k in range(0, n // 2 + 1):
            x = 2 * np.cos(2 * np.pi * k / n)
            c = np.cos(2 * np.pi * k * js / n)
            vecs.append(c / np.linalg.norm(c))
            xs.append(x)
            if 0 < k < n / 2:
                s = np.sin(2 * np.pi * k * js / n)
                vecs.append(s / np.linalg.norm(s))
                xs.append(x)
        order = np.argsort(-np.array(xs), kind="stable")
        return np.array(xs)[order], np.array(vecs).T[:, order]
    A = np.zeros((n, n))
    for i in range(n - 1):
        A[i, i + 1] = A[i + 1, i] = 1
    w, v = np.linalg.eigh(A)
    order = np.argsort(-w)
    v = v[:, order]
    for k in range(n):  # sign convention: first non-zero coefficient positive
        nz = np.flatnonzero(np.abs(v[:, k]) > 1e-9)
        if v[nz[0], k] < 0:
            v[:, k] *= -1
    return w[order], v


def huckel(n, cyclic=False, electrons=None, ax=None, layout=None, show_nodes=True, size_by_coeff=True,
           show_energies=True, mark_homo_lumo=True, title=None, figsize=None, distort=None,
           lobe_colors=("#2e86de", "white")):
    """Hückel π-MO diagram with p-orbital lobes (phases) for a linear or cyclic π system.

    n          : number of p orbitals (4 = butadiene, 6 = hexatriene / benzene, 5 = cyclopentadienyl)
    cyclic     : ring (benzene, cyclobutadiene, C5H5-) or chain (butadiene, hexatriene)
    electrons  : π electrons to fill (e.g. 6 for benzene and C5H5-, 4 for butadiene/cyclobutadiene)
    layout     : 'row' (orbitals drawn as a row of lobes, default for chains) or 'ring' (lobes on a
                 polygon seen from above, default for rings: filled = + lobe up, empty = - lobe)
    distort    : for cyclic n=4 'rectangular' splits the degenerate pair (distorted cyclobutadiene)
    Energies are E = α + xβ; the α line is dashed. Anchors: 'MO<k>' (k = 1 lowest), 'alpha'.
    facts: x values, coefficients, node counts, HOMO/LUMO, delocalisation energy.
    """
    import matplotlib.pyplot as plt
    xs, V = huckel_solve(n, cyclic)
    if distort == "rectangular" and cyclic and n == 4:
        # alternating short/long bonds: beta_short = 1.2, beta_long = 0.8
        A = np.zeros((4, 4))
        for i, b in enumerate([1.2, 0.8, 1.2, 0.8]):
            j = (i + 1) % 4
            A[i, j] = A[j, i] = b
        w, v = np.linalg.eigh(A)
        o = np.argsort(-w)
        xs, V = w[o], v[:, o]
    layout = layout or ("ring" if cyclic else "row")
    fig, ax = new_canvas(figsize=figsize or ((7, 6) if layout == "row" else (6.5, 6.5)), ax=ax,
                         equal=False, axis_off=True)
    levels = []  # group degenerate
    for k, x in enumerate(xs):
        if levels and abs(levels[-1][0] - x) < 1e-6:
            levels[-1][1].append(k)
        else:
            levels.append([x, [k]])
    occ_levels = fill([(-x, len(ks)) for x, ks in levels], electrons) if electrons is not None else None
    yscale = 1.6
    anchors = {}
    orb_w = (n * 0.5) if layout == "row" else 1.8
    xmo = 0.0
    homo = lumo = None
    flat = []
    for li, (x, ks) in enumerate(levels):
        y = -x * yscale  # E = alpha + x beta, beta < 0 -> higher x is lower energy
        for m, k in enumerate(ks):
            cx = xmo + (m - (len(ks) - 1) / 2) * (orb_w + 1.0)
            e = occ_levels[li][m] if occ_levels else 0
            flat.append((k, x, e))
            ax.plot([cx - orb_w / 2 - 0.2, cx + orb_w / 2 + 0.2], [y, y], color="black", lw=1.0, zorder=1, alpha=0.25)
            _draw_orbital(ax, V[:, k], (cx, y), layout, n, size_by_coeff, lobe_colors, show_nodes, cyclic)
            if electrons is not None and e:
                ex = cx + orb_w / 2 + 0.45
                for s, dxx in ((1, -0.08), (-1, 0.08)) if e == 2 else ((1, 0),):
                    ax.annotate("", xy=(ex + dxx, y + 0.22 * s), xytext=(ex + dxx, y - 0.22 * s),
                                arrowprops=dict(arrowstyle="-|>", lw=1.3, color="#c0392b", mutation_scale=9))
            anchors[f"MO{k + 1}"] = (cx, y)
        if show_energies:
            ax.text(xmo - (len(ks) - 1) / 2 * (orb_w + 1.0) - orb_w / 2 - 0.6, y, _xlabel(x), ha="right",
                    va="center", fontsize=9)
    if electrons is not None:
        occ_k = [k for k, x, e in flat if e > 0]
        emp_k = [k for k, x, e in flat if e == 0]
        if occ_k:
            homo = [k for k, x, e in flat if e > 0 and abs(x - min(xs[j] for j in occ_k)) < 1e-6]
        if emp_k:
            lumo = [k for k, x, e in flat if e == 0 and abs(x - max(xs[j] for j in emp_k)) < 1e-6]
        if mark_homo_lumo:
            for tag, ks in (("HOMO", homo), ("LUMO", lumo)):
                if ks:
                    cx, y = anchors[f"MO{max(ks) + 1}"]
                    ax.text(cx + orb_w / 2 + 0.9, y, tag, fontsize=10, va="center", color="#1e8449", weight="bold")
    ax.axhline(0, ls="--", lw=0.8, color="gray", zorder=0)
    anchors["alpha"] = (0, 0)
    ys = [-x * yscale for x in xs]
    wmax = max(len(ks) for _, ks in levels)
    half = (wmax - 1) / 2 * (orb_w + 1.0) + orb_w / 2
    ax.set_xlim(-half - 2.0, half + 2.4)
    ax.text(half + 2.3, 0.08, "α", fontsize=11, color="gray", ha="right", va="bottom")
    ax.set_ylim(min(ys) - 1.2, max(ys) + 1.2)
    ax.annotate("", xy=(-half - 1.7, max(ys) + 1.0), xytext=(-half - 1.7, min(ys) - 1.0),
                arrowprops=dict(arrowstyle="-|>", lw=1.2))
    ax.text(-half - 1.85, max(ys) + 1.0, "E", ha="right", va="top", fontsize=12)
    if title:
        ax.set_title(title)
    nodes = [int(np.sum(np.diff(np.sign(np.round(V[:, k], 9))) != 0)) + (1 if cyclic and np.sign(round(V[0, k], 9)) != np.sign(round(V[-1, k], 9)) and abs(V[0, k]) > 1e-9 and abs(V[-1, k]) > 1e-9 else 0)
             for k in range(n)]
    facts = {"x_values (E = α + xβ)": [round(float(x), 4) for x in xs],
             "coefficients": [[round(float(c), 3) for c in V[:, k]] for k in range(n)],
             "sign_changes_per_MO": nodes}
    if electrons is not None:
        etot = sum(e * x for k, x, e in flat)
        facts.update({"occupation": {f"MO{k + 1}": e for k, x, e in flat}, "HOMO": [f"MO{k + 1}" for k in (homo or [])],
                      "LUMO": [f"MO{k + 1}" for k in (lumo or [])], "pi_energy": f"{electrons}α + {etot:.3f}β"})
    return Drawing(fig, ax, anchors, facts, kind="huckel")


def _xlabel(x):
    if abs(x) < 1e-9:
        return "α"
    sgn = "+" if x > 0 else "−"
    v = abs(x)
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return f"α {sgn} {s}β" if s != "1" else f"α {sgn} β"


def _draw_orbital(ax, c, center, layout, n, size_by_coeff, colors, show_nodes, cyclic):
    cx, cy = center
    cmax = np.max(np.abs(c)) or 1
    if layout == "row":
        dx = 0.5
        x0 = cx - (n - 1) * dx / 2
        for j, cj in enumerate(c):
            if abs(cj) < 1e-9:
                ax.plot(x0 + j * dx, cy, ".", color="gray", ms=3)
                continue
            s = (0.35 + 0.65 * abs(cj) / cmax) if size_by_coeff else 1.0
            h, w = 0.36 * s, 0.22 * s
            up_col, dn_col = (colors[0], colors[1]) if cj > 0 else (colors[1], colors[0])
            ax.add_patch(Ellipse((x0 + j * dx, cy + h / 2), w, h, fc=up_col, ec="black", lw=0.8, zorder=3))
            ax.add_patch(Ellipse((x0 + j * dx, cy - h / 2), w, h, fc=dn_col, ec="black", lw=0.8, zorder=3))
        if show_nodes:
            for j in range(n - 1):
                if np.sign(round(c[j], 9)) * np.sign(round(c[j + 1], 9)) < 0:
                    xm = x0 + (j + 0.5) * dx
                    if abs(c[j]) > 1e-9 and abs(c[j + 1]) > 1e-9:
                        ax.plot([xm, xm], [cy - 0.42, cy + 0.42], color="#c0392b", lw=1.0)
            for j in range(n):
                if abs(c[j]) < 1e-9:
                    ax.plot([x0 + j * dx] * 2, [cy - 0.42, cy + 0.42], color="#c0392b", lw=1.0)
    else:
        r = 0.62
        ang = np.pi / 2 + 2 * np.pi * np.arange(n) / n
        pts = np.c_[cx + r * np.cos(ang), cy + r * np.sin(ang)]
        ax.add_patch(Polygon(pts, closed=True, fill=False, ec="black", lw=0.9, zorder=2))
        for j, cj in enumerate(c):
            if abs(cj) < 1e-9:
                continue
            s = (0.45 + 0.55 * abs(cj) / cmax) if size_by_coeff else 1.0
            ax.add_patch(Circle(pts[j], 0.15 * s, fc=colors[0] if cj > 0 else colors[1], ec="black", lw=0.8, zorder=3))
        if show_nodes:
            # node lines between neighbours with opposite sign (perpendicular to the bond, through its midpoint)
            for j in range(n):
                k = (j + 1) % n
                a, b = c[j], c[k]
                if abs(a) < 1e-9 or abs(b) < 1e-9 or a * b > 0:
                    continue
                t = abs(a) / (abs(a) + abs(b))
                m = pts[j] + (pts[k] - pts[j]) * t
                d = m - np.array([cx, cy])
                d = d / (np.linalg.norm(d) or 1)
                ax.plot([m[0] - d[0] * 0.12, m[0] + d[0] * 0.28], [m[1] - d[1] * 0.12, m[1] + d[1] * 0.28],
                        color="#c0392b", lw=1.2, zorder=4)
