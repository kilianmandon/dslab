"""Cyclohexane chair (and boat / twist / half-chair / envelope) drawings with geometrically correct
axial / equatorial bonds, plus automatic conformer analysis from SMILES."""
from __future__ import annotations

import numpy as np
from rdkit import Chem

from ._base import Drawing, new_canvas, fit, text_label
from ._chem import to_mol, embed3d, fragment_label, A_VALUES

# --------------------------------------------------------------------------- geometry
# 3D chair: ring atom k at angle 60k, z alternates. Atom 1 = right tip (down), numbering goes
# counter-clockwise when seen from above. Axial bond parallel to z (same sign as the atom's z).
_R, _H = 1.0, 0.25


def _ring3d(kind="chair"):
    ang = np.deg2rad(np.arange(6) * 60.0)
    xy = np.c_[np.cos(ang), np.sin(ang)] * _R
    if kind == "chair":
        z = np.array([-1, 1, -1, 1, -1, 1]) * _H
    elif kind == "boat":
        z = np.array([2.2, 0, 0, 2.2, 0, 0]) * _H  # atoms 1 and 4 are bow/stern (flagpole positions)
    elif kind == "twist":
        z = np.array([1.5, 0.5, -1.0, 1.5, 0.5, -1.0]) * _H
    elif kind == "half-chair":
        z = np.array([-1.8, 0.0, 0.0, 0.0, 0.0, 1.8]) * _H
    else:
        raise ValueError(kind)
    return np.c_[xy, z]


def _subst_dirs(P, k):
    """axial and equatorial unit vectors at ring atom k (3D)."""
    n = len(P)
    a, b = P[(k - 1) % n], P[(k + 1) % n]
    c = P[k]
    bis = (c - a) / np.linalg.norm(c - a) + (c - b) / np.linalg.norm(c - b)
    bis /= np.linalg.norm(bis)
    # plane normal of the two ring bonds
    nrm = np.cross(c - a, b - c)
    nrm /= np.linalg.norm(nrm)
    # tetrahedral: substituents at +-54.75 deg from the bisector in the plane spanned by bisector & normal
    t = np.deg2rad(54.75)
    v1 = np.cos(t) * bis + np.sin(t) * nrm
    v2 = np.cos(t) * bis - np.sin(t) * nrm
    # axial = the one closer to +-z
    if abs(v1[2]) >= abs(v2[2]):
        return v1, v2
    return v2, v1


def _project(P, elev=18.0, azim=-30.0):
    """Orthographic view: rotate about z by azim, then tilt by elev (view slightly from above)."""
    az, el = np.deg2rad(azim), np.deg2rad(elev)
    Rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    Q = P @ Rz.T
    x = Q[:, 0]
    y = Q[:, 2] * np.cos(el) + Q[:, 1] * np.sin(el)
    depth = Q[:, 1] * np.cos(el) - Q[:, 2] * np.sin(el)
    return np.c_[x, y], depth


# Textbook chair (coordinates measured from the official exam solutions, y up, bond length ~1).
# Ring order = counter-clockwise seen from above; flags: +1 = atom in the upper plane (axial bond up).
_CHAIR = np.array([(72.2, 25.6), (43.6, 17.4), (14.9, 25.6), (0.0, 0.0), (28.6, 8.1), (57.3, 0.0)]) / 29.7
_CHAIR_UP = np.array([1, -1, 1, -1, 1, -1])
_CHAIR_BACK = [False, True, True, False, False, False]  # bonds k->k+1 drawn thin if both atoms back-ish


def chair_template(flipped=False):
    """2D coordinates (pos 1..6 in ring order, CCW from above) and up/down flags of the textbook chair.
    The flipped (ring-inverted) chair is the mirror-image drawing, numbered so that the same ring
    atom keeps its position number and every up atom becomes a down atom."""
    if not flipped:
        return _CHAIR.copy(), _CHAIR_UP.copy()
    M = _CHAIR * np.array([-1, 1])
    order = [5, 4, 3, 2, 1, 0]           # reversed traversal restores CCW orientation
    P = M[order]
    up = _CHAIR_UP[order]
    return P, up


def _draw_chair(subs, ax, flipped, ring_atoms, numbers, show_h, fontsize, bond_len, color):
    P, up = chair_template(flipped)
    c = P.mean(axis=0)
    anchors, fax, feq = {}, {}, {}
    for k in range(6):
        a, b = P[k], P[(k + 1) % 6]
        front = (a[1] + b[1]) / 2 < c[1] - 0.05
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=2.4 if front else 1.7, solid_capstyle="round", zorder=3)
    for k in range(6):
        pos = k + 1
        anchors[f"C{pos}"] = tuple(P[k])
        het = (ring_atoms or {}).get(pos)
        if het:
            text_label(ax, P[k], het, fontsize, color=color, zorder=5)
        if numbers:
            ax.text(P[k][0] + 0.06, P[k][1] + (0.1 if up[k] < 0 else -0.12), str(pos), fontsize=7, color="#777",
                    ha="left", va="center")
        if het:
            continue
        vax = np.array([0.0, 1.0 * up[k]])
        e = P[(k + 2) % 6] - P[(k + 1) % 6]
        e = e / np.linalg.norm(e)
        if np.dot(e, P[k] - c) < 0:
            e = -e
        for key, v, L in (("ax", vax, bond_len * 1.25), ("eq", e, bond_len * 1.1)):
            tip = P[k] + v * L
            anchors[f"C{pos}{key}b"] = tuple(tip)
            lp = tip + v * 0.36
            anchors[f"C{pos}{key}"] = tuple(lp)
            lab = subs.get(pos, {}).get(key, "H" if show_h else None)
            if lab is None:
                continue
            ax.plot([P[k][0], tip[0]], [P[k][1], tip[1]], color=color, lw=1.6, zorder=2)
            text_label(ax, lp, lab, fontsize * 0.9, color=color,
                       ha="left" if v[0] > 0.35 else "right" if v[0] < -0.35 else "center")
            (fax if key == "ax" else feq)[pos] = lab
    return anchors, fax, feq, {k + 1: ("up" if up[k] > 0 else "down") for k in range(6)}


def ring_conformation(subs=None, kind="chair", ax=None, flipped=False, ring_atoms=None, numbers=False,
                      show_h=False, fontsize=11, bond_len=0.55, caption=None, color="black", elev=None, azim=None):
    """Draw a six-membered ring conformation with substituents.

    subs     : {position(1..6): {'ax': label, 'eq': label}} ; position 1 is the right tip of the chair,
               numbering continues 2, 3, ... around the ring (2 = upper right ... as drawn).
               Missing entries are left blank unless show_h=True (then 'H').
    kind     : 'chair' | 'boat' | 'twist' | 'half-chair'
    flipped  : draw the ring-flipped chair (mirror image layout, axial<->equatorial swap for the same
               positions is NOT automatic - pass the substituents you want).
    ring_atoms : {position: 'O'} heteroatoms in the ring.
    Anchors: 'C1'..'C6' (ring atoms), 'C1ax', 'C1eq', ... (substituent label positions), 'C1axb' (bond tip).
    """
    fig, ax = new_canvas(figsize=(3.6, 2.6), ax=ax)
    subs = subs or {}
    if kind == "chair":
        anchors, facts_ax, facts_eq, updir = _draw_chair(subs, ax, flipped, ring_atoms, numbers, show_h, fontsize,
                                                         bond_len, color)
        pts = np.array(list(anchors.values()))
        if caption:
            ax.text(pts[:, 0].mean(), pts[:, 1].min() - 0.3, caption, ha="center", va="top", fontsize=fontsize * 0.85)
            pts = np.vstack([pts, [pts[:, 0].mean(), pts[:, 1].min() - 0.75]])
        fit(ax, pts, pad=0.45)
        return Drawing(fig, ax, anchors, {"kind": kind, "axial": facts_ax, "equatorial": facts_eq,
                                          "axial_direction": updir}, kind=kind)
    if elev is None:
        elev = {"boat": 12, "twist": 20, "half-chair": 25}.get(kind, 18)
    if azim is None:
        azim = {"boat": -12, "twist": 0, "half-chair": -30}.get(kind, -30)
    P = _ring3d(kind)
    if flipped:
        P = P * np.array([1, 1, -1])  # ring flip: every z inverts (up atoms become down atoms)
    P2, depth = _project(P, elev=elev, azim=azim)
    sx = 1.6
    P2 = P2 * sx
    anchors = {}
    order = list(range(6))
    for k in range(6):
        a, b = P2[k], P2[(k + 1) % 6]
        front = (depth[k] + depth[(k + 1) % 6]) / 2 < 0
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=2.6 if front else 1.7, solid_capstyle="round", zorder=3)
    subs = subs or {}
    facts_ax, facts_eq = {}, {}
    for k in range(6):
        pos = k + 1
        anchors[f"C{pos}"] = tuple(P2[k])
        hetero = (ring_atoms or {}).get(pos)
        if hetero:
            text_label(ax, P2[k], hetero, fontsize, color=color, zorder=5)
        if numbers:
            ax.text(P2[k][0], P2[k][1] - 0.18, str(pos), fontsize=7, color="#777", ha="center", va="top")
        if hetero:
            continue
        vax, veq = _subst_dirs(P, k)
        for key, v in (("ax", vax), ("eq", veq)):
            lab = subs.get(pos, {}).get(key, "H" if show_h else None)
            p3 = P[k] + v * bond_len / sx
            q2, _ = _project(np.vstack([P[k], p3]), elev=elev, azim=azim)
            q2 = q2 * sx
            tip = q2[1]
            d2 = tip - P2[k]
            d2n = d2 / (np.linalg.norm(d2) or 1)
            anchors[f"C{pos}{key}b"] = tuple(tip)
            lp = tip + d2n * 0.28
            anchors[f"C{pos}{key}"] = tuple(lp)
            if lab is None:
                continue
            ax.plot([P2[k][0], tip[0]], [P2[k][1], tip[1]], color=color, lw=1.6, zorder=2)
            text_label(ax, lp, lab, fontsize * 0.9, color=color,
                       ha="left" if d2n[0] > 0.35 else "right" if d2n[0] < -0.35 else "center")
            (facts_ax if key == "ax" else facts_eq)[pos] = lab
    pts = np.array(list(anchors.values()))
    if caption:
        ax.text(pts[:, 0].mean(), pts[:, 1].min() - 0.35, caption, ha="center", va="top", fontsize=fontsize * 0.85)
        pts = np.vstack([pts, [pts[:, 0].mean(), pts[:, 1].min() - 0.8]])
    fit(ax, pts, pad=0.45)
    up = {k + 1: ("up" if P[k][2] > 0 else "down") for k in range(6)} if kind == "chair" else None
    facts = {"kind": kind, "axial": facts_ax, "equatorial": facts_eq, "axial_direction": up}
    return Drawing(fig, ax, anchors, facts, kind=kind)


def chair(subs=None, **kw):
    """Chair conformation. See ring_conformation(); subs = {pos: {'ax':..., 'eq':...}}."""
    return ring_conformation(subs, kind="chair", **kw)


def boat(subs=None, **kw):
    """Boat conformation (positions 1 and 4 are the flagpole carbons)."""
    return ring_conformation(subs, kind="boat", **kw)


def twist_boat(subs=None, **kw):
    """Twist-boat conformation (approximate sketch, e.g. for ring-inversion diagrams)."""
    return ring_conformation(subs, kind="twist", **kw)


def half_chair(subs=None, **kw):
    """Half-chair conformation (approximate sketch, transition state of the ring inversion)."""
    return ring_conformation(subs, kind="half-chair", **kw)


# --------------------------------------------------------------------------- from SMILES
def _ring_order(mol, ring_index=0):
    ri = mol.GetRingInfo()
    rings = [list(r) for r in ri.AtomRings() if len(r) == 6]
    if not rings:
        raise ValueError("no six-membered ring found")
    ring = rings[ring_index]
    # order atoms along the ring
    order = [ring[0]]
    while len(order) < 6:
        cur = order[-1]
        for nb in mol.GetAtomWithIdx(cur).GetNeighbors():
            j = nb.GetIdx()
            if j in ring and j not in order and (len(order) < 2 or j != order[-2]):
                order.append(j)
                break
    return order


def chairs_from_smiles(smiles, ring_index=0, start_atom=None, reverse=False, show_h=False, a_values=None,
                       fontsize=11, captions=("Konformer A", "Konformer B"), labels=None):
    """Both chair conformations of a substituted cyclohexane (or pyranose etc.) from SMILES.

    The up/down (cis/trans) relationship of all ring substituents is taken from the SMILES stereo via a
    3D embedding, so the axial/equatorial assignment in both chairs is always consistent.
    start_atom : RDKit index of the ring atom placed at chair position 1 (default: first ring atom
                 with a substituent); reverse=True numbers the ring the other way round.
    labels     : {atom_idx: 'label'} to override substituent labels (default: condensed, e.g. 'CH3','OH').
    a_values   : dict label -> A value (kcal/mol); defaults to the exam table (Me 1.7, Et 1.8, iPr 2.1, tBu 5.5,
                 OH 0.3, Cl 0.4, Br 0.5, Ph 3.1, COOH 1.2, ...).
    Returns a grid Drawing (two chairs with an equilibrium arrow). facts: substituent table with
    axial/equatorial per conformer, sum of A values of axial groups, ΔG estimate (B - A).
    """
    import matplotlib.pyplot as plt
    mol = to_mol(smiles)
    order = _ring_order(mol, ring_index)
    has_sub = lambda i: any(n.GetIdx() not in order for n in mol.GetAtomWithIdx(i).GetNeighbors())
    if start_atom is None:
        start_atom = next((i for i in order if has_sub(i)), order[0])
    k0 = order.index(start_atom)
    order = order[k0:] + order[:k0]
    if reverse:
        order = [order[0]] + order[1:][::-1]
    mh = embed3d(mol)
    conf = mh.GetConformer()
    X = np.array([list(conf.GetAtomPosition(i)) for i in order])
    # Newell normal -> ring orientation (counter-clockwise order seen from +n)
    n = np.zeros(3)
    for i in range(6):
        a, b = X[i], X[(i + 1) % 6]
        n += np.array([(a[1] - b[1]) * (a[2] + b[2]), (a[2] - b[2]) * (a[0] + b[0]), (a[0] - b[0]) * (a[1] + b[1])])
    n /= np.linalg.norm(n)
    cen = X.mean(axis=0)
    av = dict(A_VALUES)
    av.update(a_values or {})
    lab = labels or {}
    table = []  # (pos, atom_idx, label, 'up'/'down')
    ring_atoms = {}
    for pos, ai in enumerate(order, start=1):
        atom = mh.GetAtomWithIdx(ai)
        if atom.GetSymbol() != "C":
            ring_atoms[pos] = atom.GetSymbol()
            continue
        for nb in atom.GetNeighbors():
            j = nb.GetIdx()
            if j in order:
                continue
            v = np.array(list(conf.GetAtomPosition(j))) - X[pos - 1]
            side = "up" if np.dot(v, n) > 0 else "down"
            if nb.GetAtomicNum() == 1:
                if show_h:
                    table.append((pos, j, "H", side))
                continue
            table.append((pos, j, lab.get(j, fragment_label(mh, j, ai)), side))
    confs = []
    for flipped in (False, True):
        z = chair_template(flipped)[1]
        subs = {}
        rows = []
        for pos, j, l, side in table:
            atom_up = z[pos - 1] > 0
            key = "ax" if (side == "up") == atom_up else "eq"
            subs.setdefault(pos, {})[key] = l
            rows.append((pos, l, key))
        if show_h:
            for pos in range(1, 7):
                if pos in ring_atoms:
                    continue
                subs.setdefault(pos, {})
                subs[pos].setdefault("ax", "H")
                subs[pos].setdefault("eq", "H")
        confs.append((subs, rows))
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.9), gridspec_kw={"width_ratios": [1, 0.28, 1]})
    dA = ring_conformation(confs[0][0], ax=axes[0], ring_atoms=ring_atoms, fontsize=fontsize, caption=captions[0])
    dB = ring_conformation(confs[1][0], ax=axes[2], flipped=True, ring_atoms=ring_atoms, fontsize=fontsize,
                           caption=captions[1])
    axes[1].set_axis_off()
    axes[1].annotate("", xy=(0.95, 0.55), xytext=(0.05, 0.55), xycoords="axes fraction",
                     arrowprops=dict(arrowstyle="->", lw=1.5))
    axes[1].annotate("", xy=(0.05, 0.45), xytext=(0.95, 0.45), xycoords="axes fraction",
                     arrowprops=dict(arrowstyle="->", lw=1.5))
    fig.tight_layout()

    def strain(rows):
        tot, unknown = 0.0, []
        for pos, l, key in rows:
            if key == "ax":
                if l in av:
                    tot += av[l]
                else:
                    unknown.append(l)
        return tot, unknown

    sA, uA = strain(confs[0][1])
    sB, uB = strain(confs[1][1])
    facts = {
        "ring_atom_order_pos1_to_6": order,
        "substituents": [{"pos": p, "atom": j, "label": l, "face": s} for p, j, l, s in table],
        "conformer_A": {f"C{p}-{l}": k for p, l, k in confs[0][1]},
        "conformer_B": {f"C{p}-{l}": k for p, l, k in confs[1][1]},
        "sum_A_values_axial_A": sA, "sum_A_values_axial_B": sB,
        "deltaG_B_minus_A_kcal": round(sB - sA, 2),
        "more_stable": "A" if sA < sB else "B" if sB < sA else "equal",
        "note": "A-value additivity ignores 1,3-diaxial interactions between two substituents"
                + (f"; no A value for {sorted(set(uA + uB))}" if uA or uB else ""),
    }
    anchors = {f"A:{k}": v for k, v in dA.anchors.items()}
    anchors.update({f"B:{k}": v for k, v in dB.anchors.items()})
    g = Drawing(fig, axes[0], anchors, facts, kind="chairs")
    g.panels = [dA, dB]
    return g
