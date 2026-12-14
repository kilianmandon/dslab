"""Fischer projections: drawn from an explicit spec or derived (with correct stereo) from SMILES."""
from __future__ import annotations

import numpy as np
from rdkit import Chem

from ._base import Drawing, new_canvas, fit, text_label
from ._chem import to_mol, embed3d, fragment_label, cip_labels


def fischer(top, rows, bottom, ax=None, cip=None, row_labels=None, style="cross", title=None,
            fontsize=12, color="black"):
    """Draw a Fischer projection.

    top, bottom : str   group at the top / bottom, e.g. 'CHO', 'CH2OH'
    rows        : list of (left, right) tuples from top to bottom, e.g. [('H','OH'), ('HO','H')]
    cip         : optional list of 'R'/'S' (one per row) written next to the stereocentre
    style       : 'cross' (classic, carbon = crossing) or 'C' (explicit C at each centre)
    Returns Drawing with anchors 'top', 'bottom', 'c<i>' (centre i), 'L<i>', 'R<i>'.
    """
    fig, ax = new_canvas(figsize=(2.6, 1.2 + 0.8 * len(rows)), ax=ax)
    dy, dx = 1.0, 0.95
    n = len(rows)
    anchors = {}
    y_top = n * dy
    text_label(ax, (0, y_top + 0.38), top, fontsize, color=color)
    anchors["top"] = (0, y_top + 0.38)
    for i, (l, r) in enumerate(rows):
        y = (n - 1 - i) * dy + 0.5 * dy
        ax.plot([0, 0], [y - 0.5 * dy + (0.0 if i < n - 1 else 0.12), y + 0.5 * dy - (0.0 if i else 0.12)],
                color=color, lw=1.6, zorder=1)
        ax.plot([-dx * 0.62, dx * 0.62], [y, y], color=color, lw=1.6, zorder=1)
        if style == "C":
            text_label(ax, (0, y), "C", fontsize, color=color)
        text_label(ax, (-dx, y), l, fontsize, ha="right", color=color)
        text_label(ax, (dx, y), r, fontsize, ha="left", color=color)
        anchors[f"c{i}"], anchors[f"L{i}"], anchors[f"R{i}"] = (0, y), (-dx, y), (dx, y)
        if cip and i < len(cip) and cip[i]:
            ax.text(0.12, y + 0.13, f"({cip[i]})", fontsize=fontsize * 0.62, color="#555", ha="left", va="bottom")
        if row_labels and i < len(row_labels):
            ax.text(-dx * 2.2, y, row_labels[i], fontsize=fontsize * 0.7, ha="right", va="center")
    text_label(ax, (0, -0.38), bottom, fontsize, color=color)
    anchors["bottom"] = (0, -0.38)
    fit(ax, [(-2.3, -0.8), (2.3, y_top + 0.8)], pad=0.05)
    if title:
        ax.set_title(title, fontsize=fontsize * 0.85)
    return Drawing(fig, ax, anchors, {"rows": rows, "top": top, "bottom": bottom}, kind="fischer")


def _main_chain(mol, top_atom=None, bottom_atom=None):
    """Longest carbon path covering the stereocentres; oriented so the most oxidised end is on top."""
    import itertools
    carbons = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "C"]
    dm = Chem.GetDistanceMatrix(mol)
    if top_atom is not None and bottom_atom is not None:
        ends = [(top_atom, bottom_atom)]
    else:
        terminal = [i for i in carbons if sum(1 for n in mol.GetAtomWithIdx(i).GetNeighbors() if n.GetSymbol() == "C") <= 1]
        cand = terminal if len(terminal) >= 2 else carbons
        ends = sorted(itertools.combinations(cand, 2), key=lambda p: -dm[p[0], p[1]])
        if top_atom is not None:
            ends = [e if e[0] == top_atom else (e[1], e[0]) for e in ends if top_atom in e]
    for s, e in ends:
        path = list(Chem.GetShortestPath(mol, int(s), int(e)))
        if all(mol.GetAtomWithIdx(i).GetSymbol() == "C" for i in path):
            break
    else:
        raise ValueError("no carbon main chain found; pass top_atom/bottom_atom")

    def ox(i):  # oxidation-ish score: bonds to heteroatoms (double counts double)
        sc = 0
        for b in mol.GetAtomWithIdx(i).GetBonds():
            o = b.GetOtherAtom(mol.GetAtomWithIdx(i))
            if o.GetSymbol() not in ("C", "H"):
                sc += b.GetBondTypeAsDouble()
        return sc
    if top_atom is None and ox(path[-1]) > ox(path[0]):
        path = path[::-1]
    return path


def fischer_from_smiles(smiles, ax=None, top_atom=None, bottom_atom=None, show_cip=True, title=None,
                        fontsize=12, labels=None):
    """Fischer projection of a chain molecule with stereocentres, derived from SMILES.

    The main chain is chosen automatically (longest C chain, most oxidised carbon on top) or via
    top_atom / bottom_atom (RDKit atom indices). Left/right placement is computed from a 3D embedding,
    so it is always consistent with the SMILES stereo. Non-stereogenic chain carbons (e.g. C=O inside
    a ketose chain) become rows with their substituents (e.g. '=O').
    facts: rows, CIP labels, D/L (from the lowest stereocentre), and the SMILES.
    """
    mol = to_mol(smiles)
    path = _main_chain(mol, top_atom, bottom_atom)
    mh = embed3d(mol)
    conf = mh.GetConformer()
    pos = lambda i: np.array(conf.GetAtomPosition(i))
    centers, _ = cip_labels(mol)
    rows, cips = [], []
    lab = labels or {}

    def grp(i, frm):
        return lab.get(i, fragment_label(mh, i, frm))

    top = _end_label(mh, path[0], path[1], lab)
    bottom = _end_label(mh, path[-1], path[-2], lab)
    ideal = np.linalg.det(np.array([[-1, 0, 1], [1, 0, 1], [0, 1, -1]], float))  # det(L, R, Up)
    for k in range(1, len(path) - 1):
        c, up, dn = path[k], path[k - 1], path[k + 1]
        subs = [n.GetIdx() for n in mh.GetAtomWithIdx(c).GetNeighbors() if n.GetIdx() not in (up, dn)]
        if len(subs) == 2:
            a, b = subs
            va, vb, vu = pos(a) - pos(c), pos(b) - pos(c), pos(up) - pos(c)
            s = np.linalg.det(np.array([va, vb, vu]))
            left, right = (a, b) if np.sign(s) == np.sign(ideal) else (b, a)
            rows.append((grp(left, c), grp(right, c)))
        elif len(subs) == 1:  # e.g. C=O in chain
            b = mh.GetBondBetweenAtoms(c, subs[0])
            g = grp(subs[0], c)
            if b.GetBondTypeAsDouble() == 2:
                g = "=" + mh.GetAtomWithIdx(subs[0]).GetSymbol()
            rows.append(("", g))
        else:
            rows.append(("", ""))
        cips.append(centers.get(c, ""))
    # right labels of 'H..' style read better as 'OH', left as 'HO'
    rows = [(_left(l), r) for l, r in rows]
    d = fischer(top, rows, bottom, ax=ax, cip=cips if show_cip else None, title=title, fontsize=fontsize)
    lowest = None
    for (l, r), cc in zip(reversed(rows), reversed(cips)):
        if cc:
            lowest = (l, r)
            break
    dl = None
    if lowest:
        het = lambda g: g not in ("H", "") and not g.startswith("C")
        dl = "D" if het(lowest[1]) and not het(lowest[0]) else "L" if het(lowest[0]) and not het(lowest[1]) else None
    d.facts.update({"smiles": Chem.MolToSmiles(mol), "chain_atoms": path, "rows_top_to_bottom": rows,
                    "cip_per_row": cips, "D_or_L": dl})
    return d


def _left(g):
    flip = {"OH": "HO", "NH2": "H2N", "SH": "HS", "OCH3": "H3CO", "CH3": "H3C", "NHCH3": "H3CHN",
            "COOH": "HOOC", "CH2OH": "HOH2C", "CN": "NC", "OAc": "AcO", "N(CH3)2": "(H3C)2N", "NO2": "O2N",
            "C2H5": "H5C2"}
    return flip.get(g, g)


def _end_label(mol, i, frm, lab):
    if i in lab:
        return lab[i]
    # whole group at chain end including the carbon itself
    a = mol.GetAtomWithIdx(i)
    seen, stack = {i}, [i]
    while stack:
        x = stack.pop()
        for nb in mol.GetAtomWithIdx(x).GetNeighbors():
            j = nb.GetIdx()
            if j != frm and j not in seen:
                seen.add(j)
                stack.append(j)
    return fragment_label(mol, i, frm)


# --------------------------------------------------------------------------- Fischer -> SMILES / wedge
FRAG = {"H": None, "OH": "O", "HO": "O", "NH2": "N", "H2N": "N", "SH": "S", "HS": "S", "CH3": "C", "H3C": "C",
        "Me": "C", "OCH3": "OC", "H3CO": "OC", "OMe": "OC", "MeO": "OC", "F": "F", "Cl": "Cl", "Br": "Br", "I": "I",
        "CN": "C#N", "NC": "C#N", "CHO": "C=O", "OHC": "C=O", "COOH": "C(=O)O", "HOOC": "C(=O)O",
        "CH2OH": "CO", "HOH2C": "CO", "HOCH2": "CO", "C2H5": "CC", "H5C2": "CC", "Et": "CC", "COOCH3": "C(=O)OC",
        "H3COOC": "C(=O)OC", "CONH2": "C(N)=O", "H2NOC": "C(N)=O", "NHCH3": "NC", "H3CHN": "NC", "N(CH3)2": "N(C)C",
        "(H3C)2N": "N(C)C", "SCH3": "SC", "H3CS": "SC", "Ph": "c1ccccc1", "OAc": "OC(C)=O", "AcO": "OC(C)=O",
        "NO2": "[N+](=O)[O-]", "O2N": "[N+](=O)[O-]", "CH2NH2": "CN", "COO-": "C(=O)[O-]", "COO−": "C(=O)[O-]",
        "CH=CH2": "C=C", "C≡CH": "C#C", "CCH": "C#C", "iPr": "C(C)C", "tBu": "C(C)(C)C"}


def _canon(g):
    g = (g or "").strip()
    s = FRAG.get(g, g[4:] if g.startswith("smi:") else g)
    return s


def _build_chain(top, rows, bottom):
    from rdkit.Chem import RWMol
    m = RWMol()
    chain = []

    def add_frag(smi, attach_to=None, order=Chem.BondType.SINGLE):
        f = Chem.MolFromSmiles(smi)
        if f is None:
            raise ValueError(f"unknown group {smi!r}; use one of {sorted(FRAG)} or 'smi:<SMILES>'")
        off = m.GetNumAtoms()
        for a in f.GetAtoms():
            na = Chem.Atom(a.GetAtomicNum())
            na.SetFormalCharge(a.GetFormalCharge())
            na.SetIsAromatic(a.GetIsAromatic())
            m.AddAtom(na)
        for b in f.GetBonds():
            m.AddBond(b.GetBeginAtomIdx() + off, b.GetEndAtomIdx() + off, b.GetBondType())
        if attach_to is not None:
            m.AddBond(attach_to, off, order)
        return off

    t = _canon(top)
    chain.append(add_frag(t))
    for l, r in rows:
        c = m.AddAtom(Chem.Atom(6))
        m.AddBond(chain[-1], c, Chem.BondType.SINGLE)
        chain.append(c)
        for g in (l, r):
            g = (g or "").strip()
            if not g or g == "H":
                continue
            if g.startswith("="):
                add_frag(g[1:], attach_to=c, order=Chem.BondType.DOUBLE)
            else:
                add_frag(_canon(g), attach_to=c)
    b = _canon(bottom)
    bi = add_frag(b, attach_to=chain[-1])
    chain.append(bi)
    mol = m.GetMol()
    Chem.SanitizeMol(mol)
    return mol, chain


def _norm_row(row):
    l, r = row
    return (_canon(l) or "H", _canon(r) or "H")


def smiles_from_fischer(top, rows, bottom):
    """Isomeric SMILES of the molecule shown in a Fischer projection (inverse of fischer_from_smiles).

    Example (D-glucose): smiles_from_fischer('CHO', [('H','OH'), ('HO','H'), ('H','OH'), ('H','OH')], 'CH2OH')
    Groups: H, OH/HO, NH2, SH, CH3, OCH3, F/Cl/Br/I, CN, CHO, COOH, CH2OH, C2H5, COOCH3, CONH2, NHCH3, N(CH3)2,
    SCH3, Ph, OAc, NO2, iPr, tBu, or 'smi:<fragment SMILES, attachment atom first>'. A chain carbonyl
    (ketose) is written as ('', '=O').
    """
    from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions
    mol, chain = _build_chain(top, rows, bottom)
    want = [_norm_row(r) for r in rows]
    opts = StereoEnumerationOptions(onlyUnassigned=True, unique=False, maxIsomers=4096)
    for iso in EnumerateStereoisomers(mol, options=opts):
        d = fischer_from_smiles(iso, top_atom=chain[0], bottom_atom=chain[-1], show_cip=False)
        got = [_norm_row(r) for r in d.facts["rows_top_to_bottom"]]
        d.close()
        ok = all(g == w or (w[0] == "H" and w[1] == "H") or ("=" in w[1]) for g, w in zip(got, want))
        if ok:
            return Chem.MolToSmiles(iso)
    raise ValueError("no stereoisomer reproduces this Fischer projection (check group names)")


def fischer_to_wedge(top, rows, bottom, **molecule_kwargs):
    """Wedge/hash (zigzag) skeletal formula of a Fischer projection. Returns the molecule() Drawing;
    facts include the SMILES and CIP labels. molecule_kwargs are passed to molecule() (e.g. show_cip=True)."""
    from .molecule import molecule
    smi = smiles_from_fischer(top, rows, bottom)
    d = molecule(smi, **molecule_kwargs)
    d.facts["smiles"] = smi
    return d
