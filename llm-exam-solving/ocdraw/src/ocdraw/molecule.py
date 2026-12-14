"""Skeletal formulas with RDKit, placed on a matplotlib canvas with per-atom anchors."""
from __future__ import annotations

import io
import numpy as np
from PIL import Image
from rdkit import Chem
from rdkit.Chem import AllChem, rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

from ._base import Drawing, new_canvas
from ._chem import to_mol, basic_facts, hybridizations, cip_labels

VALENCE_E = {"C": 4, "N": 5, "O": 6, "S": 6, "F": 7, "Cl": 7, "Br": 7, "I": 7, "P": 5, "B": 3, "Se": 6}


def molecule(smiles, ax=None, size=(420, 300), explicit_h=None, all_h=False, atom_notes=None,
             show_cip=False, show_hybridization=False, hybridization_atoms=None, stars=None,
             highlight=None, lone_pairs=False, atom_indices=False, legend=None, rotate=0, flip_x=False,
             flip_y=False, template_smarts=None, bond_length=None, color="black", font_scale=1.0,
             kekulize=True, coords=None):
    """Draw a skeletal formula from SMILES (stereo -> wedges/hashes automatically).

    Parameters
    ----------
    smiles : str | rdkit Mol      e.g. 'C[C@H](O)C(=O)O'. Use atom map numbers ([CH3:1]) to name atoms.
    explicit_h : list[int]        atom indices whose H atoms are drawn explicitly (e.g. for topicity tasks)
    all_h : bool                  draw all hydrogens
    atom_notes : dict[int, str]   small text next to atoms, e.g. {3: 'sp2', 5: '*', 7: 'Ha'}
    show_cip : bool               annotate (R)/(S) and (E)/(Z)
    show_hybridization : bool     write sp/sp2/sp3 next to every C, N, O (or only hybridization_atoms)
    stars : list[int]             mark stereocenters with '*'
    highlight : list[dict]        e.g. [{'atoms':[1,2,3], 'color':(1,.8,.8)}] coloured background highlight
    lone_pairs : bool             draw lone pairs (dot pairs) on heteroatoms / carbanions (Lewis style)
    atom_indices : bool           show RDKit atom indices (useful to find indices for the other options)
    legend : str                  caption under the structure
    rotate : float                rotate the 2D depiction (degrees); flip_x / flip_y mirror it
                                  (mirroring a 2D depiction does not change stereo: wedges are recomputed)
    template_smarts : str         align/orient using a template (rdDepictor.GenerateDepictionMatching2DStructure)
    coords : dict[int,(x,y)]      fix 2D coordinates of some atoms (others are laid out around them)

    Returns Drawing with anchors 'a<idx>' (atom positions, pixel units), 'm<mapno>' for mapped atoms,
    'center', and facts (formula, DBE, CIP labels, hybridization, smiles).
    """
    mol = to_mol(smiles)
    facts = basic_facts(mol)
    hyb = hybridizations(mol)
    facts["hybridization"] = {f"{mol.GetAtomWithIdx(i).GetSymbol()}{i}": h for i, h in hyb.items()
                              if mol.GetAtomWithIdx(i).GetAtomicNum() > 1}
    centers, ez = cip_labels(mol)

    if all_h:
        mol = Chem.AddHs(mol, addCoords=False)
    elif explicit_h:
        mol = Chem.AddHs(mol, onlyOnAtoms=list(explicit_h))

    if coords:
        cmap = {i: (float(x), float(y)) for i, (x, y) in coords.items()}
        from rdkit.Geometry import Point2D
        rdDepictor.Compute2DCoords(mol, coordMap={i: Point2D(*p) for i, p in cmap.items()})
    elif template_smarts:
        tmpl = Chem.MolFromSmiles(template_smarts) or Chem.MolFromSmarts(template_smarts)
        rdDepictor.Compute2DCoords(tmpl)
        rdDepictor.GenerateDepictionMatching2DStructure(mol, tmpl)
    else:
        rdDepictor.SetPreferCoordGen(True)
        rdDepictor.Compute2DCoords(mol)
    conf = mol.GetConformer()
    if rotate or flip_x or flip_y:
        th = np.deg2rad(rotate)
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        for i in range(mol.GetNumAtoms()):
            p = conf.GetAtomPosition(i)
            v = R @ np.array([p.x, p.y])
            if flip_x:
                v[0] = -v[0]
            if flip_y:
                v[1] = -v[1]
            conf.SetAtomPosition(i, (float(v[0]), float(v[1]), 0.0))

    # notes
    notes = {}
    for i, t in (atom_notes or {}).items():
        notes[i] = str(t)
    if show_hybridization:
        targets = hybridization_atoms or [i for i in hyb if mol.GetAtomWithIdx(i).GetSymbol() in ("C", "N", "O", "S", "P", "B")]
        for i in targets:
            notes[i] = (notes[i] + " " if i in notes else "") + hyb[i]
    for i in (stars or []):
        notes[i] = (notes[i] + " " if i in notes else "") + "*"
    if show_cip:
        for i, l in centers.items():
            notes[i] = (notes[i] + " " if i in notes else "") + f"({l})"
    for i, t in notes.items():
        mol.GetAtomWithIdx(i).SetProp("atomNote", t)
    if show_cip:
        for (i, j), l in ez.items():
            b = mol.GetBondBetweenAtoms(i, j)
            if b is not None:
                b.SetProp("bondNote", f"({l})")

    W, H = size
    d2 = rdMolDraw2D.MolDraw2DCairo(W, H)
    op = d2.drawOptions()
    op.addAtomIndices = atom_indices
    op.annotationFontScale = 0.75 * font_scale
    op.baseFontSize = 0.7 * font_scale
    op.bondLineWidth = 2
    op.padding = 0.12
    if bond_length:
        op.fixedBondLength = bond_length
    if color != "black":
        op.setSymbolColour(_rgb(color))
        op.useBWAtomPalette()
    if legend:
        op.legendFontSize = 18
    hl_atoms, hl_cols = [], {}
    for h in (highlight or []):
        col = tuple(h.get("color", (1.0, 0.85, 0.6)))
        for a in h["atoms"]:
            hl_atoms.append(a)
            hl_cols[a] = col
    dm = rdMolDraw2D.PrepareMolForDrawing(mol, kekulize=kekulize, addChiralHs=True, wedgeBonds=True)
    d2.DrawMolecule(dm, legend=legend or "", highlightAtoms=hl_atoms or None,
                    highlightAtomColors=hl_cols or None, highlightBonds=[])
    d2.FinishDrawing()
    img = np.asarray(Image.open(io.BytesIO(d2.GetDrawingText())).convert("RGB"))
    anchors = {}
    for i in range(mol.GetNumAtoms()):
        p = d2.GetDrawCoords(i)
        anchors[f"a{i}"] = (p.x, H - p.y)
        mp = mol.GetAtomWithIdx(i).GetAtomMapNum()
        if mp:
            anchors[f"m{mp}"] = (p.x, H - p.y)
    fig, ax = new_canvas(figsize=(W / 100, H / 100), ax=ax)
    ax.imshow(img, extent=(0, W, 0, H), zorder=0)
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    anchors["center"] = (W / 2, H / 2)
    dr = Drawing(fig, ax, anchors, facts, kind="molecule")
    dr.mol = mol
    if lone_pairs:
        _draw_lone_pairs(dr, mol, d2, H)
    return dr


def _rgb(c):
    from matplotlib.colors import to_rgb
    return tuple(to_rgb(c))


def _draw_lone_pairs(dr, mol, d2, H):
    """Place dot pairs into the largest angular gaps around atoms carrying lone pairs."""
    bl = None
    for b in mol.GetBonds():
        p, q = dr.xy(f"a{b.GetBeginAtomIdx()}"), dr.xy(f"a{b.GetEndAtomIdx()}")
        bl = np.linalg.norm(p - q)
        break
    bl = bl or 40.0
    r = 0.42 * bl
    for a in mol.GetAtoms():
        sym = a.GetSymbol()
        if sym not in VALENCE_E:
            continue
        bo = sum(b.GetBondTypeAsDouble() for b in a.GetBonds())
        n_lp = int((VALENCE_E[sym] - a.GetFormalCharge() - bo - a.GetTotalNumHs()) // 2)
        if sym == "C" and a.GetFormalCharge() >= 0:
            n_lp = 0
        if n_lp <= 0:
            continue
        c = dr.xy(f"a{a.GetIdx()}")
        dirs = []
        for nb in a.GetNeighbors():
            v = dr.xy(f"a{nb.GetIdx()}") - c
            dirs.append(np.arctan2(v[1], v[0]))
        if a.GetTotalNumHs() and not a.GetNumExplicitHs() and sym != "C":
            # implicit H drawn as label to the right/left; reserve that side
            dirs.append(0.0 if not dirs or np.cos(np.mean(dirs)) < 0 else np.pi)
        angles = _free_angles(dirs, n_lp)
        for th in angles:
            u = np.array([np.cos(th), np.sin(th)])
            perp = np.array([-u[1], u[0]])
            for s in (-1, 1):
                p = c + u * r + perp * s * 0.09 * bl
                dr.ax.plot(p[0], p[1], "o", color="black", ms=2.2, zorder=6)


def _free_angles(dirs, n):
    if not dirs:
        base = [np.pi / 2, -np.pi / 2, 0, np.pi]
        return base[:n]
    ds = sorted(d % (2 * np.pi) for d in dirs)
    gaps = []
    for i, d in enumerate(ds):
        nxt = ds[(i + 1) % len(ds)] + (2 * np.pi if i == len(ds) - 1 else 0)
        gaps.append((nxt - d, d))
    out = []
    # distribute n pairs over gaps proportional to size
    gaps.sort(reverse=True)
    alloc = {}
    for k in range(n):
        best = max(gaps, key=lambda g: g[0] / (alloc.get(g, 0) + 1))
        alloc[best] = alloc.get(best, 0) + 1
    for (size, start), m in alloc.items():
        for j in range(m):
            out.append(start + size * (j + 1) / (m + 1))
    return out

