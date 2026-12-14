"""Tool definition for ocdraw, mirroring `generate_graphics` in code_execution.py.

Usage in code_execution.py:

    from ocdraw_tool import OCDRAW_TOOL, OCDRAW_NATIVE_SCHEMA   # or paste the dicts
    OCDRAW_TOOL["method"] = generate_graphics                   # identical execution logic
    ALL_TOOLS["generate_chem_graphics"] = OCDRAW_TOOL
    NATIVE_TOOL_SCHEMAS["generate_chem_graphics"] = OCDRAW_NATIVE_SCHEMA

The execution is exactly generate_graphics (bwrap sandbox, `python -I`, /out bound, PNGs copied).
The only requirement: ocdraw must be installed NON-editable into the venv that run_python uses
(sys.prefix), because the sandbox only binds the venv and /usr read-only.
"""

OCDRAW_API = r"""
`import ocdraw as od` gives chemistry drawing functions. Each returns a Drawing `d`:
  d.save('/out/name.png')        save the PNG (only files in /out are returned)
  d.facts                        derived chemistry (CIP labels, ax/eq table, bond order, ...) -> print(d.facts) to check your answer
  d.anchors                      named points for annotations
  d.arrow(a, b, style='->', label=None, curve=0)   d.interaction(a, b, 'gauche')   (curved double arrow)
  d.label(anchor, text, offset=(dx,dy))   d.circle([anchors], dashed=False, label=None)   d.dipole(a, b)
Anchors are anchor names or (x, y) data coordinates. Labels accept matplotlib mathtext ('$E_{a,1}$', 'H$_a$'); plain 'CH3' is subscripted automatically.

STRUCTURES
od.molecule(smiles, show_cip=False, show_hybridization=False, atom_notes={idx:'sp2'|'*'|'Ha'}, stars=[idx],
            explicit_h=[idx], all_h=False, lone_pairs=False, atom_indices=False, highlight=[{'atoms':[..]}],
            legend=None, rotate=0, flip_x=False, size=(420,300))
    Skeletal formula; stereo in the SMILES becomes wedges/hashes. Anchors 'a<idx>' (RDKit atom index; use
    atom_indices=True once to see them), 'm<n>' for atom-mapped atoms [C:n]. facts: formula, DBE, R/S, E/Z, hybridization.
od.fischer(top, rows, bottom, cip=None)      rows = [(left, right), ...] top to bottom, e.g. ('H','OH')
od.fischer_from_smiles(smiles, top_atom=None, bottom_atom=None)   correct left/right from the SMILES stereo; facts: rows, R/S per row, D/L
od.smiles_from_fischer(top, rows, bottom)    inverse: Fischer -> isomeric SMILES (ketose carbonyl row: ('', '=O'))
od.fischer_to_wedge(top, rows, bottom, show_cip=True)   zigzag wedge/hash formula of a Fischer projection

CONFORMATIONS
od.newman(front=[a,b,c], back=[d,e,f], dihedral=180, caption=None)
    Groups listed clockwise; dihedral = clockwise angle front[0] -> back[0] (0 syn/eclipsed, 60 gauche, 180 anti).
    Anchors 'f0'..'f2', 'b0'..'b2'.
od.newman_series(front, back, dihedrals=(0,60,120,180,240,300), captions=None, interactions={angle:[(a,b,label)]})
    All staggered + eclipsed conformers in one figure (panel anchors 'k:f0'; annotate via g.panels[k]).
od.double_newman(c1={'ax':..,'eq':..}, c2={...}, c4={...}, c5={...}, c1_axial='up'|'down', c3=None, c6=None)
    Chair viewed along C1->C2 and C5->C4. Anchors 'C1ax', 'C1eq', ..., e.g. d.interaction('C1ax','C5ax','1,3-diaxial').
od.chair(subs={pos: {'ax': label, 'eq': label}}, flipped=False, ring_atoms={pos:'O'}, numbers=False, show_h=False)
    Textbook chair with correct axial (vertical) and equatorial bonds. pos 1 = right tip; anchors 'C1', 'C1ax', 'C1eq'.
od.chairs_from_smiles(smiles, start_atom=None, show_h=False, labels={atom_idx:'Me'})
    BOTH chairs of a substituted cyclohexane/pyranose, ax/eq computed from the SMILES stereo (cis/trans always right).
    facts: ax/eq per substituent for both conformers, sum of A values, ΔG estimate, more stable conformer.
od.boat(subs), od.twist_boat(), od.half_chair()   (same subs format as chair)

ENERGY DIAGRAMS
od.energy_profile([(label, E), (label, E, 'ts'), ...], arrows=[(i, j, '$E_a$')], ylabel='Energie',
                  show_values=False, axes_style='arrows'|'plain', curve_label=None, ax=None)
    Smooth profile through minima/transition states; arrows = vertical double arrows between states i and j
    (indices or labels). Overlay a second pathway: od.energy_profile(..., ax=d.ax, color='red').
od.dihedral_energy(energies, angles=None, labels=None)   conformational energy vs dihedral (periodic, 0-360°)
od.arrhenius_plot(T=None, k=None, sketch=False)   od.maxwell_plot((T1, T2), labels=[...])

MO THEORY
od.diatomic_mo(atom_a, atom_b, charge=0)     e.g. ('N','N',1) for N2+, ('C','O'), ('N','O'), ('C','N',1)
    Valence MO diagram with filled AOs/MOs; facts: occupation, bond order, unpaired electrons.
od.mo_diagram(left=[(name, E, degeneracy, electrons)], right=[...], mos=[(name, E, degeneracy)],
              links=[('L'|'R', ao_name, mo_name)], electrons=N, left_label, right_label, mo_label)
    Any correlation diagram (OH-, BeH2, XH2...). Antibonding MO names need '*'; nonbonding names start with 'n'.
od.huckel(n, cyclic=False, electrons=None, distort=None)
    Hückel pi MOs as p-orbital lobes with phases, node lines, energies α + xβ, electrons, HOMO/LUMO.
    E.g. huckel(4, electrons=4) butadiene, huckel(6, True, 6) benzene, huckel(5, True, 6) Cp-, huckel(4, True, 4, distort='rectangular').

LAYOUT
od.grid([d1, d2, ...], captions=['Isomer 1', ...], ncols=4)        several answers in one image
od.scheme([d1, '+', d2, '->', d3], arrow_labels={'->': 'H$^+$'})    reaction/resonance schemes ('->', '<=>', '<->', '+')
Annotate drawings before putting them into grid/scheme (they are rasterised). For anything not covered, use
matplotlib directly (d.ax is a normal Axes) or plain rdkit.
"""

EXAMPLE = r"""
Example:
<generate_chem_graphics>
import ocdraw as od
d = od.chairs_from_smiles('C[C@H]1CC[C@H](C(C)(C)C)CC1')   # trans-1-tert-butyl-4-methylcyclohexane
print(d.facts['conformer_A'], d.facts['conformer_B'], d.facts['more_stable'])
d.save('/out/sesselkonformere.png')
n = od.newman(['CH3', 'H', 'H'], ['CH3', 'H', 'H'], dihedral=60, caption='gauche')
n.interaction('f0', 'b0', 'gauche')
n.save('/out/newman_gauche.png')
</generate_chem_graphics>
"""

OCDRAW_TOOL = {
    "name": "generate_chem_graphics",
    "description": (
        "Executes Python code given between <generate_chem_graphics> and </generate_chem_graphics> tags and saves "
        "all generated pngs. The environment contains the chemistry drawing library `ocdraw` plus numpy, matplotlib, "
        "rdkit and cairosvg. Images must be saved to /out/*.png; all generated pngs are copied and their filenames "
        "listed in the tool output, together with stdout and stderr. Print d.facts to verify stereochemistry, "
        "axial/equatorial positions, bond orders etc. before using a drawing in your answer.\n"
        + OCDRAW_API + EXAMPLE
    ),
    "native_description": (
        "Executes Python code given in the `code` argument for chemistry graphics. The environment contains the "
        "drawing library `ocdraw` plus numpy, matplotlib, rdkit and cairosvg. Images must be saved to /out/*.png; "
        "all generated pngs are copied and their filenames listed in the tool output, together with stdout and "
        "stderr. Print d.facts to verify stereochemistry, axial/equatorial positions, bond orders etc.\n"
        + OCDRAW_API
    ),
    # "method": generate_graphics,   # set in code_execution.py (same execution logic)
}

OCDRAW_NATIVE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "generate_chem_graphics",
        "description": OCDRAW_TOOL["native_description"],
        "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
    },
}
