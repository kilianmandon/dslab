"""Worked examples: real exam tasks solved with ocdraw (same code a model would send to the tool)."""
import sys, os; sys.path.insert(0, 'src')
OUT = os.environ.get('OUT', 'examples/exam_out')
import ocdraw as od

# 2019_W 3.1: staggered + eclipsed conformers of (S)-1,1,1-trifluoro-2-methylbutane along C1-C2
g = od.newman_series(front=['F', 'F', 'F'], back=['CH3', 'C2H5', 'H'], dihedrals=[60, 120, 180, 240, 300, 0], ncols=6)
g.save(f'{OUT}/t1_newman_series.png')

# 2019_W 3.2: energy vs dihedral (qualitative; CF3/C2H5 largest)
d = od.dihedral_energy([1.2, 4.5, 0.6, 3.9, 1.0, 5.5], angles=[60, 120, 180, 240, 300, 360], ylabel='Energie')
d.save(f'{OUT}/t2_dihedral.png')

# 2005_W 3.2 f: Fischer projection of D-altrose + configuration
smi = od.smiles_from_fischer('CHO', [('HO', 'H'), ('H', 'OH'), ('H', 'OH'), ('H', 'OH')], 'CH2OH')
d = od.fischer_from_smiles(smi, title='D-Altrose')
print('altrose', d.facts['rows_top_to_bottom'], d.facts['cip_per_row'], d.facts['D_or_L'])
d.save(f'{OUT}/t3_fischer_altrose.png')

# 2022_W 3.1: both chairs of a substituted cyclohexane + more stable conformer
d = od.chairs_from_smiles('C[C@H]1C[C@@H](C(=O)O)CC[C@H]1C(C)C')
print('chairs', d.facts['conformer_A'], d.facts['conformer_B'], d.facts['deltaG_B_minus_A_kcal'], d.facts['more_stable'])
d.save(f'{OUT}/t4_chairs.png')

# 2010_S 3.2.6: double Newman of a chair with interactions
d = od.double_newman(c1={'ax': 'OCH3', 'eq': 'H'}, c2={'ax': 'H', 'eq': 'NH2'}, c4={}, c5={'ax': 'H', 'eq': 'H'})
d.interaction('C1ax', 'C5ax', '1,3-diax.')
d.interaction('C1eq', 'C2eq', 'gauche', curve=-0.4)
d.save(f'{OUT}/t5_double_newman.png')

# 2023_W 3.1: MO diagram of linear BeH2
d = od.mo_diagram(left=[('2p', -6.0, 3, 0), ('2s', -9.3, 1, 2)], right=[('2×1s', -13.6, 2, 2)],
                  mos=[('σg', -16.5, 1), ('σu', -15.0, 1), ('n (2p$_{x,y}$)', -6.0, 2), ('σg*', -3.0, 1), ('σu*', -1.5, 1)],
                  links=[('L', '2s', 'σg'), ('L', '2s', 'σg*'), ('L', '2p', 'σu'), ('L', '2p', 'σu*'),
                         ('R', '2×1s', 'σg'), ('R', '2×1s', 'σu'), ('R', '2×1s', 'σg*'), ('R', '2×1s', 'σu*')],
                  electrons=4, left_label='Be', right_label='2 H', mo_label='BeH$_2$')
print('BeH2', d.facts['bond_order'])
d.save(f'{OUT}/t6_beh2.png')

# 2023_S 3.1: CN+ (heteronuclear diatomic)
d = od.diatomic_mo('C', 'N', charge=1); print('CN+', d.facts['bond_order']); d.save(f'{OUT}/t7_cn_plus.png')

# 2026_W 4.1: pi orbitals of the cyclopentadienyl anion
d = od.huckel(5, cyclic=True, electrons=6, title='Cyclopentadienyl-Anion'); d.save(f'{OUT}/t8_cp.png')

# 2023_S 5.2 f: energy diagram with dH = 1, dH2 = -2 dH1, Ea2 - Ea1 = 4, Ea2 = 2 Ea1  ->  Ea1 = 4, Ea2 = 8, dH1 = -1, dH2 = 2
d = od.energy_profile([('E + S', 0), ('ÜZ1', 4, 'ts'), ('ES', -1), ('ÜZ2', 7, 'ts'), ('E + P', 1)],
                      arrows=[(0, 1, '$E_{a1}$'), (2, 3, '$E_{a2}$'), (0, 4, '$\\Delta H$')],
                      ylabel='Energie / (kcal/mol)', axes_style='plain', show_values=True, unit='')
d.save(f'{OUT}/t9_profile.png')

# 2023_S 1.1: four C4H5Br isomers with hybridization labels
mols = ['BrC=CC=C', 'BrC#CCC', 'BrC1=CCC1', 'BrC1CC1=C']
items = [od.molecule(s, show_hybridization=True, size=(300, 220)) for s in mols]
od.grid(items, captions=['Isomer 1: Dien', 'Isomer 2: Alkin', 'Isomer 3: Cycloalken', 'Isomer 4: Methylencyclopropan'], ncols=4).save(f'{OUT}/t10_isomers.png')

# 2009_S 4.2 c: resonance structure + dipole
a = od.molecule('O=CN(C)C', lone_pairs=True, size=(260, 200))
b = od.molecule('[O-]C=[N+](C)C', lone_pairs=True, size=(260, 200))
od.scheme([a, '<->', b]).save(f'{OUT}/t11_resonance.png')

# 2024_S 2.4: topicity - draw explicit H atoms and label a pair
d = od.molecule('OC(C)CC', explicit_h=[3], atom_indices=False, size=(360, 260))
d.label('a5', 'H$_a$', offset=(-22, 0), color='#c0392b'); d.label('a6', 'H$_b$', offset=(22, 0), color='#c0392b')
d.save(f'{OUT}/t12_topicity.png')
print('ok')
