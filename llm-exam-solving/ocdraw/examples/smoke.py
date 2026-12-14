import sys; sys.path.insert(0, 'src')
import ocdraw as od
out = 'examples/out'
# 1 molecule with CIP + hybridization
d = od.molecule('O=C[C@H](O)[C@@H](O)CO', show_cip=True, legend='D-Erythrose'); d.save(f'{out}/01_mol.png'); print(d.facts)
d = od.molecule('CC(=O)[O-]', lone_pairs=True, show_hybridization=True); d.save(f'{out}/02_lewis.png')
d = od.molecule('C1=CC(=O)NC=C1', atom_indices=True); d.circle(['a0','a1','a2','a3','a4','a5'], dashed=False, label='aromatisch'); d.save(f'{out}/03_circle.png')
# 2 fischer
d = od.fischer_from_smiles('O=C[C@H](O)CO'); d.save(f'{out}/04_fischer_glyc.png'); print('glyceraldehyde', d.facts['rows_top_to_bottom'], d.facts['D_or_L'])
d = od.fischer_from_smiles('OC[C@@H](O)[C@@H](O)[C@H](O)[C@@H](O)C=O'); d.save(f'{out}/05_fischer_glc.png'); print('glucose?', d.facts['rows_top_to_bottom'], d.facts['cip_per_row'], d.facts['D_or_L'])
# 3 newman
d = od.newman(['CH3','H','H'], ['CH3','H','H'], 60, caption='gauche'); d.interaction('f0','b0','gauche'); d.save(f'{out}/06_newman.png')
d = od.newman_series(['CH3','H','H'], ['CH3','H','H']); d.save(f'{out}/07_series.png')
d = od.double_newman({'ax':'CH3'}, {}, {}, {'eq':'CH3'}, c1_axial='up', c3={'ax':'H','eq':'H'}, c6={'ax':'H','eq':'H'}); d.interaction('C1ax','C5ax','1,3-diaxial'); d.save(f'{out}/08_dnewman.png')
# 4 chairs
d = od.chair({1:{'ax':'CH3','eq':'H'}, 4:{'eq':'tBu','ax':'H'}}, numbers=True); d.save(f'{out}/09_chair.png')
d = od.chairs_from_smiles('C[C@H]1CC[C@@H](C(C)(C)C)CC1'); d.save(f'{out}/10_chairs_cis.png'); print(d.facts)
d = od.chairs_from_smiles('C[C@H]1CC[C@H](C(C)(C)C)CC1'); d.save(f'{out}/11_chairs_trans.png'); print(d.facts['conformer_A'], d.facts['conformer_B'], d.facts['more_stable'])
d = od.boat({1:{'ax':'H'},4:{'ax':'H'}}, numbers=True); d.save(f'{out}/12_boat.png')
# 5 energy
d = od.energy_profile([('A', 0), ('ÜZ1', 50, 'ts'), ('I', 15), ('ÜZ2', 35, 'ts'), ('P', -20)], arrows=[(0,1,'$E_{a,1}$'),(0,4,'$\\Delta H$')]); d.save(f'{out}/13_profile.png'); print(d.facts)
d = od.dihedral_energy([0, 3.8, 0.9, 4.5, 0.9, 3.8], start_angle=180, labels=['anti','ekl.','gauche','syn','gauche','ekl.']); d.save(f'{out}/14_dihedral.png')
# 6 MO
d = od.diatomic_mo('N','O'); d.save(f'{out}/15_NO.png'); print(d.facts)
d = od.diatomic_mo('N','N', charge=1); d.save(f'{out}/16_N2p.png'); print(d.facts['bond_order'])
d = od.huckel(4, electrons=4); d.save(f'{out}/17_butadiene.png'); print(d.facts)
d = od.huckel(6, cyclic=True, electrons=6); d.save(f'{out}/18_benzene.png'); print(d.facts['HOMO'], d.facts['LUMO'])
d = od.huckel(5, cyclic=True, electrons=6); d.save(f'{out}/19_cp.png')
d = od.mo_diagram([('2p', -11.4, 3, 2), ('2s', -19.4, 1, 2)], [('1s', -13.6, 2, 2)], [('σ', -18, 1), ('σ*', -6, 1)], electrons=4, left_label='Be', right_label='2 H'); d.save(f'{out}/20_custom_mo.png')
# 7 layout
a = od.molecule('C=CC(=O)O'); b = od.molecule('CO'); c = od.molecule('C=CC(=O)OC')
d = od.scheme([a, '+', b, '->', c], arrow_labels={'->': 'H+'}); d.save(f'{out}/21_scheme.png')
d = od.grid([od.molecule('C#CCBr'), od.molecule('C=CC=CBr'), od.molecule('BrC1CC=C1')], captions=['Isomer 1','Isomer 2','Isomer 3']); d.save(f'{out}/22_grid.png')
d = od.arrhenius_plot(sketch=True); d.save(f'{out}/23_arr.png')
d = od.maxwell_plot((700, 1000), labels=['$T_1$ = 700 K', '$T_2$ > $T_1$']); d.save(f'{out}/24_maxwell.png')
print('done')
