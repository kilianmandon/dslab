import ocdraw as od

h = od.huckel(6, cyclic=False, electrons=6)
h.save('/out/hueckel_hexatrien_loesung.png')
print('HUECKEL FACTS:')
print(h.facts)

no = od.diatomic_mo('N', 'O', charge=0)
no.save('/out/mo_no_loesung.png')
print('NO FACTS:')
print(no.facts)
