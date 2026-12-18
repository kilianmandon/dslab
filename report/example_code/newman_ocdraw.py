import ocdraw as od
angles=[180,120,60,0,300,240]
Ds=[]
for ang in angles:
    kind='gestaffelt' if ang in (180,60,300) else 'eklipsiert'
    # In der Aufgabe nimmt theta von 180° nach 0° ab; die vorgegebene CH3-Position
    # bei 120° (links unten) legt den Drehsinn fest.
    d=od.newman(front=['CF3','H','CH3'], back=['CH3','H','H'], dihedral=(-ang)%360,
                caption=f'θ = {ang}°  ({kind})')
    Ds.append(d)
g=od.grid(Ds,ncols=3)
g.save('/out/newman_loesung.png')
print('Six Newman projections saved; front substituents: CF3 top, H lower right, CH3 lower left (S configuration).')
