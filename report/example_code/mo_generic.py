import numpy as np
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch, FancyArrowPatch
import os
os.makedirs('/out', exist_ok=True)

# ---------- Hückel π orbitals of 1,3,5-hexatriene ----------
pos = '#2878B5'
neg = '#D1495B'

def p_lobe(ax, x, y, upper=True, phase=1, w=0.22, h=0.53):
    # y is the molecular axis; the lobe starts at the nucleus (x,y).
    s = 1 if upper else -1
    yy = lambda v: y + s*v
    verts = [
        (x, yy(0.015)),
        (x-0.03*w/0.22, yy(0.10)), (x-w, yy(0.20)), (x-w, yy(h*0.72)),
        (x-w, yy(h*1.16)), (x+w, yy(h*1.16)), (x+w, yy(h*0.72)),
        (x+w, yy(0.20)), (x+0.03*w/0.22, yy(0.10)), (x, yy(0.015)),
        (x, yy(0.015))
    ]
    codes = [Path.MOVETO,
             Path.CURVE4, Path.CURVE4, Path.CURVE4,
             Path.CURVE4, Path.CURVE4, Path.CURVE4,
             Path.CURVE4, Path.CURVE4, Path.CURVE4,
             Path.CLOSEPOLY]
    patch = PathPatch(Path(verts, codes), facecolor=pos if phase>0 else neg,
                      edgecolor='#202428', lw=1.1, zorder=3)
    ax.add_patch(patch)

signs = [
    [ 1, 1, 1, 1, 1, 1],
    [ 1, 1, 1,-1,-1,-1],
    [ 1, 1,-1,-1, 1, 1],
    [ 1,-1,-1, 1, 1,-1],
    [ 1,-1, 1, 1,-1, 1],
    [ 1,-1, 1,-1, 1,-1]
]

fig, ax = plt.subplots(figsize=(11, 9.5), dpi=180)
xs = np.linspace(2.1, 7.1, 6)
ys = [1.0 + 1.35*i for i in range(6)]
for k in range(1,7):
    y = ys[k-1]
    ax.plot([xs[0]-0.32,xs[-1]+0.32],[y,y],color='#353a40',lw=1.3,zorder=2)
    for i,x in enumerate(xs):
        p_lobe(ax,x,y,True,signs[k-1][i])
        p_lobe(ax,x,y,False,-signs[k-1][i])
    for i in range(5):
        if signs[k-1][i]*signs[k-1][i+1] < 0:
            xn=(xs[i]+xs[i+1])/2
            ax.plot([xn,xn],[y-0.63,y+0.63],color='#202428',lw=1.4,ls=(0,(4,2)),zorder=5)
    ax.text(1.38,y,fr'$\pi_{k}$',ha='right',va='center',fontsize=14)
    n=k-1
    ax.text(7.72,y,f'{n} Knoten' if n!=1 else '1 Knoten',ha='left',va='center',fontsize=11,color='#444')
    if k<=3:
        ax.text(0.95,y,'↑↓',ha='center',va='center',fontsize=13)

ax.annotate('',xy=(0.52,8.55),xytext=(0.52,0.45),arrowprops=dict(arrowstyle='-|>',lw=1.8,color='black'))
ax.text(0.31,8.65,'E',fontsize=16,fontstyle='italic')
ax.annotate('HOMO',xy=(7.48,ys[2]),xytext=(9.25,ys[2]-0.55),fontsize=14,fontweight='bold',color='#1b6e3c',
            arrowprops=dict(arrowstyle='->',color='#1b6e3c',lw=1.6),ha='left')
ax.annotate('LUMO',xy=(7.48,ys[3]),xytext=(9.25,ys[3]+0.38),fontsize=14,fontweight='bold',color='#9a4a00',
            arrowprops=dict(arrowstyle='->',color='#9a4a00',lw=1.6),ha='left')
ax.text(2.1,9.05,'Obere Lappen:  ',fontsize=12,ha='left',va='center')
ax.scatter([3.42],[9.05],s=160,color=pos,edgecolor='black',linewidth=.6,zorder=5)
ax.text(3.58,9.05,'positiv',fontsize=12,va='center')
ax.scatter([4.85],[9.05],s=160,color=neg,edgecolor='black',linewidth=.6,zorder=5)
ax.text(5.01,9.05,'negativ',fontsize=12,va='center')
ax.text(7.3,9.05,'— —  Knotenebene',fontsize=11,va='center',color='#333')
ax.set_title('Hückel-$\pi$-Orbitale von 1,3,5-Hexatrien',fontsize=18,fontweight='bold',pad=20)
ax.text(4.6,0.10,'6 $\pi$-Elektronen: $\pi_1^2\pi_2^2\pi_3^2$   (die Gesamtphase eines MO ist beliebig)',
        ha='center',fontsize=11.5,color='#333')
ax.set_xlim(0,10.6); ax.set_ylim(-0.05,9.55); ax.axis('off')
plt.tight_layout()
fig.savefig('/out/hueckel_hexatrien.png',bbox_inches='tight',facecolor='white')
plt.close(fig)

# ---------- NO valence MO diagram ----------
fig, ax = plt.subplots(figsize=(13, 9), dpi=180)
ax.set_title('MO-Diagramm von NO (Valenzorbitale)',fontsize=19,fontweight='bold',pad=18)

# level helper
levels={}
def level(name,x1,x2,y,label=None,label_dx=0,label_dy=-0.25):
    ax.plot([x1,x2],[y,y],color='black',lw=2.0,zorder=3)
    levels[name]=(x1,x2,y)
    if label:
        ax.text((x1+x2)/2+label_dx,y+label_dy,label,ha='center',va='top',fontsize=11.5)

def electrons(name, occ):
    x1,x2,y=levels[name]; xm=(x1+x2)/2
    if occ==2:
        ax.text(xm,y+0.12,'↑↓',ha='center',va='bottom',fontsize=15,color='#152e78')
    elif occ==1:
        ax.text(xm,y+0.12,'↑',ha='center',va='bottom',fontsize=16,color='#152e78')

def connect(a,b):
    x1,x2,y=levels[a]; u1,u2,v=levels[b]
    ax.plot([(x1+x2)/2,(u1+u2)/2],[y,v],ls=(0,(3,3)),lw=.85,color='#9aa1a8',zorder=0)

# N AOs
level('N2s',0.80,1.65,2.15,'2s')
for i,lab in enumerate(['2p$_z$','2p$_y$','2p$_x$']):
    level('Np'+str(i),0.45+0.85*i,1.15+0.85*i,5.15,lab)
# O AOs
level('O2s',9.15,10.00,1.50,'2s')
for i,lab in enumerate(['2p$_z$','2p$_y$','2p$_x$']):
    level('Op'+str(i),8.60+0.85*i,9.30+0.85*i,4.55,lab)

# NO MOs
level('s2s',4.85,5.85,1.05,r'$\sigma_{2s}$',label_dx=1.00,label_dy=0)
level('ss2s',4.85,5.85,2.80,r'$\sigma^*_{2s}$',label_dx=1.03,label_dy=0)
level('s2p',4.85,5.85,3.75,r'$\sigma_{2p_z}$',label_dx=1.05,label_dy=0)
level('pi2p0',3.90,4.65,4.75)
level('pi2p1',6.05,6.80,4.75)
ax.text(6.98,4.75,r'$\pi_{2p_y},\ \pi_{2p_x}$',ha='left',va='center',fontsize=11.5)
level('pis2p0',3.90,4.65,5.75)
level('pis2p1',6.05,6.80,5.75)
ax.text(6.98,5.75,r'$\pi^*_{2p_y},\ \pi^*_{2p_x}$',ha='left',va='center',fontsize=11.5)
level('ss2p',4.85,5.85,6.85,r'$\sigma^*_{2p_z}$',label_dx=1.08,label_dy=0)

# LCAO correlations
for a in ['N2s','O2s']:
    for b in ['s2s','ss2s']: connect(a,b)
for i in range(3):
    a='Np'+str(i); b='Op'+str(i)
    if i==0:
        connect(a,'s2p'); connect(a,'ss2p'); connect(b,'s2p'); connect(b,'ss2p')
    else:
        j=i-1
        connect(a,'pi2p'+str(j)); connect(a,'pis2p'+str(j))
        connect(b,'pi2p'+str(j)); connect(b,'pis2p'+str(j))

# Electrons: N 2s2 2p3; O 2s2 2p4 (2p_z chosen as paired, degenerate choice arbitrary)
electrons('N2s',2)
for i in range(3): electrons('Np'+str(i),1)
electrons('O2s',2)
electrons('Op0',2); electrons('Op1',1); electrons('Op2',1)
for name in ['s2s','ss2s','s2p','pi2p0','pi2p1']: electrons(name,2)
electrons('pis2p0',1)

# Headings, energy scale, labels
ax.text(1.55,7.48,'N',ha='center',fontsize=18,fontweight='bold')
ax.text(5.35,7.48,'NO',ha='center',fontsize=18,fontweight='bold')
ax.text(9.48,7.48,'O',ha='center',fontsize=18,fontweight='bold')
ax.annotate('',xy=(0.02,7.25),xytext=(0.02,0.65),arrowprops=dict(arrowstyle='-|>',lw=1.8,color='black'))
ax.text(-0.13,7.35,'E',fontstyle='italic',fontsize=16)
ax.text(5.35,0.25,'11 Valenzelektronen  •  1 ungepaartes Elektron in $\pi^*$  •  paramagnetisch',
        ha='center',fontsize=12.5,color='#333')
ax.set_xlim(-0.35,11.2); ax.set_ylim(0.05,7.75); ax.axis('off')
plt.tight_layout()
fig.savefig('/out/no_mo_diagramm.png',bbox_inches='tight',facecolor='white')
plt.close(fig)

# ---------- NO Lewis structure ----------
fig, ax = plt.subplots(figsize=(5.0,2.5),dpi=180)
ax.text(1.5,1.0,'N',fontsize=30,ha='center',va='center',family='DejaVu Sans')
ax.text(3.5,1.0,'O',fontsize=30,ha='center',va='center',family='DejaVu Sans')
ax.plot([1.88,3.10],[1.10,1.10],color='black',lw=1.7)
ax.plot([1.88,3.10],[0.90,0.90],color='black',lw=1.7)
# N: one lone pair above, one unpaired electron to the left
ax.scatter([1.38,1.62],[1.52,1.52],s=23,color='black')
ax.scatter([0.88],[1.0],s=25,color='black')
# O: two lone pairs, above and below
ax.scatter([3.38,3.62],[1.52,1.52],s=23,color='black')
ax.scatter([3.38,3.62],[0.48,0.48],s=23,color='black')
ax.text(2.5,0.05,'11 Valenzelektronen; beide Formaladungen = 0',ha='center',fontsize=10.5)
ax.set_xlim(0.4,4.6); ax.set_ylim(-0.15,1.9); ax.axis('off')
fig.savefig('/out/no_lewis.png',bbox_inches='tight',facecolor='white')
plt.close(fig)
print('Generated Hückel, MO and Lewis diagrams.')