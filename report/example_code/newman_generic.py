import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

out='/out'

# ---------- Newman projections ----------
angles_theta=[180,120,60,0,300,240]
back_me_angle={180:270,120:210,60:150,0:90,300:30,240:330}
fig,axs=plt.subplots(2,3,figsize=(13.5,8.8))
for ax,theta in zip(axs.flat,angles_theta):
    ax.set_aspect('equal'); ax.axis('off')
    ax.add_patch(Circle((0,0),0.48,fill=False,lw=1.8,color='black'))
    ax.plot([0],[0],marker='o',ms=3,color='black')
    # Front atom C(1): CF3 top; CH3 lower left; H lower right (S configuration)
    front=[(90,r'$\mathrm{CF_3}$'),(210,r'$\mathrm{CH_3}$'),(330,r'$\mathrm{H}$')]
    for a,label in front:
        ar=np.deg2rad(a)
        p0=np.array([0.035*np.cos(ar),0.035*np.sin(ar)])
        p1=np.array([0.96*np.cos(ar),0.96*np.sin(ar)])
        ax.plot([p0[0],p1[0]],[p0[1],p1[1]],color='black',lw=2.0,solid_capstyle='round')
        # Extra clearance for overlapping eclipsed labels
        r=1.14
        ax.text(r*np.cos(ar),r*np.sin(ar),label,ha='center',va='center',fontsize=12)
    # Back atom C(2): CH3 and two H atoms
    a_me=back_me_angle[theta]
    back=[(a_me,r'$\mathrm{CH_3}$'),((a_me+120)%360,r'$\mathrm{H}$'),((a_me+240)%360,r'$\mathrm{H}$')]
    for a,label in back:
        ar=np.deg2rad(a)
        p0=np.array([0.49*np.cos(ar),0.49*np.sin(ar)])
        p1=np.array([0.96*np.cos(ar),0.96*np.sin(ar)])
        ax.plot([p0[0],p1[0]],[p0[1],p1[1]],color='black',lw=1.8,solid_capstyle='round')
        # If eclipsed, place back labels just outside the corresponding front labels
        eclipsed=any(abs(((a-b+180)%360)-180)<1 for b,_ in front)
        r=1.44 if eclipsed else 1.14
        ax.text(r*np.cos(ar),r*np.sin(ar),label,ha='center',va='center',fontsize=11)
    kind='gestaffelt' if theta in [180,60,300] else 'verdeckt'
    ax.text(0,-1.73,rf'$\theta={theta}^\circ$  ({kind})',ha='center',va='center',fontsize=13)
    ax.set_xlim(-1.75,1.75); ax.set_ylim(-1.9,1.65)
fig.suptitle('Newman-Projektionen: Blick von C(1) nach C(2)',fontsize=17,y=.98)
fig.text(.5,.025,'Vorderes C(1): Bindungen ab Zentrum; hinteres C(2): Bindungen ab Kreis.',ha='center',fontsize=11)
plt.tight_layout(rect=[0,.05,1,.94],h_pad=2.0,w_pad=1.0)
fig.savefig(out+'/newman_loesung.png',dpi=180,bbox_inches='tight')
plt.close(fig)

# ---------- Qualitative energy profile ----------
# x describes a continuous rotation in the sequence shown on the exam sheet
x_nodes=np.arange(6,dtype=float)
E_nodes=np.array([0.0,4.0,1.65,5.35,0.8,3.0])
xs=[]; ys=[]
for i in range(5):
    t=np.linspace(0,1,120,endpoint=(i==4))
    x=x_nodes[i]+t
    y=(E_nodes[i]+E_nodes[i+1])/2+(E_nodes[i]-E_nodes[i+1])/2*np.cos(np.pi*t)
    xs.extend(x); ys.extend(y)
fig,ax=plt.subplots(figsize=(11.5,6.2))
ax.plot(xs,ys,color='#175e9c',lw=2.8)
ax.scatter(x_nodes,E_nodes,s=40,color='#175e9c',zorder=3)
ax.set_xticks(x_nodes,[r'$180^\circ$',r'$120^\circ$',r'$60^\circ$',r'$0^\circ$',r'$300^\circ$',r'$240^\circ$'])
ax.set_xlabel(r'Diederwinkel $\theta$',fontsize=13)
ax.set_ylabel('relative Energie',fontsize=13)
ax.set_ylim(-.65,6.15); ax.set_xlim(-.15,5.15)
ax.set_yticks([])
ax.grid(axis='x',color='0.85',lw=.8)
for s in ['top','right','left']: ax.spines[s].set_visible(False)
# Annotations
notes=[
    (0,0,'tiefstes Minimum\n(CF$_3$/CH$_3$ anti)',(-.02,-.48)),
    (1,4,'CH$_3$/CH$_3$\nverdeckt',(-.27,.32)),
    (2,1.65,'höchstes Minimum',(-.48,-.52)),
    (3,5.35,'höchstes Maximum\n(CF$_3$/CH$_3$ verdeckt)',(-1.0,.35)),
    (4,.8,'zweittiefstes\nMinimum',(-.55,-.58)),
    (5,3,'niedrigster\nÜbergangszustand',(-1.2,.25)),
]
for x,y,text,(dx,dy) in notes:
    ax.annotate(text,xy=(x,y),xytext=(x+dx,y+dy),fontsize=10.5,
                arrowprops=dict(arrowstyle='-',color='0.35',lw=.8),ha='left',va='bottom')
ax.set_title('Qualitatives Energieprofil',fontsize=16,pad=12)
plt.tight_layout()
fig.savefig(out+'/energieprofil_loesung.png',dpi=180,bbox_inches='tight')
plt.close(fig)

print('Created solution figures.')