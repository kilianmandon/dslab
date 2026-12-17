import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Arc, Polygon
import numpy as np, os

# Data: substituents for the four Newman projections at theta=180°
# front: top (90), lower-left (210), lower-right (330)
# back: upper-left (150), upper-right (30), bottom (270)
rows = [
    dict(num='1', verb='III', name='Ethan', F={90:'H',210:'H',330:'H'}, B={150:'H',30:'H',270:'H'}, gauche=[]),
    dict(num='2', verb='IV', name='Butan', F={90:'Me',210:'H',330:'H'}, B={150:'H',30:'H',270:'Me'}, gauche=[]),
    dict(num='3', verb='I', name='2,3-Dimethylbutan', F={90:'Me',210:'H',330:'Me'}, B={150:'Me',30:'H',270:'Me'}, gauche=[(90,150),(270,330)]),
    dict(num='4', verb='II', name='2,2,3-Trimethylbutan', F={90:'Me',210:'Me',330:'Me'}, B={150:'Me',30:'H',270:'Me'}, gauche=[(90,150),(150,210),(210,270),(270,330)]),
]
red='#c62828'; blue='#1565c0'

def label_pos(angle,r):
    a=np.deg2rad(angle); return r*np.cos(a),r*np.sin(a)

def ha_va(angle):
    c=np.cos(np.deg2rad(angle)); s=np.sin(np.deg2rad(angle))
    ha='center' if abs(c)<.25 else ('left' if c>0 else 'right')
    va='center' if abs(s)<.25 else ('bottom' if s>0 else 'top')
    return ha,va

def newman180(ax,row,gauche=False):
    ax.set_aspect('equal'); ax.axis('off'); ax.set_xlim(-1.95,1.95); ax.set_ylim(-1.8,1.8)
    ax.add_patch(Circle((0,0),1,fill=False,lw=1.5,color='black'))
    for a,l in row['F'].items():
        x,y=label_pos(a,1); ax.plot([0,x],[0,y],color='black',lw=1.5)
        tx,ty=label_pos(a,1.28); ha,va=ha_va(a); ax.text(tx,ty,l,fontsize=13,ha=ha,va=va)
    for a,l in row['B'].items():
        x,y=label_pos(a,1); x2,y2=label_pos(a,1.16); ax.plot([x,x2],[y,y2],color='black',lw=1.5)
        tx,ty=label_pos(a,1.38); ha,va=ha_va(a); ax.text(tx,ty,l,fontsize=13,ha=ha,va=va)
    if gauche:
        for i,(a1,a2) in enumerate(row['gauche']):
            ax.add_patch(Arc((0,0),2.35,2.35,theta1=a1,theta2=a2,color=red,lw=2))
            am=(a1+a2)/2; x,y=label_pos(am,1.27)
            ax.text(x,y,'g',color=red,fontsize=12,fontweight='bold',ha='center',va='center',
                    bbox=dict(facecolor='white',edgecolor='none',pad=.2))
    ax.text(0,-1.72,f"Zeile {row['num']}: Verbindung {row['verb']}",ha='center',va='top',fontsize=12,fontweight='bold')

def newman120(ax,row):
    # Rear carbon rotated clockwise by 60 degrees:
    # back UL(150)->top(90), bottom(270)->lower-left(210), UR(30)->lower-right(330)
    B120={90:row['B'][150],210:row['B'][270],330:row['B'][30]}
    ax.set_aspect('equal'); ax.axis('off'); ax.set_xlim(-2,2); ax.set_ylim(-1.8,1.8)
    ax.add_patch(Circle((0,0),1,fill=False,lw=1.4,color='black'))
    for a in [90,210,330]:
        x,y=label_pos(a,1); ax.plot([0,x],[0,y],color='black',lw=1.5)
        x2,y2=label_pos(a,1.17); ax.plot([x,x2],[y,y2],color=blue,lw=1.7)
        # two radial labels: front (black) and back (blue)
        for lab,r,col in [(row['F'][a],1.31,'black'),(B120[a],1.63,blue)]:
            tx,ty=label_pos(a,r); ha,va=ha_va(a)
            ax.text(tx,ty,lab,fontsize=12.5,color=col,ha=ha,va=va)
    ax.text(0,-1.69,'schwarz = vorn, blau = hinten',ha='center',va='top',fontsize=9,color='#444')

def plain(ax,p0,p1,lab,lab_offset=(0,0),fs=12):
    ax.plot([p0[0],p1[0]],[p0[1],p1[1]],color='black',lw=1.6)
    x,y=p1[0]+lab_offset[0],p1[1]+lab_offset[1]
    ax.text(x,y,lab,fontsize=fs,ha='center',va='center')

def wedge(ax,p0,p1,lab,lab_offset=(0,0),fs=12):
    v=np.array(p1)-np.array(p0); L=np.linalg.norm(v); u=v/L; n=np.array([-u[1],u[0]])
    tip=np.array(p1); base=np.array(p0)
    poly=Polygon([base,tip+n*.105,tip-n*.105],closed=True,facecolor='black',edgecolor='black')
    ax.add_patch(poly)
    ax.text(p1[0]+lab_offset[0],p1[1]+lab_offset[1],lab,fontsize=fs,ha='center',va='center')

def dash(ax,p0,p1,lab,lab_offset=(0,0),fs=12):
    p0=np.array(p0); p1=np.array(p1); v=p1-p0; L=np.linalg.norm(v); u=v/L; n=np.array([-u[1],u[0]])
    ts=np.linspace(.2,1,8)
    for i,t in enumerate(ts):
        c=p0+t*v; w=.018+.075*t
        ax.plot([c[0]-n[0]*w,c[0]+n[0]*w],[c[1]-n[1]*w,c[1]+n[1]*w],color='black',lw=1.4)
    ax.text(p1[0]+lab_offset[0],p1[1]+lab_offset[1],lab,fontsize=fs,ha='center',va='center')

def keilstrich(ax,row):
    ax.set_aspect('equal'); ax.axis('off'); ax.set_xlim(-1.65,3.55); ax.set_ylim(-1.65,1.65)
    L=np.array([0.,0.]); R=np.array([1.85,0.])
    ax.plot([L[0],R[0]],[0,0],color='black',lw=1.8)
    ax.text(0,-.15,'C',fontsize=10,ha='center',va='top',color='#555')
    ax.text(1.85,-.15,'C',fontsize=10,ha='center',va='top',color='#555')
    # left = back carbon; right = front carbon; central bond in paper plane
    # back bottom = plain down-left; back UL = hashed up-left; back UR = wedge upward
    plain(ax,L,(-.55,-.90),row['B'][270],(-.14,-.10))
    dash(ax,L,(-.75,.65),row['B'][150],(-.18,.08))
    wedge(ax,L,(-.08,1.02),row['B'][30],(-.05,.19))
    # front top = plain up-right; front LL = hashed down; front LR = wedge down-right
    plain(ax,R,(2.38,.92),row['F'][90],(.17,.10))
    dash(ax,R,(1.82,-1.02),row['F'][210],(-.08,-.19))
    wedge(ax,R,(2.66,-.65),row['F'][330],(.22,-.04))
    ax.text(.92,-1.5,row['name'],ha='center',va='top',fontsize=11,style='italic')

fig=plt.figure(figsize=(18,13),facecolor='white')
gs=fig.add_gridspec(4,4,width_ratios=[1.15,.75,1.55,1.15],hspace=.25,wspace=.18,left=.035,right=.98,top=.92,bottom=.055)
fig.suptitle('Aufgabe 10 – Lösung (a–d)',fontsize=23,fontweight='bold',y=.98)
fig.text(.16,.94,'Newman, θ = 180°\n(mit gauche-Markierungen)',ha='center',va='center',fontsize=14,fontweight='bold')
fig.text(.405,.94,'a) Zuordnung',ha='center',va='center',fontsize=14,fontweight='bold')
fig.text(.625,.94,'b) Keilstrichformel, θ = 180°',ha='center',va='center',fontsize=14,fontweight='bold')
fig.text(.88,.94,'c) Newman, θ = 120°',ha='center',va='center',fontsize=14,fontweight='bold')
for i,row in enumerate(rows):
    ax=fig.add_subplot(gs[i,0]); newman180(ax,row,gauche=True)
    ax=fig.add_subplot(gs[i,1]); ax.axis('off'); ax.text(.5,.61,row['verb'],fontsize=28,fontweight='bold',ha='center',va='center',color=blue)
    ax.text(.5,.39,row['name'],fontsize=11,ha='center',va='center',wrap=True)
    ax=fig.add_subplot(gs[i,2]); keilstrich(ax,row)
    ax=fig.add_subplot(gs[i,3]); newman120(ax,row)
    if i<3:
        fig.lines.append(plt.Line2D([.025,.985],[.245+(3-i)*.175,.245+(3-i)*.175],transform=fig.transFigure,color='#bbbbbb',lw=.6))
fig.text(.035,.02,'d) g = gauche-Me/Me-Wechselwirkung (60°).  Zeilen 1–4: 0, 0, 2 bzw. 4 gauche-Wechselwirkungen.  Bei θ = 120°: ekliptisch, keine gauche-Paare.',fontsize=12.5,color=red)
fig.text(.60,.038,'Konvention: hinteres C links, vorderes C rechts; ausgefüllter Keil = nach vorn, gestrichelt = nach hinten.',fontsize=10.5,ha='center',color='#444')
out='/tmp/claude-0/s/622661509104/scratchpad/vec/generic.pdf'
plt.savefig(out,dpi=220,bbox_inches='tight')
print(out)
