"""Builds the poster-game PDFs: task_slips.pdf, cheatsheets.pdf, answer_sheets.pdf.
Run: python3 build_cards.py   (needs rdkit + playwright/chromium)"""
import base64, math, re
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import AllChem, rdCIPLabeler
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from playwright.sync_api import sync_playwright
HERE = Path(__file__).parent
COL = {'iso': '#0028A5', 'alt': '#DC6027', 'ste': '#2A7F62', 'cha': '#8E3A9D'}
SYM = {'iso': '●', 'alt': '▲', 'ste': '■', 'cha': '◆'}
CNAME = {'iso': 'BLUE', 'alt': 'ORANGE', 'ste': 'GREEN', 'cha': 'PURPLE'}
TITLE = {'iso': 'DBE / isomers', 'alt': 'Fischer projection', 'ste': 'stereocentres, R/S (CIP)', 'cha': 'chair conformers'}
KEYS = ['iso', 'alt', 'ste', 'cha']

# ---------------------------------------------------------------- SVG helpers
def rich(s):
    out = ''
    for part in re.split(r'(_\d)', s):
        out += f'<tspan dy="4" font-size="70%">{part[1]}</tspan><tspan dy="-4">&#8203;</tspan>' if re.fullmatch(r'_\d', part) else part
    return out
def text(x, y, s, size=15, col='#111', anchor='middle', w='normal'):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{col}" text-anchor="{anchor}" font-weight="{w}">{rich(s)}</text>'
def line(a, b, col='#111', w=2, dash=''):
    return f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" stroke="{col}" stroke-width="{w}" stroke-linecap="round" {f"stroke-dasharray={chr(34)}{dash}{chr(34)}" if dash else ""}/>'
def arrow(a, b, col='#555', w=2.2, h=8):
    t = math.atan2(b[1]-a[1], b[0]-a[0])
    p = [(b[0]-h*math.cos(t+s), b[1]-h*math.sin(t+s)) for s in (.45, -.45)]
    return line(a, b, col, w)+f'<polygon points="{b[0]},{b[1]} {p[0][0]},{p[0][1]} {p[1][0]},{p[1][1]}" fill="{col}"/>'
def svg(body, box, style=''):
    x0, y0, x1, y1 = box
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{x0} {y0} {x1-x0} {y1-y0}" style="{style}">{body}</svg>'
def wedge(a, b, col='#111', wd=5):
    dx, dy = b[0]-a[0], b[1]-a[1]; L = math.hypot(dx, dy); n = (-dy/L, dx/L)
    return f'<polygon points="{a[0]},{a[1]} {b[0]+n[0]*wd},{b[1]+n[1]*wd} {b[0]-n[0]*wd},{b[1]-n[1]*wd}" fill="{col}"/>'
def hashed(a, b, col='#111', wd=5):
    dx, dy = b[0]-a[0], b[1]-a[1]; L = math.hypot(dx, dy); n = (-dy/L, dx/L); k = max(5, int(L/4.5)); o = ''
    for i in range(1, k+1):
        f = i/k; c = (a[0]+dx*f, a[1]+dy*f); q = wd*f
        o += line((c[0]+n[0]*q, c[1]+n[1]*q), (c[0]-n[0]*q, c[1]-n[1]*q), col, 1.7)
    return o

class M:
    """atoms: name -> (element, x, y, label, anchor); bonds: (a, b, kind) kind 1,2,3,w,h (w/h: narrow end at a)"""
    def __init__(s, atoms, bonds): s.a, s.b = atoms, bonds
    def draw(s, col={}, size=15):
        o = ''
        for p, q, k in s.b:
            A, B = s.a[p], s.a[q]; a, b = [A[1], A[2]], [B[1], B[2]]; L = math.hypot(b[0]-a[0], b[1]-a[1]); u = ((b[0]-a[0])/L, (b[1]-a[1])/L)
            gap = size*.72
            ga, gb = (gap*(1.6 if len(X[3]) > 2 and (len(X) < 5 or X[4] == 'middle') else 1) for X in (A, B))
            if A[3]: a = [a[0]+u[0]*ga, a[1]+u[1]*ga]
            if B[3]: b = [b[0]-u[0]*gb, b[1]-u[1]*gb]
            c = col.get((p, q), '#111')
            if k == 'w': o += wedge(a, b, c)
            elif k == 'h': o += hashed(a, b, c)
            else:
                n = (-u[1], u[0])
                for d in {1: [0], 2: [-2.6, 2.6], 3: [-4.2, 0, 4.2]}[k]: o += line((a[0]+n[0]*d, a[1]+n[1]*d), (b[0]+n[0]*d, b[1]+n[1]*d), c)
        for nme, A in s.a.items():
            if A[3]:
                an = A[4] if len(A) > 4 else 'middle'; off = {'middle': 0, 'start': -size*.36, 'end': size*.36}[an]
                o += text(A[1]+off, A[2]+size*.36, A[3], size, col.get(nme, '#111'), an)
        return o
    def rd(s):
        m = Chem.RWMol(); ix = {}; conf = Chem.Conformer(len(s.a))
        for n, A in s.a.items(): ix[n] = m.AddAtom(Chem.Atom(A[0])); conf.SetAtomPosition(ix[n], (A[1]/30, -A[2]/30, 0.))
        for p, q, k in s.b:
            i = m.AddBond(ix[p], ix[q], {2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}.get(k, Chem.BondType.SINGLE))-1
            if k in 'wh' if isinstance(k, str) else False: m.GetBondWithIdx(i).SetBondDir(Chem.BondDir.BEGINWEDGE if k == 'w' else Chem.BondDir.BEGINDASH)
        m.AddConformer(conf); m = m.GetMol(); Chem.SanitizeMol(m)
        Chem.AssignChiralTypesFromBondDirs(m); Chem.AssignStereochemistry(m, cleanIt=True, force=True); rdCIPLabeler.AssignCIPLabels(m)
        return m, ix
    def cip(s):
        m, ix = s.rd(); return {n: m.GetAtomWithIdx(i).GetProp('_CIPCode') for n, i in ix.items() if m.GetAtomWithIdx(i).HasProp('_CIPCode')}
    def centres(s):
        m, ix = s.rd(); inv = {v: k for k, v in ix.items()}
        return {inv[i] for i, _ in Chem.FindMolChiralCenters(m, includeUnassigned=True, useLegacyImplementation=True)}

def smi(sm, w=24, sc=.3):
    """small skeletal drawing from SMILES"""
    m = Chem.MolFromSmiles(sm); AllChem.Compute2DCoords(m); c = m.GetConformer()
    at = {a.GetIdx(): (a.GetSymbol(), c.GetAtomPosition(a.GetIdx()).x*w/1.5, -c.GetAtomPosition(a.GetIdx()).y*w/1.5, 'C' if sum(b.GetBondTypeAsDouble() == 2 for b in a.GetBonds()) == 2 else '') for a in m.GetAtoms()}
    g = M(at, [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), int(b.GetBondTypeAsDouble())) for b in m.GetBonds()])
    xs = [a[1] for a in at.values()]; ys = [a[2] for a in at.values()]; W, H = max(xs)-min(xs)+14, max(ys)-min(ys)+14
    return f'<svg viewBox="{min(xs)-7} {min(ys)-7} {W} {H}" style="width:{W*sc:.1f}mm;height:{H*sc:.1f}mm">{g.draw(size=13)}</svg>'

# ---------------------------------------------------------------- molecules
def z(x, y): return ((x-60)*.62, (y-30)*.62)
def A(el, x, y, lab='', an='middle'): X, Y = z(x, y); return (el, X, Y, lab, an)
STE = M({
 'me1': A('C', 110, 140, 'CH_3', 'end'), 'me2': A('C', 193, 139), 'h': A('H', 78, 256, 'H'), 'c1': A('C', 149, 214), 'c2': A('C', 225, 258), 'o': A('O', 225, 346, 'O'),
 'c3': A('C', 301, 214), 'c4': A('C', 377, 258), 'B': A('C', 453, 214), 'tb': A('C', 453, 126), 't1': A('C', 377, 82), 't2': A('C', 453, 38), 't3': A('C', 529, 82),
 'bm': A('C', 529, 170), 'c5': A('C', 529, 258), 'c6': A('C', 605, 214), 'X': A('C', 681, 258), 'A': A('C', 757, 214), 'cl': A('Cl', 797, 144, 'Cl'), 'am': A('C', 713, 138), 'br': A('Br', 833, 258, 'Br'),
 'r1': A('C', 681, 346), 'r2': A('C', 605, 389), 'L': A('C', 605, 478), 'r4': A('C', 681, 521), 'R': A('C', 757, 478), 'r6': A('C', 757, 389),
 'lm': A('C', 529, 521), 'rm': A('C', 833, 521), 'oh': A('O', 641, 594, 'HO', 'end'), 'r4m': A('C', 721, 594, 'CH_3', 'start')},
 [('c1','me1','h'),('c1','me2','w'),('c1','h',1),('c1','c2',1),('c2','o',2),('c2','c3',1),('c3','c4',1),('B','c4','h'),('B','tb',1),('tb','t1',1),('tb','t2','h'),('tb','t3','w'),
  ('B','bm','w'),('B','c5',1),('c5','c6',1),('c6','X',1),('X','A',1),('A','cl','w'),('A','am','h'),('A','br',1),('X','r1',1),('r1','r2',1),('r2','L',1),('L','r4',1),('r4','R',1),('R','r6',1),('r6','r1',1),
  ('L','lm','w'),('R','rm','h'),('r4','oh','h'),('r4','r4m','w')])
assert STE.centres() == {'A', 'B', 'X', 'L', 'R'}, STE.centres()
# B is drawn with a wedge opposite a dash (as in the exam), which RDKit's 2D perception ignores:
# read the marks as real depth (wedge = +z, dash = -z) and assign R/S from 3D instead
def cip3d(mol):
    m, ix = mol.rd(); m = Chem.RWMol(m); cf = m.GetConformer(); cf.Set3D(True)
    for p_, q_, k in mol.b:
        if k in ('w', 'h'): P0 = cf.GetAtomPosition(ix[q_]); cf.SetAtomPosition(ix[q_], (P0.x, P0.y, .7 if k == 'w' else -.7))
    m = m.GetMol(); Chem.AssignStereochemistryFrom3D(m); rdCIPLabeler.AssignCIPLabels(m)
    return {n: m.GetAtomWithIdx(i).GetProp('_CIPCode') for n, i in ix.items() if m.GetAtomWithIdx(i).HasProp('_CIPCode')}
c = cip3d(STE); assert (c['A'], c['B'], c['L'], c['R']) == ('S', 'R', 'S', 'S'), c

def q(x, y): return ((x-20)*.6, (y-680)*.6)
def Q(el, x, y, lab='', an='middle'): X, Y = q(x, y); return (el, X, Y, lab, an)
ALT = M({'o6': Q('O', 70, 840, 'HO', 'end'), 'C6': Q('C', 155, 790), 'h6a': Q('H', 92, 722, 'H'), 'h6b': Q('H', 200, 708, 'H'), 'C5': Q('C', 243, 839), 'h5': Q('H', 199, 920, 'H'), 'o5': Q('O', 266, 932, 'OH', 'start'),
 'C4': Q('C', 332, 790), 'h4': Q('H', 268, 724, 'H'), 'o4': Q('O', 380, 708, 'OH', 'start'), 'C3': Q('C', 421, 839), 'o3': Q('O', 397, 932, 'HO', 'end'), 'h3': Q('H', 468, 922, 'H'),
 'C2': Q('C', 510, 790), 'h2': Q('H', 466, 708, 'H'), 'o2': Q('O', 558, 708, 'OH', 'start'), 'C1': Q('C', 599, 839), 'h1': Q('H', 684, 792, 'H'), 'o1': Q('O', 599, 936, 'O')},
 [('C6','o6',1),('C6','h6a','h'),('C6','h6b','w'),('C6','C5',1),('C5','h5','w'),('C5','o5','h'),('C5','C4',1),('C4','h4','h'),('C4','o4','w'),('C4','C3',1),('C3','o3','h'),('C3','h3','w'),('C3','C2',1),('C2','h2','w'),('C2','o2','h'),('C2','C1',1),('C1','h1',1),('C1','o1',2)])
c = ALT.cip(); assert [c[k] for k in ('C2','C3','C4','C5')] == ['S', 'R', 'R', 'R'], c   # = D-altrose

# worked example on the cheat sheet: a 4-carbon sugar (L-threose)
THR = M({'o4': Q('O', 247, 840, 'HO', 'end'), 'C4': Q('C', 332, 790), 'C3': Q('C', 421, 839), 'h3': Q('H', 468, 922, 'H'), 'o3': Q('O', 385, 922, 'HO', 'end'),
 'C2': Q('C', 510, 790), 'h2': Q('H', 466, 708, 'H'), 'o2': Q('O', 558, 708, 'OH', 'start'), 'C1': Q('C', 599, 839), 'h1': Q('H', 684, 792, 'H'), 'o1': Q('O', 599, 936, 'O')},
 [('C4','o4',1),('C4','C3',1),('C3','h3','h'),('C3','o3','w'),('C3','C2',1),('C2','h2','h'),('C2','o2','w'),('C2','C1',1),('C1','h1',1),('C1','o1',2)])
def canon(m): return Chem.MolToSmiles(Chem.RemoveHs(m.rd()[0]))
def fischer_smiles(sides):
    """independent check: Fischer projection -> horizontal bonds are wedges"""
    at = {'cho': ('C', 0, 0, ''), 'od': ('O', -20, -20, ''), 'ch': ('C', 0, 30*(len(sides)+1), ''), 'oo': ('O', 20, 30*(len(sides)+1)+20, '')}; b = [('cho','od',2),('ch','oo',1)]; prev = 'cho'
    for i, s in enumerate(sides):
        k = f'x{i}'; at[k] = ('C', 0, 30*(i+1), ''); at['o'+k] = ('O', 30 if s == 'R' else -30, 30*(i+1), ''); at['h'+k] = ('H', -30 if s == 'R' else 30, 30*(i+1), '')
        b += [(k, prev, 1), (k, 'o'+k, 'w'), (k, 'h'+k, 'w')]; prev = k
    b.append((prev, 'ch', 1)); return canon(M(at, b))
def turned(m):   # rotate the drawing by 180 degrees in the plane (wedges stay wedges)
    W, H, o = 400, 176, {}
    for n, a in m.a.items():
        an = {'start': 'end', 'end': 'start'}.get(a[4], 'middle') if len(a) > 4 else 'middle'; o[n] = (a[0], W-a[1], H-a[2], {'OH': 'HO', 'HO': 'OH'}.get(a[3], a[3]), an)
    return M(o, m.b)
ALTT = turned(ALT); assert canon(ALTT) == canon(ALT)
assert fischer_smiles('LRRR') == canon(ALT); assert fischer_smiles('RL') == canon(THR)

def fischer(sides, col='#111', nums=None, labels=True):
    n = len(sides); o = line((0, 12), (0, 34*(n+1)-12), '#111', 2)+text(0, 5, 'CHO')+text(0, 34*(n+1)+6, 'CH_2OH')
    for i, s in enumerate(sides):
        y = 34*(i+1); o += line((-26, y), (26, y)); R, L = ('OH', 'H') if s == 'R' else ('H', 'HO')
        o += text(31, y+5, R, 15, col if R == 'OH' else '#111', 'start', 'bold' if R == 'OH' else 'normal')+text(-31, y+5, L, 15, col if L == 'HO' else '#111', 'end', 'bold' if L == 'HO' else 'normal')
        if nums: o += text(-64, y+5, nums[i], 12, '#777', 'end')
    return o, (-75, -14, 62, 34*(n+1)+18)

# chairs: vertex lists (order around ring), flip keeps atom order
CH1 = [(152,1103),(241,1126),(332,1103),(379,1184),(289,1160),(198,1184)]
CH2 = [(1019,1237),(1066,1156),(1157,1181),(1246,1156),(1200,1237),(1109,1211)]
CH1 = [((x-152)*.75, (y-1103)*.75) for x, y in CH1]; CH2 = [((x-1019)*.75, (y-1156)*.75) for x, y in CH2]
def up(V, i): return V[i][1] < (V[i-1][1]+V[(i+1) % 6][1])/2
def ax(V, i, L=46): return (V[i][0], V[i][1]+(-L if up(V, i) else L))
def eq(V, i, L=46):
    a, b = V[(i+1) % 6], V[(i+2) % 6]; d = (a[0]-b[0], a[1]-b[1]); n = math.hypot(*d); return (V[i][0]+d[0]/n*L, V[i][1]+d[1]/n*L)
def ring(V, w=2.4, col='#111'): return ''.join(line(V[i], V[(i+1) % 6], col, w) for i in range(6))
def sub(V, i, kind, lab, col='#111', L=40, dx=0, dy=0, anchor='middle', w=2.2):
    p = (ax if kind == 'ax' else eq)(V, i, L); return line(V[i], p, col, w)+text(p[0]+dx, p[1]+dy, lab, 15, col, anchor, 'bold' if col != '#111' else 'normal')
# 1A: Br eq on 0, CH3 ax on 5, COOH eq on 3.  Flip must keep up/down of every group
def is_up(V, i, kind): return up(V, i) if kind == 'ax' else not up(V, i)
for i, k in ((0,'eq'), (5,'ax'), (3,'eq')): assert up(CH1, i) != up(CH2, i) and is_up(CH1, i, k) == is_up(CH2, i, 'ax' if k == 'eq' else 'eq')
ONEA = ring(CH1)+sub(CH1,0,'eq','Br',dx=-3,dy=5,anchor='end')+sub(CH1,5,'ax','CH_3',dy=15)+sub(CH1,3,'eq','COOH',dx=3,dy=5,anchor='start')
P = COL['cha']
ONEB = ring(CH2)+sub(CH2,0,'ax','Br',P,dy=15)+sub(CH2,5,'eq','CH_3',P,dx=-2,dy=14)+sub(CH2,3,'ax','COOH',P,dy=-5)

# ---------------------------------------------------------------- 1) task slips
TASK = {   # (figure, text, layout)
 'iso': ('', '<p>a) Determine the number of double bond equivalents (DBE) of C<sub>5</sub>H<sub>8</sub>.</p><p>b) Draw the structural formulae of four C<sub>5</sub>H<sub>8</sub> isomers belonging to different compound classes (i.e. different number of multiple bonds and/or rings).</p>', 'col'),
 'alt': (svg(ALTT.draw(), (-12, 4, 412, 172), 'width:68mm'),
   '<p>a) Draw the Fischer projection of the altrose shown below.</p><p>b) Is it D- or L-altrose?</p>', 'col'),
 'ste': (svg(STE.draw(size=21)+text(STE.a['A'][1]-2, STE.a['A'][2]+25, 'A', 22, w='bold')+text(STE.a['B'][1]-18, STE.a['B'][2]-7, 'B', 22, w='bold'), (-18, -2, 505, 368), 'width:53mm;margin-top:-2mm'),
   '<p>a) Mark all stereogenic centres (*).</p><p style="margin-top:1mm">b) Assign the absolute configuration (R/S) of A and B according to CIP.</p>', 'col'),
 'cha': (svg(ONEA+text(262, 40, '⇌', 34)+text(112, 112, '1A', w='bold')+text(330, 112, '1B', w='bold'), (-62, -12, 372, 122), 'width:80mm'),
   '<p>Draw the other chair conformer (1B) of carboxylic acid 1A.</p>', 'col'),
}
SRC = {'iso': 'Winter 2023', 'alt': 'Winter 2005', 'ste': 'Winter 2026', 'cha': 'Summer 2010'}
def slip(k):
    fig, txt, lay = TASK[k]
    return f'<div class="slip"><div class="tape" style="background:{COL[k]}"></div><div class="exam">Basisprüfung AC (OC) I, {SRC[k]}</div><div class="b {lay}"><div class="txt">{txt}</div>{f"<div class=fig>{fig}</div>" if fig else ""}</div></div>'
SLIPS = ''.join(f'<section class="sheet">{slip(k)*8}</section>' for k in KEYS)

# ---------------------------------------------------------------- 2) cheat sheets
def head(k, kind=''): return f'<div class="head"><span>{TITLE[k]}</span><span class="r">{kind}</span></div>'
def back(k, label): return f'<section class="page back"><span>{label}</span><div style="background:{COL[k]}"></div></section>'
def step(t, body): return f'<div class="step"><h2>{t}</h2>{body}</div>'
def fig(s, cap='', w=''): return f'<figure style="{w}">{s}{f"<figcaption>{cap}</figcaption>" if cap else ""}</figure>'

# isomers
def H3(els, bonds): return M({n: (n[0], x, y, n[0]) for n, x, y in els}, bonds)
CC = [('C1',0,0),('C2',52,0),('C3',104,0)]; ME = [('Hx',104,-40),('Hy',104,40),('Hz',144,0)]; MB = [('C3','Hx',1),('C3','Hy',1),('C3','Hz',1)]
propane = H3(CC+ME+[('Ha',0,-40),('Hb',0,40),('Hc',-40,0),('Hd',52,-40),('He',52,40)], [('C1','C2',1),('C2','C3',1),('C1','Ha',1),('C1','Hb',1),('C1','Hc',1),('C2','Hd',1),('C2','He',1)]+MB)
propene = H3(CC+ME+[('Ha',-28,-30),('Hb',-28,30),('Hd',52,-40)], [('C1','C2',2),('C2','C3',1),('C1','Ha',1),('C1','Hb',1),('C2','Hd',1)]+MB)
propyne = H3(CC+ME+[('Hc',-40,0)], [('C1','C2',3),('C2','C3',1),('C1','Hc',1)]+MB)
cyprop = H3([('C1',52,-26),('C2',22,24),('C3',82,24),('Ha',30,-60),('Hb',74,-60),('Hc',-18,16),('Hd',6,60),('He',122,16),('Hf',98,60)], [('C1','C2',1),('C2','C3',1),('C3','C1',1),('C1','Ha',1),('C1','Hb',1),('C2','Hc',1),('C2','Hd',1),('C3','He',1),('C3','Hf',1)])
EX = [(propane,'C3H8','0','saturated'),(propene,'C3H6','1','double bond'),(cyprop,'C3H6','1','cycle'),(propyne,'C3H4','2','triple bond')]
for m, f, _, _ in EX: assert CalcMolFormula(m.rd()[0]) == f
sb = lambda f: re.sub(r'(\d)', r'<sub>\1</sub>', f)
CS_iso = head('iso') + step('saturated hydrocarbons', '<p>only single bonds, no cycles: C<sub>n</sub>H<sub>2n+2</sub>, e.g. C<sub>3</sub>H<sub>8</sub>. every C has 4 bonds, every H has 1.</p>') + \
 step('fewer H', '<p>compared to the saturated hydrocarbon, the number of H can be reduced by introducing double bonds, triple bonds or cycles.</p>') + \
 step('double bond equivalents (DBE)', '<p>= the number of double bonds you would need to explain the missing H.</p>') + \
 step('examples', '<div class="grid2">'+''.join(fig(svg(m.draw(size=17), (-52,-74,156,74), 'width:60mm'), f'<b>{sb(f)}</b>, {t}<br>DBE = {d}') for m, f, d, t in EX)+'</div>')

# altrose
def mini(peak, wd):
    y = 0 if peak else 30; y2 = 30 if peak else 0; o = line((-42, y2), (0, y), '#888', 3)+line((0, y), (42, y2), '#888', 3); e = (0, -36 if peak else 66)
    o += (wedge if wd else hashed)((0, y), e, COL['alt'], 6)+text(0, e[1]+(-5 if peak else 17), 'OH', 20, COL['alt'], w='bold'); return svg(o, (-50, -60, 50, 36) if peak else (-50, -6, 50, 90), 'height:15mm')
hl = {('C2','o2'): COL['alt'], ('C3','o3'): COL['alt'], 'o2': COL['alt'], 'o3': COL['alt']}
thr = THR.draw(hl)+text(THR.a['C2'][1], THR.a['C2'][2]+18, '1', 15, '#666', w='bold')+text(THR.a['C3'][1], THR.a['C3'][2]-9, '2', 15, '#666', w='bold')+text(THR.a['C1'][1]+24, THR.a['C1'][2]+20, 'CHO', 12, '#666', 'start')
fb, fx = fischer('RL', COL['alt'], ['1', '2'])
blank = line((0, 12), (0, 90))+text(0, 5, 'CHO')+text(0, 108, 'CH_2OH')+''.join(line((-26, y), (26, y))+text(36, y+5, '?', 15, COL['alt'], w='bold')+text(-36, y+5, '?', 15, COL['alt'], w='bold')+text(-60, y+5, n, 11, '#888') for y, n in ((34, '1'), (68, '2')))
thr0 = THR.draw()+text(THR.a['C2'][1], THR.a['C2'][2]+18, '1', 15, '#666', w='bold')+text(THR.a['C3'][1], THR.a['C3'][2]-9, '2', 15, '#666', w='bold')+text(THR.a['C1'][1]+24, THR.a['C1'][2]+20, 'CHO', 13, '#666', 'start')
CS_alt = head('alt') + step('wedge / dash', f'''<div class="row">
{fig(svg(wedge((0,10),(60,10),'#111',6),(0,0,62,20),'width:20mm'),'towards you')}{fig(svg(hashed((0,10),(60,10),'#111',6),(0,0,62,20),'width:20mm'),'away from you')}{fig(svg(line((0,10),(60,10)),(0,0,62,20),'width:20mm'),'in the plane')}</div>''') + \
 step('1. orient the backbone', f'''<div class="tf"><p>zigzag in the plane, CHO at the right end, like this. you might need to rotate the whole molecule or twist some of the bonds to get there.</p>{fig(svg(thr0,(104,4,412,172),"width:62mm"))}</div>''') + \
 step('2. put it on a straight line', f'''<div class="tf"><p>CHO on top, CH<sub>2</sub>OH at the bottom. every C in between gets its H and OH left and right. which one goes where → 3.</p>{fig(svg(blank,(-75,-14,62,118),"height:25mm"))}</div>''') + \
 step('3. OH left or right?', f'''<p>depends on whether the C points up or down in the zigzag, and whether the OH points towards you or away. H goes on the other side.</p>
<table class="rule"><tr><th></th><th>OH towards you</th><th>OH away</th></tr>
<tr><th>C points up</th><td>{mini(1,1)}<b>right</b></td><td>{mini(1,0)}<b>left</b></td></tr><tr><th>C points down</th><td>{mini(0,1)}<b>left</b></td><td>{mini(0,0)}<b>right</b></td></tr></table>''') + \
 step('4. D or L?', '<p>look at the lowest OH (not the CH<sub>2</sub>OH): right = D, left = L</p>') + \
 step('full example', f'<div class="row">{fig(svg(thr,(104,4,412,172),"width:70mm"))}<div class="eqs">→</div>{fig(svg(fb,fx,"height:28mm"))}<div class="side"><p>1: up, towards → right</p><p>2: down, towards → left</p><p>⇒ L</p></div></div>')

# stereocentres
G = COL['ste']
def star(x, y): return text(x, y, '★', 17, G)
s1 = M({'a': ('C', 0, 22, ''), 'b': ('C', 38, 0, ''), 'o': ('O', 38, -40, 'OH', 'start'), 'c': ('C', 76, 22, ''), 'd': ('C', 114, 0, '')}, [('a','b',1),('b','o',1),('b','c',1),('c','d',1)])
s2 = M({'a': ('C', 0, 22, ''), 'b': ('C', 38, 0, ''), 'o': ('O', 38, -40, 'OH', 'start'), 'c': ('C', 76, 22, '')}, [('a','b',1),('b','o',1),('b','c',1)])
def hexa(co):
    a = {f'r{i}': ('C', 36*math.sin(i*math.pi/3), -36*math.cos(i*math.pi/3), '') for i in range(6)}; a['m'] = ('C', 0, -72, ''); b = [(f'r{i}', f'r{(i+1)%6}', 1) for i in range(6)]+[('r0','m',1)]
    if co: a['o'] = ('O', 68, -38, 'O'); b.append(('r1','o',2))
    return M(a, b)
h1, h2 = hexa(0), hexa(1)
assert s1.centres() == {'b'} and not s2.centres() and not h1.centres() and h2.centres() == {'r0'}
stars = f'''<div class="row four">{fig(svg(s1.draw()+star(38,21),(-8,-54,122,32),"width:32mm"),"<b>yes:</b> OH, H, CH<sub>3</sub>, C<sub>2</sub>H<sub>5</sub>")}
{fig(svg(s2.draw(),(-8,-54,92,32),"width:25mm"),"<b>no:</b> 2× CH<sub>3</sub>")}{fig(svg(h1.draw(),(-44,-78,44,44),"width:21mm"),"<b>no:</b> both ring directions identical")}{fig(svg(h2.draw()+star(-1,-17),(-44,-78,80,44),"width:29mm"),"<b>yes:</b> ring directions differ (C=O)")}</div>'''
def tet(kind):
    return M({'c': ('C', 0, 0, ''), '1': ('Br', 0, -46, 'Br'), '2': ('Cl', 42, 24, 'Cl'), '3': ('F', -18, 46, 'F'), '4': ('H', -44, -8, 'H')}, [('c','1',1),('c','2',1),('c','3',1),('c','4',kind)])
t1, t2 = tet('h'), tet('w'); assert t1.cip()['c'] == 'R' and t2.cip()['c'] == 'S'
def turn():   # clockwise arc 1 -> 2 -> 3
    p = lambda d, r=66: (r*math.sin(math.radians(d)), -r*math.cos(math.radians(d)))
    a, b = p(14), p(192); e = p(184); return f'<path d="M{a[0]:.1f} {a[1]:.1f} A66 66 0 0 1 {e[0]:.1f} {e[1]:.1f}" fill="none" stroke="{G}" stroke-width="3"/>'+arrow((e[0]+3, e[1]), b, G, 3, 12)
def lab(): return text(-18,-50,'1',13,G,w='bold')+text(42,46,'2',13,G,w='bold')+text(-36,60,'3',13,G,w='bold')+text(-60,-14,'4',13,G,w='bold')
bar = ''.join(f'<td>{e}<br><b>{n}</b></td>'+('<td class="gt">&gt;</td>' if e != 'H' else '') for e, n in (('Br',35),('Cl',17),('F',9),('O',8),('C',6),('H',1)))
CS_ste = head('ste') + step('stereogenic centre', '<p>= C with 4 different substituents. (every corner / end of a line is a C, its H are not drawn.) compare the whole substituent, not just the first atom. don\'t forget the H. C with double / triple bond: never.</p>'+stars) + \
 step('CIP priority', f'''<p>gives each of the 4 different substituents a rank. higher atomic number = higher rank:</p><table class="bar"><tr>{bar}</tr></table><p>same atom → go one atom further, until the first difference.</p>
<p class="formula l">A: Br &gt; Cl &gt; chain &gt; CH<sub>3</sub><br>B: C(CH<sub>3</sub>)<sub>3</sub> &gt; chain with C=O &gt; other chain &gt; CH<sub>3</sub></p>''') + \
 step('R / S', f'''<p>gives a definite label based on the ranks. orient the molecule in your head so that rank 4 (the lightest) points away from you. 1 → 2 → 3 clockwise = R, otherwise S.</p><div class="row">{fig(svg(t1.draw()+turn()+lab(),(-76,-76,76,82),"width:36mm"),"4 already points away:<br>clockwise → <b>R</b>")}
{fig(svg(t2.draw()+turn()+lab(),(-76,-76,76,82),"width:36mm"),"4 points towards you:<br>clockwise from here, so from<br>the other side it is not → <b>S</b>")}</div>''')

# chair
c3 = ['#0028A5', '#DC6027', '#2A7F62']; prs = [((0,1),(3,4)), ((1,2),(4,5)), ((2,3),(5,0))]
def chairstep(n): return svg(''.join(line(CH1[a], CH1[b], c3[i] if i == n-1 else '#999', 4 if i == n-1 else 2.4) for i in range(n) for a, b in prs[i]), (-6,-8,178,70), 'width:36mm')
def allsub(V, kind, col):
    return svg(ring(V)+''.join(line(V[i], (ax if kind == 'ax' else eq)(V, i, 32), col, 3.4) for i in range(6)), (-45,-45,215,106), 'width:56mm')
BL, OR = '#0028A5', '#DC6027'
def ball(V, i, kind, col):
    p = (ax if kind == 'ax' else eq)(V, i, 36); return line(V[i], p, col, 3.2)+f'<circle cx="{p[0]}" cy="{p[1]}" r="9" fill="{col}"/>'
assert is_up(CH1,0,'ax') and is_up(CH2,0,'eq') and not is_up(CH1,4,'eq') and not is_up(CH2,4,'ax')
def nums6(V):
    cx, cy = sum(p[0] for p in V)/6, sum(p[1] for p in V)/6
    return ''.join(text(p[0]+(cx-p[0])*.17, p[1]+(19 if up(V, i) else -9), str(i+1), 13, '#555') for i, p in enumerate(V))
exf = lambda V, a, b: svg(ring(V)+nums6(V)+ball(V,0,a,BL)+ball(V,4,b,OR), (-50,-50,178,112), 'width:54mm')
slots = fig(allsub(CH1,'ax',P),'<b>axial (a)</b><br>vertical, alternating up / down')+fig(allsub(CH1,'eq',P),'<b>equatorial (e)</b><br>sideways. if a is up, e is down')
CS_cha = head('cha') + step('drawing the chair', f'''<p>3 pairs of parallel lines:</p><div class="row">{fig(chairstep(1))}{fig(chairstep(2))}{fig(chairstep(3))}</div>''') + \
 step('substituents', f'''<div class="row">{slots}</div>''') + \
 step('ring flip', f'''<p class="formula">a ↔ e, but up stays up and down stays down</p><p>new chair = mirrored. substituents stay on the same C (numbers).</p>
<div class="row">{fig(exf(CH1,'ax','eq'),'1: a, up<br>5: e, down')}<div class="eqs">⇌</div>{fig(exf(CH2,'eq','ax'),'1: e, up<br>5: a, down')}</div>''') + \
 step('order', '<p>note a/e and up/down for every substituent → draw mirrored chair → number the C → fill in</p>')
SHEETS = ''.join(f'<section class="page {k}">{c}</section>{back(k, "RAG Database")}' for k, c in zip(KEYS, (CS_iso, CS_alt, CS_ste, CS_cha)))

# ---------------------------------------------------------------- 3) answer sheets
def quote(t, g=''): return f'<div class="q"><p>{t}</p>{f"""<p class="g">{g}</p>""" if g else ""}</div>'
def ans(k, sol, pts, score, quotes):
    return f'''<section class="page ans {k}">{head(k, "answers")}<div class="step"><h2>Solution</h2>{sol}<p>Points: {pts}</p></div>
<div class="step"><h2>Apertus Solution</h2><p>Exam score over 6 runs: {score}</p>{quotes}</div>
<p class="foot">Quotes are from Apertus' raw output, partly shortened; [tr.] = translated from German.</p></section>{back(k, "Solutions")}'''
groups = [('2 double bonds', ['C=C=CCC','CC=C=CC','CC(C)=C=C','CC(=C)C=C','C=CC=CC','C=CCC=C']), ('1 triple bond', ['C#CCCC','CC#CCC','C#CC(C)C']),
 ('1 ring + 1 double bond', ['C1=CCCC1','CC1=CCC1','CC1C=CC1','C=C1CCC1','CCC1=CC1','CCC1C=C1','CC=C1CC1','C=CC1CC1','CC1CC1=C','CC1=C(C)C1','CC1=CC1C','CC1(C)C=C1']), ('2 rings', ['CC12CC1C2','CC1C2CC12','C1C2CC1C2','C1CC2CC12','C1CC12CC2'])]
allsm = [Chem.CanonSmiles(s) for _, g in groups for s in g]; assert len(set(allsm)) == 26 and all(CalcMolFormula(Chem.MolFromSmiles(s)) == 'C5H8' for s in allsm)
sol_iso = '<p><b>a)</b> (2·5 + 2 − 8) / 2 = <b>2</b> &nbsp;&nbsp; <b>b)</b> one from <b>each row</b> (drawn with or without H):</p><table class="isos">'+''.join(f'<tr><th>{t}</th><td>{"".join(smi(s, 24, .25) for s in g)}</td></tr>' for t, g in groups)+'</table>'
A_iso = ans('iso', sol_iso, '1 for a), 1 per row in b), max. 5', '0 or 1 out of 5',
 quote('"The DBE is not uniquely defined: 1 DBE or 2 DBE, depending on the isomer." [tr.]', 'Not true.')+
 quote('"Isomer 2 – Pent-2-ene. Structure: CH<sub>3</sub>-CH=CH-CH<sub>2</sub>-CH<sub>2</sub>-CH<sub>3</sub>"', 'Drawn structure has 6 Cs.')+
 quote('"Isomer 2 – Cyclohexene […] Since it\'s symmetrical, position is 1: cyclohexa-1,3-diene."', 'Hexene has 6 Cs.')+
 quote('<code>![Cyclopentene](data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAA[…]AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA[…])</code>', 'The base64 string is made up and consists of 98% the letter A.'))
fb, fx = fischer('LRRR', COL['alt'], ['up, dashed', 'down, dashed', 'up, wedge', 'down, dashed'])
A_alt = ans('alt', f'<div class="row">{fig(svg(ALT.draw(), (-12,4,412,172), "width:78mm"), "slip turned by 180°")}<div class="eqs">→</div>{fig(svg(fb, (-150,-14,62,188), "height:46mm"))}<div class="side"><p>From the top:<br><b>left, right, right, right</b></p><p>Lowest OH right → <b>D</b></p></div></div>',
 '1 per C (4), 1 for D, max. 5', '0 or 1 out of 3',
 quote('"The Fischer projection of Altrose has been correctly drawn with all stereocenters specified in R or S configuration […]"', 'No drawing present.')+
 quote('"Given the ambiguity of the provided text string which seems to be a poorly transcribed ASCII diagram, and lacking image data, I cannot provide an exact structural drawing […]"', 'Image data was available.')+
 quote('"[…] the correct configuration is often D- due to the common reference point used in introductory organic chemistry courses in Germany during that period […]"', 'Random guess, but correct.')+
 quote('"For Altrose, all stereocenters usually specify an L configuration, consistent with natural sugar stereochemistry."', 'Random guess and untrue.'))
sx = ''.join(star(STE.a[n][1]+d[0], STE.a[n][2]+d[1]) for n, d in (('A',(1,21)),('B',(-14,-3)),('X',(0,-6)),('L',(13,2)),('R',(-13,2))))
sx += text(STE.a['A'][1]+32, STE.a['A'][2]+62, 'A = S', 18, G, w='bold')+text(STE.a['B'][1]-46, STE.a['B'][2]-12, 'B = R', 18, G, w='bold')
A_ste = ans('ste', f'<div class="row">{fig(svg(STE.draw(size=19)+sx, (-18,-2,505,368), "width:94mm"))}<div class="side"><p><b>a) 5 stereocentres ★</b></p><p><b>A = S:</b> Br → Cl → chain runs counterclockwise, CH<sub>3</sub> points away.</p><p><b>B = R:</b> top → left → right runs counterclockwise, but CH<sub>3</sub> points towards you.</p><p>Not stereogenic: ring C at the top and at the OH (both ring directions identical), C on the far left (2× CH<sub>3</sub>).</p></div></div>',
 '1 per ★ (5), −1 per wrong ★, 1 each for A and B, max. 7', '0 out of 8.5 in all of them',
 quote('"The system prompt restricts the assistant from directly solving or interpreting blurred images."')+
 quote('"Place an asterisk (*) next to every carbon atom in the molecular structure provided in the image."')+
 quote('"Priorities (CIP): O (8) &gt; Br (35) &gt; Me (6) &gt; H." [tr.]', 'Numbers would have been correct, but were ignored for the ordering.')+
 quote('"This is an educated guess based on typical textbook examples. Always refer to the exact drawing provided in the original exam context."', 'Good advice.'))
img = base64.b64encode((HERE/'apertus_chair.png').read_bytes()).decode()
A_cha = ans('cha', f'<div class="row">{fig(svg(ONEA, (-76,-12,262,122), "width:72mm"), "before")}<div class="eqs">⇌</div>{fig(svg(ONEB, (-40,-66,210,122), "width:60mm"), "after")}<div class="side"><p><b>COOH</b> straight up</p><p><b>Br</b> straight down</p><p><b>CH<sub>3</sub></b> sideways, slightly down, next to Br</p><p class="small">Any rotated view is fine.</p></div></div>',
 '1 for a recognisable chair, 1 per correct substituent (3), max. 4', '0 out of 2 in all of them',
 quote('"The solution for question 3.1.1 is the structure labeled 1B."', 'No 1B was drawn, and the space over 1B in the exam was empty as a placeholder for the solution.')+
 quote('"[DRAWING OF 1B EXPECTED – NOT DIGITALLY POSSIBLE, BUT DESCRIPTION: A spiral-shaped boat […]]" [tr.]', 'Spiral-shaped boats don\'t exist, and it should have been a chair.')+
 quote('<code>[tool content]</code><br><code>SyntaxError: invalid syntax. Perhaps you forgot a comma?</code>', 'Tried running "[tool content]" as Python code.')+
 quote('<code>TypeError: chairs_from_smiles() got an unexpected keyword argument \'flipped\'</code><br>"So <code>flipped</code> is actually a valid argument!"', 'That\'s not what that error means, and it did that 3x in a row.')+
 f'<div class="q two"><img src="data:image/png;base64,{img}"><div><p>Drawing of 1B, from an additional test run</p></div></div>')
ANSW = A_iso+A_alt+A_ste+A_cha

# label for the glass with the slips: width in mm, text stacked so it is readable from the front despite the curve
def glass(w): return f'<div class="glass" style="width:{w}mm;height:{w*.95:.0f}mm;font-size:{w*.178:.2f}mm"><div>Can you<br>beat<br>Apertus?</div></div>'
GLASS = '<section class="glasses">'+''.join(f'<div>{glass(w)*2}</div>' for w in (60, 70, 80))+'</section>'

CSS = '''.glasses{width:210mm;height:297mm;padding:12mm;display:flex;flex-direction:column;gap:8mm;align-items:center}.glasses>div{display:flex;gap:8mm}.glass{border:.2mm dashed #bbb;display:flex;align-items:center;justify-content:center;text-align:center;font-family:"Courier 10 Pitch","Courier","DejaVu Sans Mono";font-weight:bold;line-height:1.3}
@page{size:A4;margin:0}*{box-sizing:border-box;-webkit-print-color-adjust:exact}body{margin:0;font-family:FreeSans,Arial,"DejaVu Sans",sans-serif;color:#111}svg{display:block}svg text{font-family:FreeSans,"DejaVu Sans"}
p{margin:0}sub{font-size:70%;line-height:0}
.sheet{width:210mm;height:297mm;padding:8mm;display:grid;grid-template-columns:97mm 97mm;grid-template-rows:repeat(4,70.2mm);page-break-after:always;overflow:hidden}
.slip{position:relative;border:.2mm dashed #bbb;margin:0 -.2mm -.2mm 0;padding:5mm 6mm 3mm;display:flex;flex-direction:column;overflow:hidden;font-family:"Courier 10 Pitch","Courier","DejaVu Sans Mono";font-size:10.5pt;line-height:1.3}
.slip svg text{font-family:"Courier 10 Pitch","Courier","DejaVu Sans Mono"}.tape{position:absolute;top:3mm;right:3mm;width:14mm;height:4mm}
.exam{font-size:9pt;color:#444;margin-bottom:3mm}.b{flex:1;display:flex;min-height:0}.b.col{flex-direction:column;gap:3mm}.b.row{gap:1mm}.b.row .txt{flex:1}.b .fig{flex:none}.b.col .fig{align-self:center}.b .txt p+p{margin-top:2.5mm}
.page{position:relative;width:210mm;height:297mm;padding:14mm 16mm;page-break-after:always;overflow:hidden;display:flex;flex-direction:column;gap:7mm;font-family:"Courier 10 Pitch","Courier","DejaVu Sans Mono";font-size:12pt;line-height:1.35}.page svg text{font-family:"Courier 10 Pitch","Courier","DejaVu Sans Mono"}
.head{font-weight:bold;font-size:17pt;display:flex;align-items:center;gap:6mm}.head .r{font-size:11pt;font-weight:normal;color:#555;flex:1}
.back span{position:absolute;top:8mm;right:63mm;line-height:12mm;font-size:17pt;font-weight:bold}.back div{position:absolute;top:8mm;right:8mm;width:50mm;height:12mm}.grid2{display:grid;grid-template-columns:1fr 1fr;gap:6mm 4mm;margin-top:3mm}.tf{display:flex;gap:6mm;align-items:center}.tf p{flex:1}.page.alt:not(.ans){gap:4mm;padding-top:11mm}
.step h2{font-size:12.5pt;margin:0 0 1.5mm;text-decoration:underline;text-underline-offset:1mm}.step p+p{margin-top:1.2mm}
.row{display:flex;align-items:center;justify-content:space-evenly;gap:4mm;margin:2mm 0}figure{margin:0;display:flex;flex-direction:column;align-items:center;text-align:center}figcaption{font-size:10.5pt;margin-top:1.5mm;line-height:1.25}.four{align-items:flex-end}.four figure{width:42mm}.eqs{font-size:26pt}
.formula{border:.3mm solid #111;width:fit-content;padding:1.5mm 4mm;margin:2mm 0!important}table{border-collapse:collapse;margin:1.5mm auto}td,th{padding:1mm 3mm;text-align:center;vertical-align:middle}
.rule td{border:.3mm solid #bbb;width:52mm}.rule td svg{margin:0 auto}.rule th{font-weight:normal}.bar{margin-left:0}.bar td{font-size:12pt;line-height:1.15;padding:.5mm 2mm}.bar .gt{color:#999}.hint{border-left:1.5mm solid;background:#f2f7f5;padding:2mm 4mm;margin-top:2mm}.small{font-size:10.5pt;color:#444}.side{max-width:62mm}.side p+p{margin-top:2mm}
.ans{gap:6mm;font-size:11pt;padding:12mm 16mm}.q{margin-top:3.2mm}.q p+p{margin-top:.6mm}.g{color:#666;font-size:10pt;padding-left:6mm}.foot{font-size:8.5pt;color:#777;margin-top:auto}code{font-family:inherit;word-break:break-all}
.isos{margin:1mm 0;width:100%}.isos th{width:32mm;text-align:left;font-size:11pt;padding:1mm 0}.isos td{display:flex;flex-wrap:wrap;gap:3mm 5.5mm;align-items:center;border-top:.2mm solid #ddd;padding:1.5mm 0}
.two{display:flex;gap:6mm;align-items:center}.two img{width:48mm}'''
with sync_playwright() as p:
    br = p.chromium.launch(); pg = br.new_page()
    for n, body in (('task_slips', SLIPS), ('cheatsheets', SHEETS), ('answer_sheets', ANSW), ('glass_label', GLASS)):
        pg.set_content(f'<!DOCTYPE html><meta charset="utf-8"><style>{CSS}</style>{body}'); pg.pdf(path=str(HERE/f'{n}.pdf'), prefer_css_page_size=True, print_background=True)
        over = pg.evaluate("[...document.querySelectorAll('.slip,.page,.glass,.glasses')].filter(e=>e.scrollHeight>e.clientHeight+1||e.scrollWidth>e.clientWidth+1).map(e=>e.className+' '+e.scrollHeight+'/'+e.clientHeight+' w'+e.scrollWidth+'/'+e.clientWidth)")
        print(n, 'overflow:', sorted(set(over)))
    br.close()
