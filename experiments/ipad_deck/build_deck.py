"""Build the linked iPad backup deck.   python3 build_deck.py OUT.pptx
Menu tiles show img/thumbs/<slide id>.png; run once, render the slides to those files (thumbs.py), run again."""
import json, re, sys
from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_THEME_COLOR as T
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt
H = Path(__file__).resolve().parent; IMG = H / 'img'; N = json.load(open(H / 'data/numbers.json'))
INK, WHITE, BODY, LIGHT = T.TEXT_1, T.BACKGROUND_1, T.TEXT_2, T.BACKGROUND_2
PLUM, LILAC, ROSE, BERRY, AMBER, MUTED = T.ACCENT_1, T.ACCENT_2, T.ACCENT_3, T.ACCENT_4, T.ACCENT_5, T.ACCENT_6
THEME = dict(dk1='21182B', lt1='FFFFFF', dk2='302936', lt2='F6F0F8', accent1='67129A', accent2='BAA0CD', accent3='D20C52', accent4='91056A', accent5='E58A00', accent6='574E62', hlink='67129A', folHlink='67129A')

prs = Presentation(); prs.slide_width, prs.slide_height = Inches(10), Inches(7.5)
prs.core_properties.title = 'What helps language models ace chemistry exams? Backup slides'; prs.core_properties.author = ''
m = prs.slide_master
for rel in m.part.rels.values():
    if rel.reltype.endswith('/theme'):
        x = rel.target_part.blob.decode()
        for k, v in THEME.items(): x = re.sub(rf'<a:{k}>.*?</a:{k}>', f'<a:{k}><a:srgbClr val="{v}"/></a:{k}>', x, flags=re.S)
        rel.target_part._blob = x.encode()
LAY = prs.slide_layouts[5]   # title only
for lay in (m, LAY):
    for p in list(lay.placeholders):
        if p.placeholder_format.type == 1 or p.placeholder_format.idx == 0: t = p
        elif lay is LAY: p._element.getparent().remove(p._element)
    t.left, t.top, t.width, t.height = Inches(.5), Inches(.38), Inches(9), Inches(1.0)
    b = t.text_frame._txBody.bodyPr; b.set('anchor', 't'); [b.set(k, '0') for k in ('lIns', 'rIns', 'tIns', 'bIns')]
    for c in list(b): b.remove(c)
s = m._element.find('.//' + qn('p:titleStyle') + '/' + qn('a:lvl1pPr')); s.set('algn', 'l')
s.insert(0, parse_xml('<a:lnSpc xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:spcPct val="92000"/></a:lnSpc>'))
d = s.find(qn('a:defRPr')); d.set('sz', '2800'); d.set('b', '1')
for i in reversed(range(len(prs.slide_layouts))):
    if prs.slide_layouts[i] is not LAY and prs.slide_layouts[i].name != LAY.name: prs.slide_layouts.remove(prs.slide_layouts[i])

SL, META, LINKS = {}, {}, []


def runs(p, text, size, color, bold=False, font=None):
    """**bold** and _{sub} ^{sup} markup."""
    for part in re.split(r'(\*\*.+?\*\*|_\{.+?\}|\^\{.+?\})', text):
        if not part: continue
        r = p.add_run(); f = r.font; f.size = Pt(size); f.color.theme_color = color; f.bold = bold or None
        if part.startswith('**'): part = part[2:-2]; f.bold = True
        elif part[:2] in ('_{', '^{'): r.font._element.set('baseline', '-25000' if part[0] == '_' else '30000'); part = part[2:-1]
        if font: f.name = font
        r.text = part


def text(s, x, y, w, h, lines, size=14, color=BODY, bold=False, align=None, anchor=MSO_ANCHOR.TOP, font=None, gap=5, name=None):
    t = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); f = t.text_frame; f.word_wrap = True; f.vertical_anchor = anchor
    f.margin_left = f.margin_right = f.margin_top = f.margin_bottom = 0
    for i, l in enumerate([lines] if isinstance(lines, str) else lines):
        p = f.paragraphs[0] if i == 0 else f.add_paragraph(); p.alignment = align
        if i: p.space_before = Pt(gap)
        runs(p, l, size, color, bold, font)
    if name: t.name = name
    return t


def box(s, x, y, w, h, fill=LIGHT, lines=None, size=14, color=BODY, align=PP_ALIGN.CENTER, shape=MSO_SHAPE.ROUNDED_RECTANGLE, line=None, bold=False, font=None, anchor=MSO_ANCHOR.MIDDLE, m=.12, r=.08, gap=3):
    b = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h)); b.shadow.inherit = False; b._element.find('.//' + qn('a:effectRef')).set('idx', '0')
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE: b.adjustments[0] = min(.5, r / min(w, h))
    if fill is None: b.fill.background()
    else: b.fill.solid(); b.fill.fore_color.theme_color = fill
    if line is None: b.line.fill.background()
    else: b.line.color.theme_color = line; b.line.width = Pt(1.25)
    f = b.text_frame; f.word_wrap = True; f.vertical_anchor = anchor; f.margin_left = f.margin_right = Inches(m); f.margin_top = f.margin_bottom = Inches(min(m, .08))
    for i, l in enumerate([lines] if isinstance(lines, str) else lines or []):
        p = f.paragraphs[0] if i == 0 else f.add_paragraph(); p.alignment = align
        if i: p.space_before = Pt(gap)
        runs(p, l, size, color, bold, font)
    return b


def pic(s, f, x, y, w, h, alt, center=False, frame=False):
    W, HH = Image.open(f).size; k = min(w / W, h / HH); pw, ph = W * k, HH * k
    p = s.shapes.add_picture(str(f), Inches(x + (w - pw) / 2 * center), Inches(y + (h - ph) / 2 * center), Inches(pw), Inches(ph))
    p._element.nvPicPr.cNvPr.set('descr', alt)
    if frame: p.line.color.theme_color = LILAC; p.line.width = Pt(1)
    return p, pw, ph


def arrow(s, a, b, i=3, j=1, color=MUTED):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, 0, 0, 0, 0); c.begin_connect(a, i); c.end_connect(b, j); c.line.color.theme_color = color; c.line.width = Pt(1.75)
    c.line._get_or_add_ln().append(parse_xml('<a:tailEnd xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" type="triangle" w="med" len="med"/>'))


def new(id, sec, title, notes=''):
    s = prs.slides.add_slide(LAY); s.shapes.title.text = title; SL[id] = s; META[id] = (sec, title)
    if notes: s.notes_slide.notes_text_frame.text = notes
    s._element.append(parse_xml('<p:transition xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" advClick="0"/>'))   # a mis-tap must not advance
    return s


def link(shape, id): LINKS.append((shape, id))


def fig(id, sec, title, img, cap, alt, notes='', capsize=15):
    s = new(id, sec, title, notes); cap = [cap] if isinstance(cap, str) else cap
    lines = sum(-(-len(re.sub(r'\*\*', '', c)) // 98) for c in cap); ch = lines * .255 + (len(cap) - 1) * .08
    top = 1.42 if len(title) > 52 else 1.12
    _, w, h = pic(s, IMG / f'{img}.png', .5, top, 9, 6.54 - top - ch - .12, alt)
    text(s, .5, min(top + h + .16, 6.56 - ch), 9, ch, cap, capsize, name='Takeaway'); return s


def table(s, x, y, w, rows, widths, rh=.42, size=15, hi=()):
    g = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(rh * len(rows))); t = g.table
    g._element.graphic.graphicData.tbl.tblPr.find(qn('a:tableStyleId')).text = '{2D5ABB26-0587-4C30-8999-92F81FD0307C}'; t.horz_banding = False
    for j, cw in enumerate(widths): t.columns[j].width = Inches(cw)
    for i, r in enumerate(rows):
        t.rows[i].height = Inches(rh)
        for j, v in enumerate(r):
            c = t.cell(i, j); c.vertical_anchor = MSO_ANCHOR.MIDDLE; c.margin_left = c.margin_right = Inches(.1); c.margin_top = c.margin_bottom = Inches(.03)
            c.fill.solid(); c.fill.fore_color.theme_color = PLUM if i == 0 else LIGHT if i % 2 == 0 else WHITE
            p = c.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            for k, l in enumerate(str(v).split('\n')):
                if k: p = c.text_frame.add_paragraph(); p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
                runs(p, l, size if not k else size - 3, WHITE if i == 0 else MUTED if k else INK, bold=(i == 0 or j == 0 or (i, j) in hi) and not k)
    return g


# ------------------------------------------------------------------ home
SEC = {'A': ('Benchmark', 'Five models on 23 practical chemistry exams', 'a_scores'), 'B': ('Image generation', 'Four models on 9 drawing exams, with and without tools', 'b_scores'),
       'C': ('Retrieval', 'Past exams and a cheat sheet for Apertus', 'c_results')}
home = new('home', None, 'What helps language models ace chemistry exams?', 'Tap a card to open a topic. Every slide has Home, topic and back/next buttons. Tapping elsewhere does nothing on purpose.')
t = home.shapes.title; t.left, t.top, t.width, t.height = Inches(.5), Inches(.55), Inches(9), Inches(1.6); p = t.text_frame.paragraphs[0]; p.clear()
for a, c in (('What helps language models ', INK), ('ace chemistry exams?', BERRY)):
    r = p.add_run(); r.text = a; r.font.size = Pt(44); r.font.color.theme_color = c
text(home, .5, 2.2, 9, .35, 'Details behind the poster. Tap a topic.', 18, MUTED)
for i, (k, (nm, sub, im)) in enumerate(SEC.items()):
    x = .5 + i * 3.1; b = box(home, x, 2.95, 2.8, 3.7, LIGHT); b.name = f'Open {nm}'; link(b, k)
    q = box(home, x + .15, 3.1, 2.5, 1.6, WHITE); link(q, k)
    q = pic(home, IMG / f'{im}.png', x + .2, 3.15, 2.4, 1.5, f'Preview: {nm} results', center=True)[0]; link(q, k)
    link(text(home, x + .2, 4.9, 2.45, .4, nm, 22, PLUM, True), k); link(text(home, x + .2, 5.35, 2.4, 1.1, sub, 15), k)
for k, v in SEC.items(): new(k, None, v[0])

# ------------------------------------------------------------------ A benchmark
fig('a1', 'A', 'Exam scores in all four settings', 'a_scores',
    'Mean of 23 exams ± SD between the 3 runs; dots are single runs. The scores for Gemma with Python and for whole exams mostly reflect garbled or cut-off output. The poster has slightly different GLM and Apertus values: their third run finished later.',
    'Bar chart: mean exam score of five models in four settings with standard deviation between runs',
    'Page images: the model sees the exam pages as images in addition to the text. Python: a code tool with up to 7 turns per problem. gpt-oss has no vision. The poster was printed before the last GLM and Apertus repeat was in, so it shows GLM 89.9 / 92.6 and Apertus 13.6 / 27.8.')
fig('a3', 'A', 'Spread across exams, without tools', 'a_spread',
    'Text input, no tools, no page images in both settings. One dot per exam. Black line: mean; shaded band: ± 1 SD across exams. Splitting lifts the low outliers more than it raises the top.', 'Dot plot of 23 exam scores per model for whole exam and one problem at a time')
fig('a4', 'A', 'Time and output tokens per exam', 'a_runtime',
    ['Left: all model calls of an exam added up, as if run one after another, including retries. Medians; thin lines and small numbers show the middle half of exams.',
     'Middle and right: one problem at a time. Token counts for Gemma and Apertus are lower bounds, as cut-off calls report no usage.'],
    'Three bar charts: minutes per exam, output tokens per second and output tokens per exam for five models',
    'The left panel sums the duration of all calls (solving and formatting), not wall-clock time. Wall-clock medians, one problem at a time: Kimi 13.5, GLM 6.3, gpt-oss 14.2, Gemma 21.3, Apertus 12.0. Whole exam in one call, median wall-clock minutes: Kimi 9.5, GLM 1.8, gpt-oss 8.4, Gemma 18.9, Apertus 5.1 (that is the 300 s limit). With Python: 14.6, 10.8, 17.8, 40.4, 22.2. The models run on different servers (Kimi and gpt-oss on one, the others on another), so this is not a hardware comparison.', 14)
fig('a5', 'A', 'Answers cut off by the 300-second limit', 'a_cutoffs',
    'Only Gemma and Apertus are affected much. This is one reason why splitting helps them: shorter answers finish in time. Gemma retries are counted; Apertus calls were not retried.',
    'Bar chart: share of solving calls cut off after 300 seconds for five models, whole exam and one problem at a time')
s = new('a6', 'A', 'Examples of Gemma’s garbled output', 'Excerpts from the raw run logs, shortened at the ellipses. Sources: igen_r2_chem exam 06; base_r1_coding 2010 W; igen_r1_noimg; igen_r1_imggen; base_r1_coding 2016 S. Seen on the server we used, more often under load; we have not shown that the model itself is the cause.')
EXC = [('Switches script mid-sentence', '“…provide a detailed, step-by-step나나나나나…L solution!**”'), ('Gets stuck on a syllable', '“Lösungnungnungnung… Soll ich die Aufgabe own anfangen?”'),
       ('Loops while thinking', '“Two cyclopentadiene rings connected same connected same as same same same…”'), ('Writes code that cannot run', '“import matplotlib.pyplot as plty as la from rdkit import Chem”'),
       ('Blames the input instead', '“It appears that the text you provided is corrupted or contains a large amount of fragmented characters…”')]
for i, (a, b) in enumerate(EXC):
    y = 1.2 + i * .9; box(s, .5, y, 9, .78, LIGHT); text(s, .72, y, 2.5, .78, a, 15, PLUM, True, anchor=MSO_ANCHOR.MIDDLE); text(s, 3.35, y, 5.95, .78, b, 14, INK, anchor=MSO_ANCHOR.MIDDLE, font='Courier New')
text(s, .5, 5.85, 9, .65, 'We detect such answers automatically (long loops, sudden Korean, Thai or Cyrillic text) and ask again. With Python, Gemma called its intact input corrupted in 48 of 69 exam runs.', 15)
g = N['garble']['others']
fig('a7', 'A', 'How often Gemma’s output was garbled', 'a_garble', f'Retries included. The other four models together: {g[0]} garbled calls out of {g[1]:,}. We therefore do not read Gemma’s scores with tools as a measure of its chemistry.', 'Bar chart: share of garbled Gemma calls by setting')
fig('a8', 'A', 'Python tool: how often the code ran', 'a_tools',
    ['231 problems per model (3 runs). “Worked” means that the code ran and returned something, not that the answer was right.',
     'gpt-oss needs retries mostly because it forgets to print: 80 of its 788 calls returned nothing. It used all 7 allowed turns on 54 problems.'],
    'Stacked bars: Python tool outcome per problem for five models', 'Calls that ran: share of all tool calls without an error and with output. Calls per problem: only problems where the tool was used.')
fig('a9', 'A', 'Scores by skill, text input only', 'a_skills', 'One problem at a time, text only. Dashed line: the model’s mean exam score. In brackets: number of subparts with the skill; the image and table groups are small.', 'Dot plots: score by required skill for five models')
fig('a9b', 'A', 'Image questions with and without page images', 'a_imginput', 'Only the 16 subparts that refer to a figure, one problem at a time, 3 runs. With the page images, Kimi gains 15 points and GLM 12. Gemma hardly changes and Apertus drops. Small sample; averaged over subparts, so values differ slightly from the previous slide.', 'Bar chart: score on subparts that need image input, text only against text plus page images')
s = new('a10', 'A', 'Notes on each model', 'Numbers from the run logs of the 23 practical exams unless noted. GLM is also the grader, including of its own answers.')
for i, (a, b) in enumerate([('Kimi', 'Best and steadiest: the average moved by only 0.2 points (SD) between runs. Tables, equations and calculations all land at 94–95%.'),
        ('GLM', 'Almost as good with about half of Kimi’s output tokens, at 170 tokens per second. It also graded all answers, including its own.'),
        ('gpt-oss', 'Writes the most: 58k tokens per exam. Treats the Python tool like a notebook and forgets to print results.'),
        ('Gemma', 'Scores 76% one problem at a time, but a fifth of those calls came back garbled and had to be repeated.'),
        ('Apertus', 'Mostly limited by time and tool use. It sent identical code again in 56 of 597 ocdraw calls.')]):
    y = 1.25 + i * 1.05; box(s, .5, y, 9, .92, LIGHT); text(s, .75, y, 1.5, .92, a, 20, PLUM, True, anchor=MSO_ANCHOR.MIDDLE); text(s, 2.3, y, 7.0, .92, b, 16, anchor=MSO_ANCHOR.MIDDLE)

# ------------------------------------------------------------------ B drawing
fig('b1', 'B', 'The drawing dataset: 330 subparts in 9 topics', 'b_dataset', '132 questions from 20 organic chemistry exams at ETH Zurich, regrouped by topic into 9 exams. 251 of the 330 subparts need a drawing.', 'Stacked bars: number of subparts per exam topic, with and without a drawing')
s = new('b2', 'B', 'Sample questions from the drawing exams', 'Original exam pages. Sources: summer 2005 task 1.2; winter 2019 task 3.1; summer 2005 task 3b; winter 2005 task 4.1.')
for i, (f, c) in enumerate([('q_names', 'Draw structures from names'), ('q_newman', 'Fill in Newman projections'), ('q_rings', 'Redraw rings without steric clashes'), ('q_mo', 'Complete molecular orbitals')]):
    x, y = .5 + (i % 2) * 4.6, 1.15 + (i // 2) * 2.75; box(s, x, y, 4.4, 2.6, None, line=LILAC); text(s, x + .15, y + .08, 4.1, .3, c, 15, PLUM, True); pic(s, IMG / f'ex_{f}.png', x + .12, y + .42, 4.16, 2.1, f'Exam excerpt: {c}', center=True)
s = new('b3', 'B', 'The three drawing settings', 'Both tools run the model’s Python code in a sandbox and show the resulting picture back to the model, up to 7 turns per question. The ocdraw condition still has Matplotlib and RDKit. Code length: median non-comment lines of tool calls that ran.')
for i, (a, b, c, col) in enumerate([('No tool', 'Text only', 'The model describes the drawing or builds it from characters.', LILAC), ('Matplotlib + RDKit', 'General Python tool', 'The model places lines, circles and labels itself.', PLUM), ('ocdraw', 'Our chemistry library', 'The model names the molecule and view. The library works out the geometry.', ROSE)]):
    x = .5 + i * 3.1; box(s, x, 1.3, 2.8, .6, col, a, 18, INK if col == LILAC else WHITE, bold=True); box(s, x, 2.0, 2.8, 1.75, LIGHT, ['**' + b + '**', c], 15, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, m=.18)
text(s, .5, 4.1, 9, .35, 'Typical code per drawing call (median lines)', 18, PLUM, True)
table(s, .5, 4.55, 9, [['', 'Matplotlib + RDKit', 'ocdraw'], ['Kimi', '66', '16'], ['GLM', '78', '17']], (3, 3, 3), rh=.42, size=16)
text(s, .5, 6.02, 9, .5, 'With both tools the model sees its drawing and can fix it, for up to 7 turns. GLM then grades the final images.', 15)
fig('b4', 'B', 'Scores on the drawing exams, all subparts', 'b_scores', 'Mean of 9 exams ± SD between the 2 runs; dots are the two runs. With only two runs, small gaps between the two tools are uncertain. Gemma’s output was often garbled.', 'Bar chart: mean score on the drawing exams for four models without tool, with Matplotlib and RDKit, and with ocdraw')
fig('b4d', 'B', 'Scores on the 251 subparts that need a drawing', 'b_drawonly', 'Same runs as the previous slide, without the 79 subparts that can be answered in text. Mean over subparts, so topics with many subparts count more. ± SD between the 2 runs; dots are the runs.', 'Bar chart: mean score on drawing subparts for four models and three tool settings')
fig('b5', 'B', 'Drawing scores by exam topic', 'b_types', 'Without a tool, Kimi and GLM score about 0 on structures but over 85 on thermochemistry and kinetics. ocdraw is not better everywhere: GLM loses on ring conformations.', 'Dot plots: score by exam topic for four models and three tool settings')
s = new('b5t', 'B', 'Drawing scores by exam topic, in numbers', 'Mean of 2 runs. Order: no tool / Matplotlib + RDKit / ocdraw.')
names = [k.split('/')[2] for k in N if k.startswith('type/kimi/')]
rows = [['Score in %: no tool / Matplotlib / ocdraw', 'Kimi', 'GLM', 'Gemma', 'Apertus']] + [[n] + [' / '.join(f'{v:.0f}' for v in N[f'type/{m}/{n}']) for m in ('kimi', 'glm', 'gemma', 'apertus')] for n in names]
def avg(mm, f): return ' / '.join(f"{N[f'dataset_igen/{v}/{mm}'][f]:.1f}" for v in ('noimg', 'imggen', 'chem'))
rows.append(['SD across exams'] + [' / '.join(f"{N[f'dataset_igen/{v}/{mm}']['sd_exams']:.0f}" for v in ('noimg', 'imggen', 'chem')) for mm in ('kimi', 'glm', 'gemma', 'apertus')])
table(s, .5, 1.2, 9, rows, (3.2, 1.5, 1.5, 1.4, 1.4), rh=.46, size=14)
fig('b6', 'B', 'Drawing tools: how often the code ran', 'b_tools', '264 questions per model (2 runs). “Worked” means that the code ran, not that the drawing was right. ocdraw got Apertus to try drawing more than twice as often.', 'Stacked bars: drawing tool outcome per question for four models and two tools')
s = new('b7', 'B', 'How a model uses ocdraw', 'Kimi K3.1 Pro, run 2, conformations exam, question 10. The call is shortened from the model’s code: it drew four compounds in a loop and all gauche contacts. The structures sheet is Kimi’s answer to question 1 of the structures exam.')
box(s, .5, 1.3, 5.5, 2.35, LIGHT, ["d = od.newman(", "  front=['Me','Me','Me'],", "  back=['Me','Me','H'],", "  dihedral=180)", "d.interaction('f0','b1','gauche')"], 16, INK, PP_ALIGN.LEFT, font='Courier New', m=.25)
pic(s, IMG / 'ex_newman_gauche.png', 6.3, 1.2, 3.2, 2.55, 'Newman projection of 2,2,3-trimethylbutane with gauche contacts marked', center=True)
text(s, .5, 3.95, 3.6, 2.5, ['**The model states** which groups sit on each carbon and the angle between them.', '**ocdraw works out** positions, overlaps and labels, and reports facts such as R/S or bond order back to the model.', 'It also covers structures, Fischer projections, chairs, energy profiles and orbitals.'], 15, gap=8)
pic(s, IMG / 'ex_structures.png', 4.5, 3.95, 5, 2.6, 'Six structures drawn by Kimi with ocdraw', center=True)


def pair(id, title, a, b, la, lb, cap, notes, alts, h=3.9):
    s = new(id, 'B', title, notes)
    for i, (f, l, c, al) in enumerate(((a, la, PLUM, alts[0]), (b, lb, ROSE, alts[1]))):
        x = .5 + i * 4.6; box(s, x, 1.3, 4.4, .45, c, l, 16, WHITE, bold=True); pic(s, IMG / f'ex_{f}.png', x + .1, 1.85, 4.2, h, al, center=True)
    text(s, .5, 5.85, 9, .7, cap, 15); return s


pair('b8', 'Newman projections with both tools', 'newman_generic', 'newman_ocdraw', 'Matplotlib + RDKit', 'ocdraw', 'Both answers got 7 of 7 points. In the eclipsed views (120°, 0°, 240°), ocdraw turns the rear bonds slightly so that they stay visible. In Kimi’s own code they disappear behind the front bonds.',
     'Kimi K3.1 Pro, run 2, open-chain conformations, question 2 (winter 2019, 3.1). The poster shows the pair from question 10, where the scores differed: 10/19 against 19/19.', ('Six Newman projections drawn with Matplotlib', 'Six Newman projections drawn with ocdraw'))
s = new('b9', 'B', 'Double Newman projection with ocdraw', 'Kimi K3.1 Pro, ring conformations, question 16b (12 points). Matplotlib + RDKit: 0/12 in both runs. ocdraw: 10/12 and 12/12. Other parts of question 16 stayed hard: 16c scored 9/12 and 0/12 with ocdraw. The code is one call from run 2, the drawing is from the showcase file.')
pic(s, IMG / 'ex_double_newman.png', .5, 1.2, 5.3, 3.1, 'Double Newman projection of a substituted cyclohexane drawn with ocdraw', center=True)
for i, (a, b, c) in enumerate((('0 / 12', 'points in both runs with Matplotlib + RDKit', PLUM), ('10 and 12 / 12', 'points in the two runs with ocdraw', ROSE))):
    text(s, 6.2, 1.35 + i * 1.5, 3.3, .6, a, 32, c, True); text(s, 6.2, 1.95 + i * 1.5, 3.3, .6, b, 15)
box(s, .5, 4.5, 9, 1.2, LIGHT, ["od.double_newman(c1={'ax':'Me','eq':'H'}, c2={'ax':'H','eq':'OEt'},", "  c4={'ax':'H','eq':'tBu'}, …, c1_axial='up')"], 15, INK, PP_ALIGN.LEFT, font='Courier New', m=.2)
text(s, .5, 5.85, 9, .7, 'Without ocdraw, Kimi used all 7 turns to calculate 3D coordinates and never drew this view. With it, Kimi only had to say which group is axial and which is equatorial.', 15)
pair('b10', 'Hexatriene orbitals with both tools', 'mo_generic', 'mo_ocdraw', 'Matplotlib + RDKit', 'ocdraw', 'π orbitals of hexatriene by Kimi. Both answers got 14 of 15 points. The ocdraw version also scales each lobe by its Hückel coefficient; in Kimi’s own code all lobes have the same size.',
     'Kimi K3.1 Pro, run 2, MO diagrams, question 5.', ('Hexatriene orbitals with equal lobes', 'Hexatriene orbitals with lobes scaled by coefficient'))
pair('b11', 'Benzene orbitals by Apertus, two runs', 'benzene_wrong', 'benzene', 'ocdraw, run 1: wrong molecule', 'ocdraw, run 2: correct', 'Both runs got 6 of 6 points; without ocdraw Apertus got 0. But run 1 shows open-chain hexatriene instead of the benzene ring. ocdraw does much of the chemistry here, and the grader does not catch everything.',
     'Apertus 1.5 70B, MO diagrams, question 7 (6 points). Run 2 call: od.huckel(6, cyclic=True, electrons=6). Without a tool and with Matplotlib + RDKit: 0/6 in both runs.', ('Hexatriene orbital diagram, wrong for benzene', 'Benzene orbital diagram'))

# ------------------------------------------------------------------ C retrieval
s = new('c1', 'C', 'How retrieval works', 'The solver is Apertus, one call per subpart. Target exams: 11 exams from 2016 to 2023. Past exams: one retrieved subpart (question plus master solution) per prompt. Cheat sheet: up to two entries. BM25 always returns something. Qwen: Qwen3-Embedding-8B proposes 8 candidates, Qwen3-Reranker-8B scores them, only those with relevance of at least 0.5 are used. The hybrid was only run on past exams.')
q = box(s, .5, 2.75, 1.75, 1.3, PLUM, ['**Exam question**', 'one subpart, such as 3b'], 14, WHITE)
for i, (a, b) in enumerate((('BM25', 'matches words, always returns a result'), ('Qwen', 'matches meaning, returns nothing if the relevance is low'), ('Hybrid', 'Qwen picks the problem, BM25 the subpart'))):
    b1 = box(s, 2.85, 1.3 + i * 1.45, 2.45, 1.25, LIGHT, ['**' + a + '**', b], 14); arrow(s, q, b1)
    if i == 0: first = b1
    if i == 1: mid = b1
    if i == 2: last = b1
src = [box(s, 5.9, 1.6, 1.95, 1.6, WHITE, ['**12 past exams**', '2010–2015,', 'with solutions'], 14, line=PLUM), box(s, 5.9, 3.6, 1.95, 1.6, WHITE, ['**Cheat sheet**', '81 entries', 'from 2010–2013'], 14, line=ROSE)]
for b1, t in ((first, 0), (first, 1), (mid, 0), (mid, 1), (last, 0)): arrow(s, b1, src[t], color=PLUM if t == 0 else ROSE)
a = box(s, 8.3, 2.75, 1.2, 1.3, PLUM, ['**Apertus**', 'answers'], 14, WHITE)
for b1 in src: arrow(s, b1, a)
text(s, .5, 5.75, 9, .8, 'The best match goes into the prompt next to the question: one solved past subpart, or up to two cheat-sheet entries. We test on 11 newer exams (2016–2023) that the sources do not contain.', 15)
s = new('c2', 'C', 'Example: a retrieved past exam question', 'Question: summer 2019, 3b. Retrieved by BM25 and by the hybrid: winter 2012, 1c with its master solution (blue). Shown here as page images; the model gets the extracted text with the instruction to solve only the current task and not to copy historical numbers.')
text(s, .5, 1.2, 9, .3, 'Question to solve (2019)', 16, PLUM, True); pic(s, IMG / 'ex_now_3b.png', .5, 1.55, 9, 1.55, 'Exam question 3b from 2019 asking for three reaction equations of aluminium', frame=True)
text(s, .5, 3.3, 9, .3, 'Retrieved subpart with its solution (2012, 1c)', 16, PLUM, True); pic(s, IMG / 'ex_old_1c.png', .5, 3.65, 9, 2.25, 'Exam question 1c from 2012 with the three equations as solution', frame=True)
text(s, .5, 6.02, 9, .5, 'Same task, seven years apart. Apertus scored **83** with it (both runs) and **67** without retrieval (33 and 100). Shown as page images; Apertus received the text.', 15)
s = new('c3', 'C', 'Example: a retrieved cheat-sheet entry', 'Entry e0067, retrieved by BM25 for summer 2019, 3b. Last sentence of the entry left out on the slide. Scores are percent of the points for this subpart; two runs each.')
text(s, .5, 1.2, 9, .3, 'Question to solve (2019)', 16, PLUM, True); pic(s, IMG / 'ex_now_3b.png', .5, 1.55, 9, 1.3, 'Exam question 3b from 2019', frame=True)
text(s, .5, 3.0, 9, .3, 'Retrieved entry, written by GLM', 16, ROSE, True)
box(s, .5, 3.35, 9, 2.5, LIGHT, ['**Amphoterie von Al(OH)_{3} und Hydrolyse des Al^{3+}**'.replace('**', ''), 'Al(H_{2}O)_{6}^{3+} ist eine Säure (pK_{S} ≈ 4,85, vergleichbar Essigsäure):', 'Al(H_{2}O)_{6}^{3+} + H_{2}O ⇌ Al(H_{2}O)_{5}(OH)^{2+} + H_{3}O^{+}', 'Al(H_{2}O)_{6}^{3+} + 3 OH^{–} → Al(OH)_{3} + 6 H_{2}O  (schwach basisch, Fällung)', 'Al(H_{2}O)_{6}^{3+} + 4 OH^{–} → [Al(OH)_{4}]^{–} + 6 H_{2}O  (stark basisch, Aluminat)', 'Als Base: Al(OH)_{3} + 3 H_{3}O^{+} → Al(H_{2}O)_{6}^{3+}', 'Als Säure: Al(OH)_{3} + OH^{–} → [Al(OH)_{4}]^{–}', 'Begriffe: amphoter = Eigenschaft, als Säure UND Base reagieren zu können …'], 14, INK, PP_ALIGN.LEFT, m=.2, gap=2)
text(s, .5, 6.02, 9, .5, 'The entry states the rule and the equations without the old exam’s context. Apertus scored **100** with it in both runs and **67** without retrieval (33 and 100).', 15)
s = new('c4', 'C', 'How we made the cheat sheet', 'GLM-5.3-Flash writes and merges. Apertus’s failure notes cover 32 problems. Leakage filter: drops entries that copy long word runs or at least two result numbers from a master solution. Entries: 743 characters on average, 1,200 at most. Near-duplicates are clustered by embedding similarity (cosine 0.79). The sheet was checked on 2014–2015 exams and never saw the 2016–2023 test exams.')
st_ = [('Collect', 'Questions and solutions of 8 exams (2010–2013), plus notes on what Apertus got wrong'), ('Write', 'GLM writes short entries per exam: rules, methods and typical mistakes'), ('Filter', 'Drop entries that copy solutions: 8 dropped, 114 kept'), ('Merge', 'GLM combines near-duplicates: 81 entries remain'), ('Retrieve', 'BM25 or Qwen picks up to 2 entries per subpart')]
prev = None
for i, (a, b) in enumerate(st_):
    y = 1.2 + i * .88; k = box(s, .5, y, 1.7, .7, ROSE if i == 4 else PLUM, a, 18, WHITE, bold=True); text(s, 2.45, y, 7.05, .7, b, 17, anchor=MSO_ANCHOR.MIDDLE)
    if prev is not None: arrow(s, prev, k, 2, 0)
    prev = k
text(s, .5, 5.75, 9, .8, 'We set Qwen’s relevance threshold with GLM’s labels for 70 subparts, then tested the sheet on 90 answer pairs from 2014–2015. The test exams (2016–2023) played no part in this.', 15)
fig('c5', 'C', 'Scores with and without retrieval', 'c_results', 'Apertus on 11 exams, 2 runs (dots), ± SD between runs. All retrieval runs solve one subpart at a time. Every interval includes zero: the data fit a gain of a few points as well as none.', 'Left: mean exam score for seven strategies. Right: change against no retrieval with 95% intervals', 'Intervals: bootstrap over the 11 exams, each exam averaged over both runs. Kimi and GLM changed by −0.2 to +1.4 with retrieval. SD across exams is 8 for per problem and 13 to 16 for the subpart settings.')
s = new('c6', 'C', 'GLM’s relevance labels for retrieved text', 'GLM labelled what each retriever returned for 50 random subparts, seeing the subpart and its master solution. Score change: Apertus per subpart against no retrieval, all four retrievers pooled. The per-item labels were in a temporary folder and are lost; these are the tallies from the analysis log of 11 December. One irrelevant label has no score, so n is 102 / 50 / 21 / 22 here.')
pic(s, IMG / 'c_judged.png', .5, 1.2, 9, 2.75, 'Stacked bars: GLM relevance labels for four retrievers on 50 subparts')
text(s, .5, 4.05, 9, .3, 'How Apertus’s score changed, by label', 16, PLUM, True)
table(s, .5, 4.4, 9, [['Label', 'Helpful', 'Only related', 'Irrelevant', 'Nothing found'], ['Points against no retrieval', '+7.1', '−4.0', '+3.6', '+0.9'], ['Cases', '102', '50', '21', '22']], (2.8, 1.5, 1.5, 1.5, 1.7), rh=.38, hi=((1, 1), (1, 2)))
text(s, .5, 5.75, 9, .8, 'Qwen rarely returns irrelevant past questions (2, against 10 for BM25), but 19 of its 42 picks are only related: the right topic, not the right task. The same subpart can swing by over 20 points between runs, so small differences here are noise.', 14)
fig('c7', 'C', 'When BM25 and Qwen pick different subparts', 'c_groups', ['193 subparts, grouped by whether BM25 and Qwen picked the same past subpart. Lines: 95% intervals.', 'In 24 cases both found **the same old problem but different subparts**. There BM25 scored 17 points higher than Qwen (95% interval 6 to 29): better in 16 cases, worse in 4.'],
    'Dot plot: score change for BM25 and Qwen in four groups of subparts', 'Computed from the logged picks and rubric scores of the Apertus subpart runs (2 runs), not from GLM’s relevance labels. Recomputed for this deck; the result matches the original analysis. The groups were looked at after the fact, so treat this as the reason to try the hybrid, not as proof.')
s = new('c8', 'C', 'Example: two subparts of the same problem', 'Summer 2019, 3b. Scores in percent of the subpart’s points; two runs each. Picked because it shows the failure clearly; single subparts are very noisy.')
text(s, .5, 1.12, 9, .55, 'Question 3b (2019): write the equations for Al(H_{2}O)_{6}^{3+} as an acid (1), forming Al(OH)_{3} (2) and forming aluminate (3).', 15, INK)
for i, (f, l, c, al) in enumerate((('old_1c', 'BM25 and hybrid: 1c, the same task', PLUM, '2012 subpart 1c with the three equations'), ('old_1d', 'Qwen: 1d, the next question', ROSE, '2012 subpart 1d on amphoteric behaviour'))):
    x = .5 + i * 4.6; box(s, x, 1.85, 4.4, .45, c, l, 16, WHITE, bold=True); pic(s, IMG / f'ex_{f}.png', x, 2.4, 4.4, 2.1, al, frame=True)
table(s, .5, 4.65, 9, [['Retrieved', 'Nothing', 'BM25 (1c)', 'Qwen (1d)', 'Hybrid (1c)'], ['Mean score in %', '67', '83', '8', '92'], ['Two runs', '33, 100', '83, 83', '0, 17', '100, 83']], (2.2, 1.7, 1.7, 1.7, 1.7), rh=.38)
text(s, .5, 5.95, 9, .6, 'Both come from the same 2012 problem on aluminium. 1d is about aluminium hydroxide as acid and base, so it sounds right but lacks the first two equations.', 15)
fig('c9', 'C', 'The hybrid compared with BM25 and Qwen', 'c_hybrid', 'Qwen picks the old problem, BM25 the subpart within it. In all 24 wrong-subpart cases the hybrid used BM25’s choice. But those are only 24 of 193 subparts, and reruns are noisy, so overall it gained just 1.3 points against 3.4 for BM25.', 'Dot plot: score change for BM25, Qwen and hybrid in four groups of subparts', 'Before running it, an offline estimate on 157 subparts with known outcomes predicted +5.1 for the hybrid, +4.0 for BM25 and +1.1 for Qwen. In the first group all three methods used the same text, yet the hybrid scored +4.5 and the others about +12: that gap is pure rerun noise.')
s = new('c10', 'C', 'Pairwise comparison with the cheat sheet', 'Development exams 2014–2015, 30 subparts × 3 seeds, Qwen retrieval with the 0.5 threshold. GLM compared both answers without knowing which one had help.')
pic(s, IMG / 'c_pairwise.png', .5, 1.5, 9, 2.3, 'Stacked bars: 45 better, 24 ties, 21 worse with the cheat sheet; 60, 11, 19 with a hint from the master answer')
text(s, .5, 4.15, 9, 2.3, ['GLM compared Apertus’s answers with and without help on 90 pairs, without knowing which was which.', 'A hint written from the master answer marks roughly what perfect retrieval could reach.', '**Limits:** we only tested subparts where Qwen found an entry. We also did not test an irrelevant entry, so GLM may partly prefer longer or more confident answers.'], 16, gap=9)

# ------------------------------------------------------------------ menus, navigation, links
SHORT = dict(a1='Scores, all settings', a3='Spread across exams', a4='Runtime and tokens', a5='Cut-off answers', a6='Gemma’s token salad', a7='Gemma failure rates', a8='Python tool use', a9='Scores by skill', a9b='Image questions', a10='Model by model',
             b1='The dataset', b2='Sample questions', b3='The three settings', b4='Scores, all subparts', b4d='Drawing subparts only', b5='By topic', b5t='Topic table', b6='Drawing tool use', b7='How ocdraw works', b8='Newman projections', b9='Double Newman', b10='Hexatriene orbitals', b11='Benzene and the grader',
             c1='How it works', c2='Past exam excerpt', c3='Cheat-sheet excerpt', c4='Making the cheat sheet', c5='Results', c6='GLM’s relevance labels', c7='Wrong subpart problem', c8='Wrong subpart: example', c9='The hybrid', c10='Side-by-side test')


def button(s, x, w, label, id, name, size=14):
    b = box(s, x, 6.78, w, .48, LIGHT, label, size, PLUM, bold=True, r=.1, m=.05); b.name = name; link(b, id)


for k in SEC:
    ids = [i for i in SL if META[i][0] == k]; s = SL[k]; n = len(ids); cols = 5 if n > 12 else 4; tw = 1.68 if n > 12 else 2.1; th = 1.12 if n > 12 else 1.4; dx = 1.83 if n > 12 else 2.3; dy = 1.75 if n > 12 else 1.88
    for i, id in enumerate(ids):
        x, y = .5 + (i % cols) * dx, 1.1 + (i // cols) * dy; f = IMG / f'thumbs/{id}.png'; link(box(s, x, y, tw, th, WHITE, line=LILAC, r=.04), id)
        if f.exists(): link(pic(s, f, x + .04, y + .04, tw - .08, th - .08, f'Preview: {SHORT[id]}', center=True)[0], id)
        link(text(s, x, y + th + .04, tw, .28, SHORT[id], 12 if n > 12 else 13, INK, True), id)
    button(s, .5, 1.1, 'Home', 'home', 'Home')
    others = [j for j in SEC if j != k]; button(s, 5.6, 1.85, SEC[others[0]][0], others[0], f'Go to {SEC[others[0]][0]}'); button(s, 7.65, 1.85, SEC[others[1]][0], others[1], f'Go to {SEC[others[1]][0]}')
    for i, id in enumerate(ids):
        t = SL[id]; button(t, .5, 1.1, 'Home', 'home', 'Home'); button(t, 1.75, 2.4, f'All {SEC[k][0].lower()} slides', k, f'All {SEC[k][0]} slides')
        text(t, 4.4, 6.78, 2.6, .48, f'{i + 1} of {n}', 12, MUTED, anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER)
        button(t, 7.2, 1.1, '‹  Back', ids[i - 1] if i else k, 'Previous slide'); button(t, 8.4, 1.1, 'Next  ›', ids[i + 1] if i + 1 < n else k, 'Next slide')
for sh, id in LINKS: sh.click_action.target_slide = SL[id]
prs.save(sys.argv[1]); json.dump(list(SL), open(H / 'data/slide_ids.json', 'w')); print(len(SL), 'slides', len(LINKS), 'links')
