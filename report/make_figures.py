#!/usr/bin/env python3
"""Report figures, drawn at print size for the two-column ACM layout -> report/figures/*.pdf

    llm-exam-solving/.venv/bin/python report/make_figures.py

Numbers come from experiments/ipad_deck/data (written by experiments/ipad_deck/figs.py). Include the
PDFs without scaling (\\includegraphics{...}): 7-8 pt text in the figure is then 7-8 pt on paper.
"""
import json
import subprocess
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'experiments/ipad_deck/data'
OUT = HERE / 'figures'
TOOLS = json.load(open(HERE / 'tool_outcomes.json'))      # written by tool_outcomes.py
N = json.load(open(DATA / 'numbers.json'))
J = json.load(open(DATA / 'glm_relevance_judgments.json'))['labels']
for f in ('LinBiolinum_R.otf', 'LinBiolinum_RB.otf'):      # sans companion of the paper's Libertine
    fm.fontManager.addfont(subprocess.check_output(['kpsewhich', f], text=True).strip())
COL = 3.33                                                 # \columnwidth in inches
INK, MUTED, RULE = '#21182B', '#574E62', '#DBD3E1'
LILAC, PLUM, ROSE, AMBER, GREY = '#BAA0CD', '#67129A', '#D20C52', '#E58A00', '#E4DFE8'
plt.rcParams.update({
    'font.family': 'Linux Biolinum O', 'font.size': 8, 'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': MUTED,
    'axes.linewidth': .6, 'xtick.color': MUTED, 'ytick.color': INK, 'xtick.labelsize': 7.5, 'ytick.labelsize': 8,
    'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'legend.fontsize': 7.5,
    'axes.grid': True, 'axes.grid.axis': 'x', 'grid.color': RULE, 'grid.linewidth': .5, 'axes.axisbelow': True,
    'xtick.major.size': 0, 'ytick.major.size': 0, 'ytick.major.pad': 3, 'xtick.major.pad': 2, 'axes.labelpad': 2,
    'axes.titlesize': 8, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'axes.titlepad': 3})
NAME = dict(kimi='Kimi', glm='GLM', gptoss='gpt-oss', gemma='Gemma', apertus='Apertus')
ALL, VISION = list(NAME), ['kimi', 'glm', 'gemma', 'apertus']
AC = [('superbasic', 'Whole exam', LILAC), ('basic', 'Per problem', PLUM), ('images', '+ page images', ROSE), ('coding', '+ Python', AMBER)]
IG = [('noimg', 'No tool', LILAC), ('imggen', 'Matplotlib + RDKit', PLUM), ('chem', 'ocdraw', ROSE)]
LEG = dict(handlelength=.9, handleheight=.9, handletextpad=.4, columnspacing=1.0, borderaxespad=0, borderpad=0)


def save(fig, name):
    fig.savefig(OUT / f'{name}.pdf')
    plt.close(fig)


def inches(fig, left, right, top, bottom, **kw):
    w, h = fig.get_size_inches()
    fig.subplots_adjust(left=left / w, right=1 - right / w, top=1 - top / h, bottom=bottom / h, **kw)


def scores(ds, models, conds, name, row):
    k, gap = len(conds), .9
    fig, ax = plt.subplots(figsize=(COL, len(models) * (k + gap) * row + .55))
    for i, m in enumerate(models):
        for j, (v, lab, c) in enumerate(conds):
            y, s = i * (k + gap) + j, N.get(f'{ds}/{v}/{m}')
            if s is None:
                ax.text(1.5, y, 'not run (no image input)', va='center', fontsize=7, color=MUTED)
                continue
            ax.barh(y, s['mean'], .86, color=c, label=lab if i == 0 else None)
            ax.scatter(s['runs'], [y] * len(s['runs']), s=3.5, color=INK, zorder=3, linewidths=0)
            ax.text(max(s['runs']) + 2, y, f"{s['mean']:.1f} ± {s['sd_runs']:.1f}", va='center', fontsize=7)
    ax.set_yticks([i * (k + gap) + (k - 1) / 2 for i in range(len(models))], [NAME[m] for m in models])
    ax.set_ylim(len(models) * (k + gap) - gap, -.9)
    ax.set_xlim(0, 121)
    ax.set_xticks(range(0, 101, 25))
    ax.set_xlabel('Mean exam score (%)')
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, ncol=k, loc='upper left', bbox_to_anchor=(.01, .995), **LEG)
    inches(fig, .47, .02, .2, .32)
    save(fig, name)


def types(models, name):
    labs = [x[0] for x in N['dataset']]
    labs.sort(key=lambda l: N[f'type/kimi/{l}'][0] + N[f'type/glm/{l}'][0])
    fig, axes = plt.subplots(1, 2, figsize=(COL, 2.35), sharey=True)
    for ax, m in zip(axes, models):
        for i, l in enumerate(labs):
            x = N[f'type/{m}/{l}']
            ax.plot([min(x), max(x)], [i, i], color=RULE, lw=2.2, zorder=1, solid_capstyle='round')
            for (v, lab, c), a, mk, dy in zip(IG, x, 'osD', (0, -.13, .13)):
                ax.scatter(a, i + dy, s=17 if mk != 'D' else 14, color=c, marker=mk, edgecolor='white', lw=.4, zorder=3, label=lab if i == 0 else None)
        ax.set_title(NAME[m])
        ax.set_xlim(-5, 105)
        ax.set_xticks([0, 50, 100])
    axes[0].set_yticks(range(9), labs, fontsize=7.5)
    axes[0].set_ylim(8.6, -.6)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, loc='upper left', bbox_to_anchor=(.01, .995), **(LEG | dict(handletextpad=.1)))
    inches(fig, 1.36, .06, .36, .32, wspace=.1)
    fig.text((1.36 + (COL - 1.42) / 2) / COL, .02, 'Mean exam score (%)', ha='center', va='bottom')
    save(fig, name)


def retrieval():
    arms = [('whole', 'Per problem', LILAC), ('norag', 'Per subpart', LILAC), ('bm25', 'Past exams, BM25', PLUM), ('qwen', 'Past exams, Qwen', PLUM),
            ('hybrid', 'Past exams, hybrid', PLUM), ('sheetbm25', 'Cheat sheet, BM25', ROSE), ('sheetqwen', 'Cheat sheet, Qwen', ROSE)]
    ys = [i + .4 * (i > 1) + .4 * (i > 4) for i in range(7)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL, 1.9), sharey=True)
    for y, (k, lab, c) in zip(ys, arms):
        s = N[f'rag/{k}']
        a.barh(y, s['mean'], .74, color=c)
        a.scatter(s['runs'], [y, y], s=3.5, color=INK, zorder=3, linewidths=0)
        a.text(max(s['runs']) + 2.5, y, f"{s['mean']:.1f}", va='center', fontsize=7.5)
        if 'diff' in s:
            b.plot(s['ci'], [y, y], color=c, lw=1.6, solid_capstyle='round')
            b.scatter(s['diff'], y, s=18, color=c, edgecolor='white', lw=.5, zorder=3)
            b.text(14.8, y, f"{s['diff']:+.1f}".replace('-', '−'), va='center', ha='right', fontsize=7.5)
    b.text(.8, ys[1], 'reference', va='center', fontsize=7, color=MUTED)
    a.set_yticks(ys, [x[1] for x in arms], fontsize=7.5)
    a.set_ylim(ys[-1] + .6, -.6)
    a.set_xlim(0, 72)
    a.set_xticks([0, 25, 50])
    a.set_title('Score (%)')
    b.axvline(0, color=MUTED, lw=.7)
    b.set_xlim(-7, 15)
    b.set_xticks([-5, 0, 5, 10], ['−5', '0', '5', '10'])
    b.set_title('Change (points)')
    b.spines['left'].set_visible(False)
    inches(fig, 1.02, .03, .19, .18, wspace=.08)
    save(fig, 'retrieval')


def stacked(ax, y, parts, total, h=.78, minw=5):
    left = 0
    for n, c, tc in parts:
        w = 100 * n / total
        ax.barh(y, w, h, left=left, color=c, edgecolor='white', lw=.6)
        if w >= minw:
            ax.text(left + w / 2, y, f'{w:.0f}', ha='center', va='center', color=tc, fontsize=7)
        left += w


def tool_use():
    """Two figures, as the categories differ. Python: first printed output; drawing tools: first image."""
    python = [('first', 'First call', PLUM, 'white'), ('silent', 'After silent call', LILAC, INK), ('crashed', 'After crash', AMBER, INK),
              ('never', 'Never', ROSE, 'white')]
    image = [('first', 'First call', PLUM, 'white'), ('later', 'Later call', LILAC, INK), ('never', 'No image', ROSE, 'white')]
    panels = [('tool_use_python', 1.75, python, 'no crash', [('coding', None, ALL)]),
              ('tool_use_drawing', 2.45, image, 'image', [('imggen', 'Matplotlib + RDKit', VISION), ('chem', 'ocdraw', VISION)])]
    for name_, height, keys, column, groups in panels:
        fig, ax = plt.subplots(figsize=(COL, height))
        y, ys, labs = 0, [], []
        for v, name, models in groups:
            if name:
                ax.text(0, y, name, fontweight='bold', fontsize=7.5, va='center')
                y += .95
            for m in models:
                d = TOOLS[f'{v}/{m}']
                stacked(ax, y, [(d[k], c, tc) for k, _, c, tc in keys] + [(d['tasks'] - d['used'], GREY, MUTED)], d['tasks'])
                ax.text(111, y, f"{d['calls'] / d['used']:.1f}", va='center', ha='right', fontsize=7.5)
                ax.text(128, y, f"{100 * d['good'] / d['calls']:.0f}%", va='center', ha='right', fontsize=7.5)
                ys.append(y)
                labs.append(NAME[m])
                y += 1
            y += .25
        top = -.6 if groups[0][1] else -1.35
        ax.text(109, top + .5, 'calls', ha='right', va='center', fontsize=7, color=MUTED)
        ax.text(128, top + .5, column, ha='right', va='center', fontsize=7, color=MUTED)
        ax.set_yticks(ys, labs)
        ax.set_ylim(y - .6, top)
        ax.set_xlim(0, 128)
        ax.set_xticks(range(0, 101, 25))
        ax.spines['bottom'].set_bounds(0, 100)
        h = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c, _ in keys] + [plt.Rectangle((0, 0), 1, 1, color=GREY)]
        ax.legend(h, [k[1] for k in keys] + ['Not used'], ncol=5, loc='lower left', bbox_to_anchor=(-.155, 1.0), **(LEG | dict(columnspacing=.7, handletextpad=.3)))
        ax.set_xlabel('Share of problems (%)', x=.39)
        inches(fig, .47, .03, .22, .32)
        save(fig, name_)


def relevance():
    rows = [('bm25', 'Past exams, BM25'), ('qwen', 'Past exams, Qwen'), ('sheetbm25', 'Cheat sheet, BM25'), ('sheetqwen', 'Cheat sheet, Qwen')]
    keys = [('helpful', 'Helpful', PLUM, 'white'), ('related', 'Related', LILAC, INK), ('irrelevant', 'Irrelevant', ROSE, 'white'),
            ('misleading', 'Misleading', INK, 'white'), ('nothing', 'None found', GREY, MUTED)]
    fig, ax = plt.subplots(figsize=(COL, 1.2))
    for i, (k, _) in enumerate(rows):
        left = 0
        for key, _, c, tc in keys:
            n = J[k][key]
            if n:
                ax.barh(i, n, .78, left=left, color=c, edgecolor='white', lw=.6)
                ax.text(left + n / 2, i, n, ha='center', va='center', color=tc, fontsize=7 if n > 1 else 6)
            left += n
    ax.set_yticks(range(4), [r[1] for r in rows], fontsize=7.5)
    ax.set_ylim(3.5, -.5)
    ax.set_xlim(0, 50.2)
    ax.set_xticks([])
    ax.grid(False)
    ax.spines[['bottom', 'left']].set_visible(False)
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c, _ in keys]
    fig.legend(h, [k[1] for k in keys], ncol=5, loc='upper left', bbox_to_anchor=(.01, .995), **(LEG | dict(columnspacing=.75, handletextpad=.3)))
    inches(fig, 1.02, .02, .22, .03)
    save(fig, 'relevance')


scores('dataset_base', ALL, AC, 'ac_scores', .115)
scores('dataset_igen', VISION, IG, 'drawing_scores', .125)
types(['kimi', 'glm'], 'drawing_types')
types(['gemma', 'apertus'], 'drawing_types_weak')
retrieval()
tool_use()
relevance()
print(*sorted(p.name for p in OUT.glob('*.pdf')), sep='\n')
