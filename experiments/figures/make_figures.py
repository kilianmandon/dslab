"""Poster figures for the final experiments (offline: reads the local datasets, no model calls).

    python3 experiments/figures/make_figures.py          # from the repository root

Writes PNG (200 dpi) + SVG to experiments/reports/figures/. Inputs (pull them with ./utils/data.sh pull):
  llm-exam-solving/dataset_base   AC baselines (batches base_r{1,2,3}_{superbasic,basic,images,coding})
  llm-exam-solving/dataset_igen   image-generation exams (igen_r{1,2}_{noimg,imggen,chem})
  llm-exam-solving/dataset_rag    past-exam retrieval (ragn_r*_{norag,bm25,qwen}_<model>)
  llm-exam-solving/out/           run logs (Gemma failure modes)
  llm-exam-solving/out/_partial/truncated/   samples before the stream-truncation fix

Score of a sample = awarded / max points of its grades (%); a model/variant/repeat mean is the mean over exams.
Colours follow the model (fixed slot per model in every figure); palette validated with the dataviz validator
(categorical, light surface): first five slots of the reference palette.
"""
import collections
import glob
import json
import os
import re
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[2]
SOLVER = ROOT / 'llm-exam-solving'
OUT = ROOT / 'experiments' / 'reports' / 'figures'
# POSTER=1: write PDFs for the A1 poster to poster/figures/gen/, every figure narrowed to POSTER_WIDTH inches so
# that its 10 pt text prints at ~17 pt when the figure fills a poster column (~24 cm).
POSTER = os.environ.get('POSTER') == '1'
POSTER_WIDTH = float(os.environ.get('POSTER_WIDTH', 5.6))
if POSTER:
    OUT = ROOT / 'poster' / 'figures' / os.environ.get('POSTER_OUT', 'gen')
    _subplots, _figure = plt.subplots, plt.figure

    def _narrow(kw):
        if 'figsize' in kw:
            w, h = kw['figsize']
            kw['figsize'] = (POSTER_WIDTH, h * max(POSTER_WIDTH / w, 0.62))
        return kw

    plt.subplots = lambda *a, **kw: _subplots(*a, **_narrow(kw))
    plt.figure = lambda *a, **kw: _figure(*a, **_narrow(kw))

# ---- design tokens (dataviz reference palette, light mode) ----
SURFACE, INK, INK2, GRID, AXIS = '#ffffff', '#191919', '#666666', '#e7e7e7', '#c2c2c2'
MODELS = [  # key, display name, model-id substring, colour (fixed slot)
    ('kimi', 'Kimi K3.1', 'Kimi-K3.1', '#257de0'),
    ('glm', 'GLM 5.3 Flash', 'GLM-5.3', '#f47230'),
    ('gptoss', 'gpt-oss-120b', 'gpt-oss', '#00b894'),
    ('gemma', 'Gemma 4 31B', 'gemma-4', '#f2a600'),
    ('apertus', 'Apertus 1.5 70B', 'Apertus', '#ee7fac'),
]
NAME = {k: n for k, n, _, _ in MODELS}
COLOR = {k: c for k, _, _, c in MODELS}
BLUE_RAMP = ['#ffffff', '#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e']

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'], 'font.size': 10,
    'axes.edgecolor': AXIS, 'axes.labelcolor': INK2, 'axes.titlecolor': INK, 'axes.titlesize': 11,
    'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True,
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'legend.frameon': False,
    'legend.labelcolor': INK2, 'svg.fonttype': 'none',
})


def model_key(model_id):
    for k, _, sub, _ in MODELS:
        if sub.lower() in model_id.lower():
            return k
    return None


def load(dataset):
    """Samples of a dataset folder with their score (%) and runtime (min); unscored samples are skipped."""
    d = SOLVER / dataset
    rows = []
    for line in open(d / 'samples.jsonl'):
        s = json.loads(line)
        p = d / 'scores' / f"{s['sample_id']}.json"
        if not p.exists():
            continue
        g = json.load(open(p))['grades']
        mx = sum(x['max_points'] for x in g)
        if not mx:
            continue
        rows.append(dict(id=s['sample_id'], batch=s['batch'], exam=s['exam'], model=model_key(s['model']),
                         score=100 * sum(x['awarded_points'] for x in g) / mx,
                         minutes=(float(s['t_end']) - float(s['t_start'])) / 60))
    return rows


def cell_means(rows, parse):
    """{(model, variant): {repeat: mean over exams}} with parse(batch) -> (repeat, variant) or None."""
    acc = collections.defaultdict(list)
    for r in rows:
        pv = parse(r['batch'])
        if pv and r['model']:
            acc[r['model'], pv[1], pv[0]].append(r['score'])
    out = collections.defaultdict(dict)
    for (m, v, rep), xs in acc.items():
        out[m, v][rep] = st.mean(xs)
    return out


def style(ax, ylabel='Score (% of points)', ylim=(0, 100)):
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis='x', visible=False)


def save(fig, name):
    if POSTER:  # titles, subtitles and footnotes go into the poster's LaTeX captions instead
        if fig._suptitle is not None:
            fig._suptitle.set_text('')
        for ax in fig.axes:
            if len(ax.get_title(loc='left')) > 30:
                ax.set_title('', loc='left')
            for t in list(ax.texts):
                if t.get_transform() == ax.transAxes and len(t.get_text()) > 40:
                    t.remove()
            leg = ax.get_legend()
            if leg is not None and len(leg.get_texts()) > 3:  # wrap wide legends into rows of 3
                handles, labels = ax.get_legend_handles_labels()
                if handles:
                    loc, anchor = leg._loc, leg.get_bbox_to_anchor()
                    ax.legend(handles, [l.replace(' 1.5 70B', '').replace(' 5.3 Flash', '').replace(' 4 31B', '')
                                        .replace(' K3.1', '') for l in labels], ncol=len(labels), loc='upper left',
                              bbox_to_anchor=anchor.transformed(ax.transAxes.inverted()).bounds[:2], fontsize=8.5,
                              handlelength=1.0, handletextpad=0.3, columnspacing=0.8)
        if (fig._suptitle is not None or len(fig.axes) > 1) and not getattr(fig, 'fixed_layout', False):
            fig.tight_layout()
        for _ in range(4):  # fit the tight bounding box (labels, legend) to POSTER_WIDTH
            w, h = fig.get_size_inches()
            tight = fig.get_tightbbox(fig.canvas.get_renderer()).width
            if abs(tight - POSTER_WIDTH) < 0.05:
                break
            fig.set_size_inches(max(2.5, w + POSTER_WIDTH - tight), h)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f'{name}.png', dpi=200, bbox_inches='tight')
    fig.savefig(OUT / (f'{name}.pdf' if POSTER else f'{name}.svg'), bbox_inches='tight')
    plt.close(fig)
    print('wrote', OUT / f'{name}.png')


def grouped_bars(ax, means, models, variants, vlabels):
    """Columns = mean of the repeat means, dots = individual repeats, value on the cap."""
    n = len(models)
    width = 0.8 / n
    for i, m in enumerate(models):
        for j, v in enumerate(variants):
            reps = means.get((m, v))
            if not reps:
                continue
            x = j + (i - (n - 1) / 2) * width
            mean = st.mean(reps.values())
            ax.bar(x, mean, width * 0.86, color=COLOR[m], label=NAME[m] if j == 0 else None, zorder=2)
            ax.scatter([x] * len(reps), list(reps.values()), s=14, color=INK, zorder=3, linewidths=0)
            ax.text(x, max(reps.values()) + 1.5, f'{mean:.0f}', ha='center', va='bottom', fontsize=7.5, color=INK)
    ax.set_xticks(range(len(variants)))
    ax.set_xticklabels(vlabels)


# ---------------------------------------------------------------- figures
def fig_ac_baselines(base):
    parse = lambda b: (lambda m: (m[1], m[2]) if m else None)(re.match(r'base_(r\d)_(superbasic|basic|images|coding)$', b))
    means = cell_means(base, parse)
    variants = ['superbasic', 'basic', 'images', 'coding']
    vl = ['Whole exam\nin one call', 'Split by\nproblem', '+ page\nimages', '+ Python\ntool']
    if POSTER:
        vl = ['whole\nexam', 'per\nproblem', '+ page\nimages', '+ Python\ntool']
    fig, ax = plt.subplots(figsize=(10, 4.6))
    grouped_bars(ax, means, [m for m, *_ in MODELS], variants, vl)
    style(ax)
    ax.set_title('AC Praktikum (23 exams): mean score per model and solver variant', pad=22)
    ax.legend(ncol=5, loc='upper left', bbox_to_anchor=(0, -0.2), fontsize=9)
    ax.text(0, 1.025, 'column = mean of repeats · dot = one repeat (Kimi, gpt-oss, Gemma: 3; GLM, Apertus: 2) · '
            'gpt-oss has no vision, so no page-image variant', transform=ax.transAxes, ha='left', fontsize=8, color=INK2)
    save(fig, '1_ac_baselines')
    return means


def fig_igen(igen):
    parse = lambda b: (lambda m: (m[1], m[2]) if m else None)(re.match(r'igen_(r\d)_(noimg|imggen|chem)$', b))
    means = cell_means(igen, parse)
    models = ['kimi', 'glm', 'apertus'] if os.environ.get('POSTER_NO_GEMMA') else ['kimi', 'glm', 'gemma', 'apertus']
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    grouped_bars(ax, means, models, ['noimg', 'imggen', 'chem'],
                 ['no tool', 'plotting\ntool', 'chemistry\ntool'] if POSTER else
                 ['No drawing tool', 'Generic drawing tool\n(matplotlib)', 'Chemistry drawing tool\n(ocdraw)'])
    style(ax)
    ax.set_title('Image-generation exams (9 exams, 2 repeats): drawing tools add ~40 points')
    ax.legend(ncol=4, loc='upper left', bbox_to_anchor=(0, -0.2), fontsize=9)
    save(fig, '2_igen_tools')
    return means



def fig_igen_dots(igen):
    """Compact alternative to the drawing-exam table: one row per model, dots for no tool / generic / chemistry tool."""
    parse = lambda b: (lambda m: (m[1], m[2]) if m else None)(re.match(r'igen_(r\d)_(noimg|imggen|chem)$', b))
    means = cell_means(igen, parse)
    variants = [('noimg', 'no tool', '#9dc8f7', 'o'), ('imggen', 'plotting tool', '#338ced', 's'),
                ('chem', 'chemistry tool', '#0e3d7e', 'D')]
    models = ['kimi', 'glm', 'apertus']
    fig, ax = plt.subplots(figsize=(8.5, 3.0))
    for y, m in enumerate(reversed(models)):
        vals = {v: st.mean(means[m, v].values()) for v, *_ in variants}
        ax.plot([min(vals.values()), max(vals.values())], [y, y], color=AXIS, lw=2, zorder=1)
        for k, (v, lab, c, mk) in enumerate(variants):
            ax.scatter(vals[v], y + {'noimg': 0, 'imggen': 0.14, 'chem': -0.14}[v], s=90, color=c, marker=mk, edgecolor='white', linewidth=1.5, zorder=3,
                       label=lab if y == 0 else None)
        lo, hi = vals['noimg'], max(vals['imggen'], vals['chem'])
        ax.text(lo - 2.5, y, f'{lo:.0f}', ha='right', va='center', fontsize=10, color=INK)
        ax.text(hi + 2.5, y, f'{hi:.0f}', ha='left', va='center', fontsize=10, color=INK)
    ax.set_yticks(range(len(models)), [NAME[m].split(' ')[0] for m in reversed(models)])
    ax.set_xlim(-8, 108); ax.set_ylim(-0.6, len(models) - 0.4)
    ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xlabel('score on drawing exams (% of points)', color=INK2)
    ax.grid(axis='x', color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ('top', 'right', 'left'):
        ax.spines[sp].set_visible(False)
    ax.spines['bottom'].set_color(AXIS); ax.tick_params(colors=INK2, length=0)
    ax.legend(ncol=3, loc='lower left', bbox_to_anchor=(0, 1.0), frameon=False, fontsize=9.5,
              handletextpad=0.3, columnspacing=1.2)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.82, bottom=0.25)
    fig.fixed_layout = True
    save(fig, '2b_igen_dots')

def fig_igen_per_exam(igen):
    """Per exam, one row: dots for no tool / generic tool / chemistry tool, joined by a line (one panel per model)."""
    variants = [('noimg', 'no drawing tool', '#9dc8f7', 'o'), ('imggen', 'generic tool (matplotlib)', '#338ced', 's'),
                ('chem', 'chemistry tool (ocdraw)', '#0e3d7e', 'D')]
    models = ['kimi', 'glm']   # Apertus and Gemma stay below 20 on every exam
    acc = collections.defaultdict(list)
    for r in igen:
        m = re.match(r'igen_r\d_(noimg|imggen|chem)$', r['batch'])
        if m and r['model'] in models:
            acc[r['exam'], r['model'], m[1]].append(r['score'])
    exams = sorted({r['exam'] for r in igen})
    order = sorted(exams, key=lambda e: st.mean(acc[e, 'kimi', 'noimg']))  # most drawing-dependent first
    labels = [re.sub(r'^image_gen_\d+_', '', e).replace('_', ' ').replace('topizitaet', 'Topizität')
              .replace('aromatizitaet', 'Aromatizität').title().replace('Mo ', 'MO-') for e in order]
    if POSTER:
        short = {'Strukturformeln': 'Structures', 'Konformation Ringe': 'Ring conform.', 'Symmetrie Topizität': 'Symmetry',
                 'Resonanz Aromatizität': 'Resonance', 'Konformation Offenkettig': 'Chain conform.',
                 'MO-Diagramme': 'MO diagrams', 'Stereochemie': 'Stereochem.',
                 'Isomere Funktionelle Gruppen': 'Isomers', 'Thermochemie Kinetik': 'Thermochem.'}
        labels = [short.get(l, l) for l in labels]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    for ax, mk in zip(axes, models):
        for i, e in enumerate(order):
            vals = [st.mean(acc[e, mk, v]) for v, *_ in variants]
            ax.plot([min(vals), max(vals)], [i, i], color=AXIS, linewidth=2, zorder=1, solid_capstyle='round')
            for (v, lab, col, mrk), val in zip(variants, vals):
                ax.scatter(val, i, s=46, color=col, marker=mrk, edgecolors=SURFACE, linewidths=1.5, zorder=3,
                           label=lab if i == 0 else None)
        ax.set_xlim(-3, 103)
        ax.set_title(NAME[mk], fontsize=10.5)
        ax.set_xlabel('score (% of points)')
        for side in ('top', 'right', 'left'):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
        ax.grid(axis='y', visible=False)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels(labels)
    axes[0].invert_yaxis()
    axes[0].legend(ncol=3, loc='upper left', bbox_to_anchor=(0, -0.16), fontsize=9)
    fig.suptitle('Image-generation exams: where a drawing tool matters (mean of 2 repeats; rows sorted by Kimi without a tool)',
                 x=0.01, ha='left', fontsize=11, weight='bold', color=INK)
    fig.subplots_adjust(left=0.24, right=0.98, wspace=0.08, top=0.86, bottom=0.2)
    if POSTER:
        axes[0].legend(ncol=3, loc='upper left', bbox_to_anchor=(-0.45, -0.2), fontsize=8.5,
                       handletextpad=0.2, columnspacing=0.8)
        fig.subplots_adjust(left=0.22, right=0.97, wspace=0.2)
        for a in axes:
            a.set_xticks([0, 50, 100])
            a.set_xlabel('score (%)')
        fig.fixed_layout = True
    save(fig, '3_igen_per_exam')


def fig_repeat_stability(base):
    acc = collections.defaultdict(dict)
    for r in base:
        m = re.match(r'base_(r\d)_basic$', r['batch'])
        if m:
            acc[r['model'], r['exam']][m[1]] = r['score']
    fig, axes = plt.subplots(1, 5, figsize=(12.5, 2.9), sharex=True, sharey=True)
    for ax, (m, name, _, col) in zip(axes, MODELS):
        pts = [(v['r1'], v['r2']) for (mm, _), v in acc.items() if mm == m and 'r1' in v and 'r2' in v]
        ax.plot([0, 100], [0, 100], color=INK2, linewidth=1.2, linestyle=(0, (6, 4)), zorder=1)
        ax.scatter(*zip(*pts), s=22, color=col, edgecolors=SURFACE, linewidths=1, zorder=2)
        diffs = [abs(a - b) for a, b in pts]
        ax.set_title(name, fontsize=10)
        ax.text(0.97, 0.05, f'median |Δ| {st.median(diffs):.1f}', transform=ax.transAxes, ha='right', fontsize=8, color=INK2)
        ax.set_xlim(-3, 103)
        ax.set_ylim(-3, 103)
        ax.set_aspect('equal')
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.set_xlabel('repeat 1 (%)')
    axes[0].set_ylabel('repeat 2 (%)')
    fig.suptitle('Run-to-run stability: per-exam score, repeat 1 vs repeat 2 (AC, split by problem)',
                 x=0.06, ha='left', fontsize=11, weight='bold', color=INK)
    save(fig, '4_repeat_stability')


def fig_truncation_fix(base):
    """Superbasic means before (truncated samples' old scores) and after the retry fix + reruns."""
    tdir = SOLVER / 'out' / '_partial' / 'truncated'
    # map backed-up sample logs -> (batch, model, exam) via the run logs moved alongside
    first_ts = {}
    for f in glob.glob(str(tdir / 'base_r*_*' / '*' / '*' / 'run_log.jsonl')):
        ts = json.loads(open(f).readline())['ts']
        parts = Path(f).parts
        first_ts[round(ts, 3)] = (parts[-4], parts[-3], parts[-2])
    old = {}
    for f in glob.glob(str(tdir / 'dataset_base' / 'logs' / '*.jsonl')):
        sid = Path(f).stem
        key = first_ts.get(round(json.loads(open(f).readline())['ts'], 3))
        sp = tdir / 'dataset_base' / 'scores' / f'{sid}.json'
        if key and sp.exists():
            g = json.load(open(sp))['grades']
            old[key] = 100 * sum(x['awarded_points'] for x in g) / sum(x['max_points'] for x in g)
    cur = {(r['batch'], r['model'], r['exam']): r['score'] for r in base}
    cases = [('kimi', 'base_r3_superbasic'), ('gptoss', 'base_r2_superbasic'), ('gptoss', 'base_r3_superbasic')]
    fig, ax = plt.subplots(figsize=(7.5, 2.4))
    for i, (m, b) in enumerate(cases):
        keys = [k for k in cur if k[0] == b and k[1] == m]
        after = st.mean(cur[k] for k in keys)
        before = st.mean(old.get(k, cur[k]) for k in keys)
        n = sum(k in old for k in keys)
        ax.plot([before, after], [i, i], color=GRID, linewidth=6, solid_capstyle='round', zorder=1)
        ax.scatter([before], [i], s=70, color=SURFACE, edgecolors=COLOR[m], linewidths=2, zorder=2)
        ax.scatter([after], [i], s=70, color=COLOR[m], edgecolors=SURFACE, linewidths=2, zorder=3)
        ax.text(before - 2, i, f'{before:.1f}', ha='right', va='center', fontsize=8.5, color=INK2)
        ax.text(after + 2, i, f'{after:.1f}', ha='left', va='center', fontsize=8.5, color=INK)
        ax.text(102, i, f'{n} of 23 exams rerun', va='center', fontsize=8, color=INK2)
    ax.set_yticks(range(len(cases)))
    ax.set_yticklabels([f"{NAME[m]}  {b.split('_')[1]}" for m, b in cases])
    ax.set_xlim(30, 100)
    ax.invert_yaxis()
    ax.set_xlabel('mean score, whole exam in one call (%)')
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis='y', visible=False)
    ax.set_title('Server-truncated streams: before (○) and after (●) retrying cut-off answers')
    save(fig, '5_truncation_fix')


def fig_rag(rag):
    parse = lambda b: (lambda m: (m[1], m[2]) if m else None)(re.match(r'ragn_(r\d)_(norag|bm25|qwen)_\w+$', b))
    means = cell_means(rag, parse)
    models = ['kimi', 'glm', 'gemma', 'apertus']
    rets = [('norag', 'no retrieval'), ('bm25', 'BM25'), ('qwen', 'Qwen embeddings')]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    n = len(rets)
    width = 0.8 / n
    shades = ['#c2c2c2', '#666666', '#191919']   # neutral ink steps: retriever is ordinal-free secondary info
    for j, m in enumerate(models):
        for i, (rk, rl) in enumerate(rets):
            reps = means.get((m, rk))
            if not reps:
                continue
            x = j + (i - (n - 1) / 2) * width
            mean = st.mean(reps.values())
            ax.bar(x, mean, width * 0.86, color=COLOR[m], alpha=[0.45, 0.75, 1.0][i], zorder=2,
                   hatch=['', '', '////'][i], edgecolor=SURFACE, linewidth=0)
            ax.scatter([x] * len(reps), list(reps.values()), s=12, color=INK, zorder=3, linewidths=0)
            ax.text(x, max(reps.values()) + 1.5, f'{mean:.0f}', ha='center', va='bottom', fontsize=7.5, color=INK)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([NAME[m] for m in models])
    style(ax)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor='#666666', alpha=a, hatch=h, label=l, edgecolor=SURFACE)
                       for a, h, (_, l) in zip([0.45, 0.75, 1.0], ['', '', '////'], rets)],
              ncol=3, loc='upper left', bbox_to_anchor=(0, -0.1), fontsize=9)
    ax.set_title('Past-exam retrieval (11 AC exams, whole-problem solving): little to no gain')
    save(fig, '6_rag')


def fig_runtime(base):
    acc = collections.defaultdict(lambda: ([], []))
    for r in base:
        if re.match(r'base_r\d_basic$', r['batch']) and r['model']:
            acc[r['model']][0].append(r['minutes'])
            acc[r['model']][1].append(r['score'])
    fig, ax = plt.subplots(figsize=(7, 4.2))
    markers = ['o', 's', 'D', '^', 'v']
    for (m, name, _, col), mk in zip(MODELS, markers):
        mins, sc = acc[m]
        x, y = st.median(mins), st.mean(sc)
        ax.scatter([x], [y], s=90, color=col, marker=mk, edgecolors=SURFACE, linewidths=2, zorder=3)
        ax.annotate(name, (x, y), xytext=(8, -3), textcoords='offset points', fontsize=9, color=INK)
    ax.set_xlabel('median wall-clock time per exam (min, split by problem, 5 problems in parallel)')
    style(ax)
    ax.set_xlim(0, 27)
    ax.set_title('Score vs solving time per exam (AC, split by problem)')
    save(fig, '7_score_vs_time')


def fig_gemma_failures():
    """Share of Gemma runs where the model says its input is corrupted, and garble-retry rate per call."""
    bad = re.compile(r'corrupted|fragmented', re.I)
    groups = [('superbasic', 'base_r*_superbasic'), ('basic', 'base_r*_basic'), ('images', 'base_r*_images'),
              ('noimg (igen)', 'igen_r*_noimg'), ('coding', 'base_r*_coding'), ('generic draw', 'igen_r*_imggen'),
              ('chem draw', 'igen_r*_chem')]
    res = []
    for label, pat in groups:
        runs = complain = calls = garb = 0
        for f in glob.glob(str(SOLVER / 'out' / pat / 'gemma' / '*' / 'run_log.jsonl')):
            txt = open(f).read()
            runs += 1
            complain += bool(bad.search(txt))
            calls += txt.count('"kind": "llm_call"')
            garb += txt.count('"kind": "garbled_retry"')
        res.append((label, 100 * complain / max(1, runs), 100 * garb / max(1, calls), runs))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    w = 0.36
    for i, (label, comp, gar, n) in enumerate(res):
        ax.bar(i - w / 2, comp, w * 0.9, color=COLOR['gemma'], zorder=2, label='runs with an "input is corrupted" answer' if i == 0 else None)
        ax.bar(i + w / 2, gar, w * 0.9, color='#c98a00', zorder=2, hatch='////', edgecolor=SURFACE, linewidth=0,
               label='calls retried as garbled' if i == 0 else None)
        ax.text(i - w / 2, comp + 1.5, f'{comp:.0f}', ha='center', fontsize=7.5, color=INK)
        ax.text(i + w / 2, gar + 1.5, f'{gar:.0f}', ha='center', fontsize=7.5, color=INK)
    ax.axvline(3.5, color=AXIS, linewidth=1)
    ax.text(1.5, 104, 'no tools', ha='center', fontsize=9, color=INK2)
    ax.text(5, 104, 'with tools', ha='center', fontsize=9, color=INK2)
    ax.set_xticks(range(len(res)))
    ax.set_xticklabels([f'{l}\n(n={n})' for l, _, _, n in res], fontsize=8.5)
    style(ax, ylabel='%', ylim=(0, 110))
    ax.legend(loc='upper left', bbox_to_anchor=(0, -0.2), ncol=2, fontsize=9)
    ax.set_title('Gemma 4 on the CSCS endpoint: failure modes concentrate in the tool variants', pad=16)
    save(fig, '8_gemma_failures')


def fig_ac_categories():
    """Per-tag score (AC, split by problem) from the final report's summary.csv."""
    import csv
    rows = list(csv.DictReader(open(ROOT / 'experiments' / 'reports' / 'final-baselines-ac' / 'summary.csv')))
    tags = {}
    for r in rows:
        s = json.loads(r['solver_settings'])
        if not r['category_id'].startswith('tag:') or not s.get('use_task_splitting') or s.get('use_images') \
                or s.get('use_coding'):
            continue
        m = model_key(r['solver_model'])
        if m and r['mean_score_fraction']:
            tags.setdefault(r['category_id'], {})[m] = (100 * float(r['mean_score_fraction']), r['category_id'])
    counts = {c['category_id']: len(c['members'])
              for c in json.load(open(ROOT / 'experiments' / 'reports' / 'final-baselines-ac' / 'task_categories.json'))['categories']}
    keep = sorted([t for t in tags if counts.get(t, 0) >= 15 and len(tags[t]) == 5],
                  key=lambda t: -tags[t]['kimi'][0])
    fig, ax = plt.subplots(figsize=(10, 4.8))
    n = len(MODELS)
    for i, (m, name, _, col) in enumerate(MODELS):
        ys = [j + (i - (n - 1) / 2) * 0.16 for j in range(len(keep))]
        ax.scatter([tags[t][m][0] for t in keep], ys, s=40, color=col, edgecolors=SURFACE, linewidths=1.5,
                   label=name, zorder=3, marker=['o', 's', 'D', '^', 'v'][i])
    ax.set_yticks(range(len(keep)))
    ax.set_yticklabels([f"{t.split(':', 1)[1].replace('requires_', '').replace('_', ' ')} ({counts[t]} tasks)" for t in keep])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel('score (% of points, split by problem)')
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis='y', visible=False)
    ax.legend(ncol=5, loc='upper left', bbox_to_anchor=(0, -0.12), fontsize=9)
    ax.set_title('AC Praktikum: score by required skill (task tags, ≥15 tasks)')
    save(fig, '9_ac_skills')


def fig_subpart(rag):
    """Same 11 AC exams: whole-problem solving vs one call per subpart (+ retrieval / cheat sheet) for the two
    weakest models."""
    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rag:
        m = re.match(r'ragn_(r\d)_norag_(apertus|gemma)$', r['batch'])
        if m:
            acc[m[2], 'whole'][m[1]].append(r['score'])
        m = re.match(r'rags_(r\d)_sp_(norag|bm25|qwen|hybrid|sheetbm25|sheetqwen)_(apertus|gemma)$', r['batch'])
        if m:
            acc[m[3], m[2]][m[1]].append(r['score'])
    cols = [('apertus', 'whole', 'whole problem'), ('apertus', 'norag', 'per subpart'),
            ('apertus', 'bm25', '+ BM25 past exams'), ('apertus', 'qwen', '+ Qwen past exams'),
            ('apertus', 'hybrid', '+ hybrid retrieval'), ('apertus', 'sheetbm25', '+ cheat sheet (BM25)'),
            ('apertus', 'sheetqwen', '+ cheat sheet (Qwen)'), ('gemma', 'whole', 'whole problem'),
            ('gemma', 'norag', 'per subpart')]
    if os.environ.get('POSTER_NO_GEMMA'):
        cols = cols[:7]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    xs = [0, 1.2, 2.2, 3.2, 4.2, 5.2, 6.2, 7.8, 9.0]
    xs = xs[:len(cols)]
    for x, (m, k, label) in zip(xs, cols):
        reps = {r: st.mean(v) for r, v in acc[m, k].items()}
        if not reps:
            continue
        mean = st.mean(reps.values())
        ax.bar(x, mean, 0.7, color=COLOR[m], alpha=0.5 if k == 'whole' else 1.0, zorder=2)
        ax.scatter([x] * len(reps), list(reps.values()), s=14, color=INK, zorder=3, linewidths=0)
        ax.text(x, max(reps.values()) + 1.5, f'{mean:.0f}', ha='center', va='bottom', fontsize=8.5, color=INK)
    ax.set_xticks(xs)
    ax.set_xticklabels([c[2] for c in cols], rotation=30, ha='right', fontsize=8.5)
    ax.text(3.1, 104, NAME['apertus'], ha='center', fontsize=9.5, color=INK, weight='bold')
    if len(cols) > 7:
        ax.text(8.4, 104, NAME['gemma'], ha='center', fontsize=9.5, color=INK, weight='bold')
    style(ax, ylim=(0, 110))
    ax.set_title('One call per subpart lifts the weaker models (same 11 AC exams); retrieval adds little', pad=14)
    ax.text(0, -0.42, 'light column = whole problem per call · dot = one repeat · Gemma per subpart: 1 repeat, '
            'concurrency-capped run', transform=ax.transAxes, fontsize=8, color=INK2)
    save(fig, '10_subpart_solving')


EXAMPLES = Path(__file__).resolve().parent / 'examples'


def fig_igen_examples():
    """Two showcase tasks: the chemistry drawing tool turns a failed or missing drawing into a full-mark one."""
    import matplotlib.image as mpimg
    fig = plt.figure(figsize=(12, 6.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], height_ratios=[1, 1], wspace=0.08, hspace=0.32)
    rows = [
        ('Kimi K3.1 · Konformation (Ringe), Aufgabe 16 b · 12 points',
         'Draw the double Newman projections along C1–C2 and C4–C5\nof both ring-flip conformers; mark a '
         '1,3-diaxial and a gauche interaction.',
         'Generic tool (matplotlib):  0 %  (both repeats)\nSpent all 7 tool turns computing chair\ncoordinates '
         'in numpy; never drew a projection.',
         'Chemistry tool:  92 %\n' + "od.double_newman(c1={'ax':'H','eq':'Me'},\n    c2={'ax':'OEt','eq':'H'}, "
         "c4={'ax':'tBu',...})",
         'kimi_chem_aufgabe16b_double_newman.png'),
        ('Apertus 1.5 70B · MO-Diagramme, Aufgabe 7 · 6 points',
         'Draw the π orbitals of benzene with Hückel phases and nodal\nplanes, fill in the electrons, mark HOMO '
         'and LUMO.',
         'Generic tool / no tool:  0 %  (both repeats)\nA list of six orbitals in prose, no diagram;\n'
         'the orbital ordering is wrong.',
         'Chemistry tool:  100 %\nod.huckel(6, cyclic=True, electrons=6)',
         'apertus_chem_aufgabe7_benzene_huckel.png'),
    ]
    for i, (head, task, before, after, img) in enumerate(rows):
        ax = fig.add_subplot(gs[i, 0])
        ax.axis('off')
        ax.text(0, 1.0, head, fontsize=10.5, weight='bold', color=INK, va='top', transform=ax.transAxes)
        ax.text(0, 0.84, task, fontsize=9, color=INK2, va='top', style='italic', transform=ax.transAxes)
        ax.text(0, 0.56, before, fontsize=9, color=INK, va='top', transform=ax.transAxes,
                bbox=dict(boxstyle='round,pad=0.5', facecolor='#f3f3f3', edgecolor='none'))
        ax.text(0, 0.18, after, fontsize=9, color=INK, va='top', family='DejaVu Sans Mono', transform=ax.transAxes,
                bbox=dict(boxstyle='round,pad=0.5', facecolor='#e6f0fc', edgecolor='none'))
        axi = fig.add_subplot(gs[i, 1])
        axi.imshow(mpimg.imread(EXAMPLES / img))
        axi.axis('off')
    fig.suptitle('What the chemistry drawing tool changes: two tasks', x=0.01, ha='left', fontsize=11,
                 weight='bold', color=INK)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.02)
    save(fig, '11_igen_examples')


def paired_effects(rag):
    """{(setup, retriever): [per-exam mean over repeats of (arm - no retrieval)]}, same exam and repeat paired."""
    S = {}
    for r in rag:
        m = re.match(r'rags_(r\d)_sp_(\w+?)_apertus$', r['batch'])
        if m:
            S['apertus-sub', m[2], m[1], r['exam']] = r['score']
        m = re.match(r'ragn_(r[12])_(norag|bm25|qwen)_(kimi|glm|apertus)$', r['batch'])
        if m:
            S[m[3], m[2], m[1], r['exam']] = r['score']
    out = {}
    for setup, arm, _, _ in {k for k in S}:
        if arm == 'norag' or (setup, arm) in out:
            continue
        per = collections.defaultdict(list)
        for (s2, a2, rep, ex), v in S.items():
            if s2 == setup and a2 == arm and (setup, 'norag', rep, ex) in S:
                per[ex].append(v - S[setup, 'norag', rep, ex])
        out[setup, arm] = [st.mean(v) for v in per.values()]
    return out


def bootstrap_ci(xs, n=4000, seed=0):
    import random
    rnd = random.Random(seed)
    means = sorted(st.mean(rnd.choices(xs, k=len(xs))) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def fig_retrieval_effect(rag):
    eff = paired_effects(rag)
    rows = [  # (setup, arm, label, model colour key)
        ('kimi', 'bm25', 'Kimi · BM25', 'kimi'), ('kimi', 'qwen', 'Kimi · Qwen', 'kimi'),
        ('glm', 'bm25', 'GLM · BM25', 'glm'), ('glm', 'qwen', 'GLM · Qwen', 'glm'),
        ('apertus', 'bm25', 'Apertus · BM25', 'apertus'), ('apertus', 'qwen', 'Apertus · Qwen', 'apertus'),
        ('apertus-sub', 'bm25', 'Apertus · BM25', 'apertus'),
        ('apertus-sub', 'qwen', 'Apertus · Qwen', 'apertus'),
        ('apertus-sub', 'hybrid', 'Apertus · hybrid', 'apertus'),
        ('apertus-sub', 'sheetbm25', 'Apertus · cheat sheet (BM25)', 'apertus'),
        ('apertus-sub', 'sheetqwen', 'Apertus · cheat sheet (Qwen)', 'apertus'),
    ]
    fig, ax = plt.subplots(figsize=(9, 5.4))
    for i, (setup, arm, label, mk) in enumerate(rows):
        xs = eff[setup, arm]
        lo, hi = bootstrap_ci(xs)
        mean = st.mean(xs)
        ax.plot([lo, hi], [i, i], color=COLOR[mk], linewidth=2.5, solid_capstyle='round', zorder=2)
        ax.scatter(mean, i, s=60, color=COLOR[mk], edgecolors=SURFACE, linewidths=1.5, zorder=3)
        ax.text(9.6, i, f'{mean:+.1f}', va='center', ha='right', fontsize=9, color=INK)
    ax.axvline(0, color=INK2, linewidth=1, zorder=1)
    ax.axhline(5.5, color=GRID, linewidth=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[2] for r in rows])
    ax.set_xlim(-8, 10)
    ax.set_xlabel('change vs. no retrieval (points)' if POSTER else
                  'change vs. no retrieval (points, same exam and repeat; line = 95% bootstrap CI over 11 exams)')
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis='y', visible=False)
    ax.text(-7.8, -0.55, 'whole problem per call' if POSTER else 'past exams, whole problem per call', fontsize=8.5, color=INK2, va='bottom', style='italic')
    ax.text(-7.8, 5.45, 'one call per subpart' if POSTER else 'past exams or cheat sheet, one call per subpart',
            fontsize=8.5, color=INK2, va='bottom', style='italic', bbox=dict(facecolor=SURFACE, edgecolor='none', pad=1))
    ax.set_ylim(len(rows) - 0.5, -1.0)
    ax.set_title('Retrieval effect on 11 AC exams (2 repeats): every interval includes zero', pad=10)
    save(fig, '12_retrieval_effect')


def fig_sheet_judged():
    """GLM pairwise judgement of Apertus answers with vs. without context (cheat-sheet effect test)."""
    path = SOLVER / 'out' / 'cheatsheet_mining' / 'design' / 'design-v1' / 'effect_t05b' / 'summary.json'
    sm = json.load(open(path))
    arms = [('sheet', 'Mined cheat-sheet entries\n(retrieved, gated)'), ('oracle', 'Oracle hint written\nfrom the master answer')]
    cols = [('better', '#2370cd', 'better'), ('tie', '#c2c2c2', 'tie'), ('worse', '#e0662b', 'worse')]
    fig, ax = plt.subplots(figsize=(9, 2.6))
    for i, (k, lab) in enumerate(arms):
        left = 0
        n = sm[k]['judged']
        for key, col, name in cols:
            w = 100 * sm[k][key] / n
            ax.barh(i, w - 0.4, left=left, color=col, height=0.6, label=name if i == 0 else None)
            ax.text(left + w / 2, i, f'{sm[k][key]}', ha='center', va='center', fontsize=9,
                    color='#ffffff' if key != 'tie' else INK)
            left += w
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels([a[1] for a in arms])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel('share of 90 judged pairs (%)' if POSTER else
                  'share of judged answer pairs (%); 30 subparts × 3 solver seeds = 90 pairs per arm')
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(False)
    ax.legend(ncol=3, loc='upper left', bbox_to_anchor=(0, -0.42), fontsize=9)
    ax.set_title('Apertus with vs. without context, judged pairwise by GLM (blind to arm, order swapped)')
    save(fig, '13_sheet_judged')


if __name__ == '__main__':
    base, igen, rag = load('dataset_base'), load('dataset_igen'), load('dataset_rag')
    fig_ac_baselines(base)
    fig_igen(igen)
    fig_igen_per_exam(igen)
    fig_repeat_stability(base)
    fig_truncation_fix(base)
    fig_rag(rag)
    fig_runtime(base)
    fig_gemma_failures()
    fig_ac_categories()
    fig_subpart(rag)
    fig_igen_examples()
    fig_retrieval_effect(rag)
    fig_sheet_judged()
