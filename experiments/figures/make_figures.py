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
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f'{name}.png', dpi=200, bbox_inches='tight')
    fig.savefig(OUT / f'{name}.svg', bbox_inches='tight')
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
    models = ['kimi', 'glm', 'gemma', 'apertus']
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    grouped_bars(ax, means, models, ['noimg', 'imggen', 'chem'],
                 ['No drawing tool', 'Generic drawing tool\n(matplotlib)', 'Chemistry drawing tool\n(ocdraw)'])
    style(ax)
    ax.set_title('Image-generation exams (9 exams, 2 repeats): drawing tools add ~40 points')
    ax.legend(ncol=4, loc='upper left', bbox_to_anchor=(0, -0.2), fontsize=9)
    save(fig, '2_igen_tools')
    return means


def fig_igen_heatmap(igen):
    variants = [('noimg', 'none'), ('imggen', 'generic'), ('chem', 'chem')]
    models = ['kimi', 'glm', 'gemma', 'apertus']
    acc = collections.defaultdict(list)
    for r in igen:
        m = re.match(r'igen_r\d_(noimg|imggen|chem)$', r['batch'])
        if m and r['model'] in models:
            acc[r['exam'], r['model'], m[1]].append(r['score'])
    exams = sorted({r['exam'] for r in igen})
    cols = [(m, v) for m in models for v, _ in variants]
    grid = [[st.mean(acc[e, m, v]) if acc[e, m, v] else float('nan') for m, v in cols] for e in exams]
    cmap = LinearSegmentedColormap.from_list('blue', BLUE_RAMP)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=100, aspect='auto')
    for i, row in enumerate(grid):
        for j, val in enumerate(row):
            ax.text(j, i, f'{val:.0f}', ha='center', va='center', fontsize=7.5, color='#ffffff' if val > 55 else INK)
    ax.set_yticks(range(len(exams)))
    ax.set_yticklabels([re.sub(r'^image_gen_(\d+)_', r'\1 ', e).replace('_', ' ') for e in exams])
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([dict(variants)[v] for _, v in cols], fontsize=8)
    for k, m in enumerate(models):
        ax.text(3 * k + 1, -0.9, NAME[m], ha='center', va='bottom', fontsize=9, color=INK, weight='bold')
        if k:
            ax.axvline(3 * k - 0.5, color=SURFACE, linewidth=3)
    ax.set_xlabel('drawing tool')
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title('Score per image-generation exam (%, mean of 2 repeats)', pad=34)
    save(fig, '3_igen_heatmap')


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
    fig, ax = plt.subplots(figsize=(10, 4.4))
    xs = [0, 1.2, 2.2, 3.2, 4.2, 5.2, 6.2, 7.8, 9.0]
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
    ax.text(8.4, 104, NAME['gemma'], ha='center', fontsize=9.5, color=INK, weight='bold')
    style(ax, ylim=(0, 110))
    ax.set_title('One call per subpart lifts the weaker models (same 11 AC exams); retrieval adds little', pad=14)
    ax.text(0, -0.42, 'light column = whole problem per call · dot = one repeat · Gemma per subpart: 1 repeat, '
            'concurrency-capped run', transform=ax.transAxes, fontsize=8, color=INK2)
    save(fig, '10_subpart_solving')


if __name__ == '__main__':
    base, igen, rag = load('dataset_base'), load('dataset_igen'), load('dataset_rag')
    fig_ac_baselines(base)
    fig_igen(igen)
    fig_igen_heatmap(igen)
    fig_repeat_stability(base)
    fig_truncation_fix(base)
    fig_rag(rag)
    fig_runtime(base)
    fig_gemma_failures()
    fig_ac_categories()
    fig_subpart(rag)
