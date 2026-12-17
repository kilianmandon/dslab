"""Figures of the iPad backup deck in the poster's style -> img/*.png, and numbers -> data/numbers.json.
    llm-exam-solving/.venv/bin/python experiments/ipad_deck/figs.py <scan.pkl from stats.py> <poster font folder>"""
import collections, csv, json, pickle, re, statistics as st, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / 'llm-exam-solving')]
import rag_stats as RS
from garble import garbled
D = pickle.load(open(sys.argv[1], 'rb'))
for f in Path(sys.argv[2]).glob('*.otf'): fm.fontManager.addfont(str(f))
IMG = HERE / 'img'; IMG.mkdir(exist_ok=True)
INK, BODY, MUTED, RULE, LILAC, PLUM, ROSE, AMBER, GREY = '#21182B', '#302936', '#574E62', '#DBD3E1', '#BAA0CD', '#67129A', '#D20C52', '#E58A00', '#E4DFE8'
plt.rcParams.update({'font.family': 'Source Sans 3', 'font.size': 13, 'text.color': INK, 'axes.edgecolor': MUTED, 'axes.labelcolor': BODY,
                     'xtick.color': MUTED, 'ytick.color': INK, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'axes.grid': True, 'grid.color': RULE, 'grid.linewidth': .8, 'axes.axisbelow': True, 'xtick.major.size': 0, 'ytick.major.size': 0,
                     'axes.titleweight': 'bold', 'axes.titlesize': 14, 'axes.titlelocation': 'left', 'axes.titlecolor': INK})
M = ['kimi', 'glm', 'gptoss', 'gemma', 'apertus']
NAME = dict(kimi='Kimi\nK3.1 Pro', glm='GLM\n5.3 Flash', gptoss='gpt-oss\n120B', gemma='Gemma 4\n31B', apertus='Apertus 1.5\n70B')
SHORT = dict(kimi='Kimi', glm='GLM', gptoss='gpt-oss', gemma='Gemma', apertus='Apertus')
AC = [('superbasic', 'Whole exam', LILAC), ('basic', 'One problem at a time', PLUM), ('images', '+ page images', ROSE), ('coding', '+ Python tool', AMBER)]
IG = [('noimg', 'No tool', LILAC), ('imggen', 'Matplotlib + RDKit', PLUM), ('chem', 'ocdraw', ROSE)]
N = {}


def save(fig, name):
    fig.savefig(IMG / f'{name}.png', dpi=220, facecolor='white'); plt.close(fig); print(name)


def sel(ds, v, m=None):
    return [r for r in D[ds] if re.fullmatch(rf'(base|igen)_r\d_{v}', r['batch']) and (m is None or r['model'] == m)]


def summary(ds, v, m):
    rr = [r for r in sel(ds, v, m) if r['score'] is not None]
    if not rr: return None
    reps, ex = collections.defaultdict(list), collections.defaultdict(list)
    for r in rr: reps[r['batch']].append(r['score']); ex[r['exam']].append(r['score'])
    runs = [st.mean(reps[k]) for k in sorted(reps)]
    e = [st.mean(x) for x in ex.values()]
    return dict(mean=st.mean(runs), runs=runs, sd_runs=st.stdev(runs), sd_exams=st.stdev(e), exams={k: st.mean(x) for k, x in ex.items()}, n=len(rr))


def hgrid(ax): ax.grid(axis='y', visible=False)


def score_bars(ds, models, conds, name, h=.2):
    fig, ax = plt.subplots(figsize=(9.1, 5.0))
    k = len(conds)
    for i, m in enumerate(models):
        for j, (v, lab, c) in enumerate(conds):
            s = summary(ds, v, m); y = i + (j - (k - 1) / 2) * h * 1.12
            if not s:
                ax.text(1, y, 'not run (no vision)', va='center', fontsize=11, color=MUTED); continue
            N[f'{ds}/{v}/{m}'] = {a: b for a, b in s.items() if a != 'exams'}
            ax.barh(y, s['mean'], h, color=c, label=lab if i == 0 else None)
            ax.scatter(s['runs'], [y] * len(s['runs']), s=13, color=INK, zorder=3, linewidths=0)
            ax.text(max(s['runs']) + 1.5, y, f"{s['mean']:.1f} ± {s['sd_runs']:.1f}", va='center', fontsize=11.5, color=INK)
    ax.set_yticks(range(len(models)), [NAME[m] for m in models]); ax.invert_yaxis()
    ax.set_xlim(0, 112); ax.set_xticks(range(0, 101, 25)); ax.set_xlabel('Mean exam score (%)'); hgrid(ax)
    ax.legend(ncol=k, loc='lower left', bbox_to_anchor=(-.02, 1.0), handlelength=1, handleheight=1, columnspacing=1.3, handletextpad=.5)
    fig.subplots_adjust(left=.13, right=.985, top=.92, bottom=.115); save(fig, name)


def exam_spread():
    fig, ax = plt.subplots(figsize=(9.1, 4.8)); import random; rnd = random.Random(1)
    for i, m in enumerate(M):
        for j, (v, lab, c) in enumerate(AC[:2]):
            s = summary('dataset_base', v, m); y = i + (j - .5) * .38; x = list(s['exams'].values())
            ax.plot([s['mean'] - s['sd_exams'], s['mean'] + s['sd_exams']], [y, y], color=c, lw=7, alpha=.3, solid_capstyle='butt', zorder=1)
            ax.scatter(x, [y + rnd.uniform(-.09, .09) for _ in x], s=26, color=c, edgecolor='white', lw=.6, zorder=2, label=lab if i == 0 else None)
            ax.plot([s['mean']] * 2, [y - .17, y + .17], color=INK, lw=2.2, zorder=3)
            ax.text(103, y, f"SD {s['sd_exams']:.0f}", va='center', fontsize=12, color=MUTED)
    ax.set_yticks(range(5), [NAME[m] for m in M]); ax.invert_yaxis(); ax.set_xlim(-2, 110); ax.set_xticks(range(0, 101, 25)); hgrid(ax)
    ax.set_xlabel('Exam score (%), mean of 3 runs'); ax.legend(ncol=2, loc='lower left', bbox_to_anchor=(-.02, .985), handletextpad=.2)
    fig.subplots_adjust(left=.13, right=.985, top=.91, bottom=.12); save(fig, 'a_spread')


def q(x, p): x = sorted(x); return x[round(p * (len(x) - 1))]


def two_bars(get, models, conds, xlabel, name, h=.3):
    fig, ax = plt.subplots(figsize=(9.1, 4.6)); k = len(conds)
    for i, m in enumerate(models):
        for j, (v, lab, c) in enumerate(conds):
            runs = get(m, v); y = i + (j - (k - 1) / 2) * h * 1.1; mean = st.mean(runs); N[f'{name}/{v}/{m}'] = runs
            ax.barh(y, mean, h, color=c, label=lab if i == 0 else None); ax.scatter(runs, [y] * len(runs), s=14, color=INK, zorder=3, linewidths=0)
            ax.text(max(runs) + 1.5, y, f'{mean:.1f} ± {st.stdev(runs):.1f}', va='center', fontsize=12)
    ax.set_yticks(range(len(models)), [NAME[m] for m in models]); ax.invert_yaxis(); ax.set_xlim(0, 114); ax.set_xticks(range(0, 101, 25)); ax.set_xlabel(xlabel); hgrid(ax)
    ax.legend(ncol=k, loc='lower left', bbox_to_anchor=(-.02, 1), handlelength=1, handleheight=1); fig.subplots_adjust(left=.13, right=.985, top=.91, bottom=.125); save(fig, name)


def tagged(ds, rep, tag):
    P = ROOT / 'experiments/reports' / rep; keep = {(x['exam_id'], x['task_id']) for c in json.load(open(P / 'task_categories.json'))['categories'] if c['category_id'] == 'tag:' + tag for x in c['members']}
    S = {s['sample_id']: s for s in map(json.loads, open(ROOT / 'llm-exam-solving' / ds / 'samples.jsonl'))}; T = collections.defaultdict(list)
    for r in csv.DictReader(open(P / 'task_scores.csv')):
        s = S.get(r['sample_id'])
        if s and (r['exam_id'], r['task_id']) in keep and r['awarded_points'] != '':
            m = next(k for k, x in zip(M, ('Kimi', 'GLM', 'gpt-oss', 'gemma', 'Apertus')) if x in s['model']); T[m, s['batch'][8:], s['batch'][:7]].append(100 * float(r['awarded_points']) / float(r['max_points']))
    print(tag, len(keep), {k: len(v) for k, v in T.items()}); return lambda m, v: [st.mean(T[k]) for k in sorted(T) if k[:2] == (m, v)]


def runtime():
    fig, axes = plt.subplots(1, 3, figsize=(9.1, 4.3), sharey=True)
    for i, m in enumerate(M):
        rr = sel('dataset_base', 'basic', m)
        a = [r['minutes'] for r in rr]
        b = [c['out'] / c['sec'] for r in rr for c in r['calls'] if c['out'] and c['sec'] and c['out'] >= 200]
        t = [sum(c['out'] or 0 for c in r['calls']) / 1000 for r in rr]
        miss = sum(c['out'] is None for r in rr for c in r['calls']) / sum(len(r['calls']) for r in rr)
        N[f'runtime/{m}'] = dict(min=q(a, .5), min_iqr=[q(a, .25), q(a, .75)], tps=q(b, .5), tokk=q(t, .5), no_usage=miss,
                                 min_whole=q([r['minutes'] for r in sel('dataset_base', 'superbasic', m)], .5))
        for ax, x, f in zip(axes, (a, b, t), ('{:.0f}', '{:.0f}', '{:.0f}k')):
            if ax is axes[0]: continue
            ax.barh(i, q(x, .5), .55, color=PLUM); ax.plot([q(x, .25), q(x, .75)], [i, i], color=INK, lw=1.6, zorder=3)
            g = '≥ ' if miss > .05 and ax is axes[2] else ''; ax.text(q(x, .75) + ax_pad[ax_i(axes, ax)], i - .03, g + f.format(q(x, .5)), va='bottom', fontsize=13, weight='bold', color=PLUM)
            ax.text(q(x, .75) + ax_pad[ax_i(axes, ax)], i + .05, f'{q(x, .25):.0f}–{q(x, .75):.0f}', va='top', fontsize=11, color=MUTED)
        for j, (v, lab, c) in enumerate(AC[:2]):
            z = [sum(k['sec'] or 0 for k in r['calls']) / 60 for r in sel('dataset_base', v, m)]; y = i + (j - .5) * .4; N[f'callmin/{v}/{m}'] = [q(z, .25), q(z, .5), q(z, .75)]
            axes[0].barh(y, q(z, .5), .36, color=c, label=lab if i == 0 else None); axes[0].plot([q(z, .25), q(z, .75)], [y, y], color=INK, lw=1.4)
            axes[0].text(q(z, .75) + 1, y, f'{q(z, .5):.0f}', va='center', fontsize=12.5, weight='bold', color=INK)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc='lower left', bbox_to_anchor=(.12, -.005), handlelength=1, handleheight=1)
    for ax, t, lim in zip(axes, ('Minutes in model calls', 'Output tokens per second', 'Output tokens per exam'), (57, 265, 92)):
        ax.set_title(t, fontsize=13); ax.set_xlim(0, lim); hgrid(ax)
    axes[0].set_yticks(range(5), [NAME[m] for m in M]); axes[0].invert_yaxis()
    axes[2].set_xticks([0, 25, 50, 75], ['0', '25k', '50k', '75k'])
    fig.subplots_adjust(left=.13, right=.985, top=.92, bottom=.15, wspace=.12); save(fig, 'a_runtime')


ax_pad = (1, 5, 1.5)
ax_i = lambda axes, ax: list(axes).index(ax)


def cutoffs():
    """Answers that were lost to the server's 300 s limit: solving calls that ended without a finish reason at ~300 s."""
    fig, ax = plt.subplots(figsize=(9.1, 4.2))
    for i, m in enumerate(M):
        for j, (v, lab, c) in enumerate(AC[:2]):
            calls = [x for r in sel('dataset_base', v, m) for x in r['calls'] if 'solving' in x['stage']]
            cut = [x for x in calls if x['fin'] is None and x['sec'] and 290 <= x['sec'] <= 310]
            p = 100 * len(cut) / len(calls); N[f'cut/{v}/{m}'] = [len(cut), len(calls)]; y = i + (j - .5) * .36
            ax.barh(y, p, .32, color=c, label=lab if i == 0 else None); ax.text(p + 1.2, y, f'{p:.0f}%  ({len(cut)} of {len(calls)} calls)', va='center', fontsize=12)
    ax.set_yticks(range(5), [NAME[m] for m in M]); ax.invert_yaxis(); ax.set_xlim(0, 118); ax.set_xticks(range(0, 101, 25)); hgrid(ax)
    ax.set_xlabel('Solving calls cut off by the server after 300 s (%)'); ax.legend(ncol=2, loc='lower left', bbox_to_anchor=(-.02, 1), handlelength=1, handleheight=1)
    fig.subplots_adjust(left=.13, right=.985, top=.9, bottom=.14); save(fig, 'a_cutoffs')


def garble():
    """Share of calls whose text is degenerate (garble.py), all models."""
    cnt = collections.defaultdict(lambda: [0, 0])
    for ds in ('dataset_base', 'dataset_igen'):
        for l in open(ROOT / 'llm-exam-solving' / ds / 'samples.jsonl'):
            s = json.loads(l); v = re.sub(r'^(base|igen)_r\d_', '', s['batch']); m = next(k for k, x in zip(M, ('Kimi', 'GLM', 'gpt-oss', 'gemma', 'Apertus')) if x in s['model'])
            for e in map(json.loads, open(ROOT / 'llm-exam-solving' / ds / s['run_log'])):
                if e['kind'] == 'llm_call':
                    o = e['model_output']; cnt[m, v][1] += 1; cnt[m, v][0] += garbled(o.get('response'), o.get('thinking')) is not None
    order = [('superbasic', 'Whole exam'), ('basic', 'One problem at a time'), ('images', '+ page images'), ('coding', '+ Python tool'),
             ('noimg', 'No tool'), ('imggen', 'Matplotlib + RDKit'), ('chem', 'ocdraw')]
    others = [sum(cnt[m, v][k] for m in M if m != 'gemma' for v, _ in order) for k in (0, 1)]
    N['garble'] = {v: cnt['gemma', v] for v, _ in order} | {'others': others}
    fig, ax = plt.subplots(figsize=(9.1, 4.1)); ys = [0, 1, 2, 3, 4.6, 5.6, 6.6]
    for y, (v, lab) in zip(ys, order):
        a, b = cnt['gemma', v]; p = 100 * a / b; tool = v in ('coding', 'imggen', 'chem')
        ax.barh(y, p, .66, color=ROSE if tool else LILAC); ax.text(p + 1, y, f'{p:.0f}%', va='center', weight='bold', color=ROSE if tool else INK)
        ax.text(p + 8.5, y, f'{a:,} of {b:,} calls', va='center', fontsize=11.5, color=MUTED)
    ax.set_yticks(ys, [l for _, l in order]); ax.invert_yaxis(); ax.set_xlim(0, 110); ax.set_xticks(range(0, 101, 25)); hgrid(ax); ax.set_xlabel('Gemma calls with garbled text (%)')
    ax.text(109, 1, 'Practical\nexams', ha='right', va='center', color=MUTED); ax.text(109, 5.1, 'Drawing\nexams', ha='right', va='center', color=MUTED)
    ax.axhline(3.8, color=RULE, lw=1)
    fig.subplots_adjust(left=.215, right=.985, top=.98, bottom=.14); save(fig, 'a_garble')


def tool_outcomes(ds, conds, models, name, figsize):
    rows = []
    for v, vl in conds:
        for m in models:
            rr = sel(ds, v, m); tasks = sum(r['ntasks'] for r in rr); tl = [t for r in rr for t in r['tools'].values()]
            first = sum(t[0][0] == 'ok' for t in tl); later = sum(t[0][0] != 'ok' and any(x[0] == 'ok' for x in t) for t in tl)
            calls = sum(map(len, tl)); ok = sum(x[0] == 'ok' for t in tl for x in t)
            d = dict(tasks=tasks, used=len(tl), first=first, later=later, never=len(tl) - first - later, calls=calls, ok=ok,
                     empty=sum(x[0] == 'empty' for t in tl for x in t), error=sum(x[0] == 'error' for t in tl for x in t))
            N[f'tools/{v}/{m}'] = d; rows.append((v, vl, m, d))
    fig, ax = plt.subplots(figsize=figsize); ys, y, last = [], 0, None
    for v, vl, m, d in rows:
        if last and v != last: y += .7
        if len(conds) > 1 and v != last: ax.text(-1, y - .72, vl, weight='bold', ha='left', va='center', color=INK)
        left = 0
        for key, c, tc in (('first', PLUM, 'white'), ('later', LILAC, INK), ('never', ROSE, 'white')):
            w = 100 * d[key] / d['tasks']
            ax.barh(y, w, .64, left=left, color=c, edgecolor='white', lw=1)
            if w > 4: ax.text(left + w / 2, y, f'{w:.0f}', ha='center', va='center', color=tc, fontsize=12.5, weight='bold')
            left += w
        ax.barh(y, 100 - left, .64, left=left, color=GREY, edgecolor='white', lw=1)
        if 100 - left > 4: ax.text(left + (100 - left) / 2, y, f'{100 - left:.0f}', ha='center', va='center', fontsize=12, color=MUTED)
        ax.text(104, y, f"{d['calls'] / max(1, d['used']):.1f}", va='center', ha='left'); ax.text(117, y, f"{100 * d['ok'] / d['calls']:.0f}%", va='center', ha='left')
        ys.append(y); y += 1 if len(conds) == 1 else .9; last = v
    top = -.75 if len(conds) == 1 else -1.35
    ax.text(103, top, 'calls per\nproblem', fontsize=11, color=MUTED, va='bottom'); ax.text(116, top, 'calls\nthat ran', fontsize=11, color=MUTED, va='bottom')
    ax.set_yticks(ys, [SHORT[r[2]] for r in rows]); ax.set_ylim(y - .35, top); ax.set_xlim(0, 127); ax.set_xticks(range(0, 101, 25)); hgrid(ax)
    ax.spines['bottom'].set_bounds(0, 100); ax.set_xlabel('Share of problems (%)', x=.39)
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (PLUM, LILAC, ROSE, GREY)]
    fig.legend(h, ['Worked first time', 'Worked after a retry', 'Never worked', 'Tool not used'], ncol=4, loc='upper left', bbox_to_anchor=(.09, 1), handlelength=1, handleheight=1, columnspacing=1.2, handletextpad=.5)
    fig.subplots_adjust(left=.1, right=.99, top=.76 if len(conds) == 1 else .81, bottom=.15 if len(conds) == 1 else .115); save(fig, name)


def skills():
    P = ROOT / 'experiments/reports/final-baselines-ac'; tags = collections.defaultdict(dict)
    for r in csv.DictReader(open(P / 'summary.csv')):
        s = json.loads(r['solver_settings'])
        if r['category_id'].startswith('tag:') and s.get('use_task_splitting') and not s.get('use_images') and not s.get('use_coding') and r['mean_score_fraction']:
            m = next((k for k, x in zip(M, ('Kimi', 'GLM', 'gpt-oss', 'gemma', 'Apertus')) if x in r['solver_model']), None)
            if m: tags[r['category_id']][m] = 100 * float(r['mean_score_fraction'])
    cnt = {c['category_id']: len(c['members']) for c in json.load(open(P / 'task_categories.json'))['categories']}
    keep = sorted([t for t in tags if cnt.get(t, 0) >= 15 and len(tags[t]) == 5], key=lambda t: -st.mean(tags[t].values()))
    N['skills'] = {t: tags[t] | {'n': cnt[t]} for t in keep}
    fig, axes = plt.subplots(1, 5, figsize=(9.1, 4.9), sharey=True)
    for ax, m in zip(axes, M):
        x = [tags[t][m] for t in keep]; avg = summary('dataset_base', 'basic', m)['mean']
        ax.axvline(avg, color=MUTED, lw=1.2, ls=(0, (3, 2))); ax.hlines(range(len(keep)), [min(avg, a) for a in x], [max(avg, a) for a in x], color=LILAC, lw=3)
        ax.scatter(x, range(len(keep)), s=48, color=PLUM, zorder=3)
        for i, a in enumerate(x): ax.text(a + (9 if a >= avg else -9), i, f'{a:.0f}', ha='left' if a >= avg else 'right', va='center', fontsize=10.5)
        ax.set_title(SHORT[m]); ax.set_xlim(-8, 132); ax.set_xticks([0, 50, 100]); hgrid(ax)
    axes[0].set_yticks(range(len(keep)), [f"{t[4:].replace('requires_', '').replace('_', ' ')} ({cnt[t]})" for t in keep]); axes[0].invert_yaxis()
    axes[2].set_xlabel('Score on subparts that need the skill (%)'); fig.subplots_adjust(left=.265, right=.985, top=.92, bottom=.12, wspace=.1); save(fig, 'a_skills')


EX = [('01', 'Structures from names'), ('02', 'Isomers, functional groups'), ('03', 'Stereochemistry'), ('04', 'Symmetry, topicity'), ('05', 'Open-chain conformations'),
      ('06', 'Ring conformations'), ('07', 'Resonance, aromaticity'), ('08', 'MO diagrams'), ('09', 'Thermochemistry, kinetics')]


def dataset():
    cat = json.load(open(ROOT / 'llm-exam-solving/exams/allg_chem_1_oc_image_gen/catalog.json'))
    base = ROOT / 'rubric-generation/out/rubrics_visual/allg_chem_1_oc_image_gen'; rows = []
    for k, lab in EX:
        d = json.load(open(next(base.glob(f'image_gen_{k}_*/draft_visual.json')))); t = d['tasks']
        dr = sum(bool(x['tags'].get('requires_image_output')) for x in t); rows.append((lab, sum(c['exam'][10:12] == k for c in cat), len(t), dr))
    N['dataset'] = rows; print(rows, [sum(r[i] for r in rows) for i in (1, 2, 3)])
    fig, ax = plt.subplots(figsize=(9.1, 4.4))
    for i, (lab, nq, n, dr) in enumerate(rows):
        ax.barh(i, dr, .64, color=PLUM, edgecolor='white', label='Needs a drawing' if i == 0 else None); ax.barh(i, n - dr, .64, left=dr, color=LILAC, edgecolor='white', label='Text answer only' if i == 0 else None)
        ax.text(dr / 2, i, dr, ha='center', va='center', color='white', weight='bold')
        if n - dr > 1: ax.text(dr + (n - dr) / 2, i, n - dr, ha='center', va='center')
        ax.text(n + .8, i, f'{nq} questions', va='center', color=MUTED, fontsize=12)
    ax.set_yticks(range(9), [r[0] for r in rows]); ax.invert_yaxis(); ax.set_xlim(0, max(r[2] for r in rows) + 15); hgrid(ax); ax.set_xlabel('Graded subparts')
    ax.legend(ncol=2, loc='lower left', bbox_to_anchor=(-.02, 1), handlelength=1, handleheight=1)
    fig.subplots_adjust(left=.265, right=.985, top=.91, bottom=.13); save(fig, 'b_dataset')


def by_type():
    ms = ['kimi', 'glm', 'gemma', 'apertus']; S = {(m, v): summary('dataset_igen', v, m)['exams'] for m in ms for v, *_ in IG}
    key = lambda k: next(e for e in S['kimi', 'chem'] if e[10:12] == k)
    order = sorted(EX, key=lambda e: st.mean(S[m, 'noimg'][key(e[0])] for m in ('kimi', 'glm')))
    fig, axes = plt.subplots(1, 4, figsize=(9.1, 5.0), sharey=True)
    for ax, m in zip(axes, ms):
        for i, (k, lab) in enumerate(order):
            x = [S[m, v][key(k)] for v, *_ in IG]; ax.plot([min(x), max(x)], [i, i], color=RULE, lw=4, zorder=1, solid_capstyle='round')
            for (v, l, c), a, mk, dy in zip(IG, x, 'osD', (0, -.1, .1)): ax.scatter(a, i + dy, s=52, color=c, marker=mk, edgecolor='white', lw=.8, zorder=3, label=l if i == 0 else None)
            N[f'type/{m}/{lab}'] = x
        ax.set_title(SHORT[m]); ax.set_xlim(-6, 106); ax.set_xticks([0, 50, 100]); hgrid(ax)
    axes[0].set_yticks(range(9), [l for _, l in order]); axes[0].invert_yaxis(); fig.supxlabel('Exam score (%), mean of 2 runs', fontsize=13, color=BODY, x=.63, y=.012)
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, ncol=3, loc='upper left', bbox_to_anchor=(.25, 1), handletextpad=.2)
    fig.subplots_adjust(left=.265, right=.985, top=.865, bottom=.115, wspace=.1); save(fig, 'b_types')


RAG = [('bm25', 'Past exams · BM25', PLUM), ('qwen', 'Past exams · Qwen', PLUM), ('hybrid', 'Past exams · hybrid', PLUM), ('sheetbm25', 'Cheat sheet · BM25', ROSE), ('sheetqwen', 'Cheat sheet · Qwen', ROSE)]


def rag_results():
    S = {}
    for r in D['dataset_rag']:
        m = re.fullmatch(r'rags_(r\d)_sp_(\w+?)_apertus', r['batch'])
        if m and r['score'] is not None: S[m[2], m[1], r['exam']] = r['score']
        m = re.fullmatch(r'ragn_(r[12])_norag_apertus', r['batch'])
        if m and r['score'] is not None: S['whole', m[1], r['exam']] = r['score']
    exams = sorted({k[2] for k in S}); arms = [('whole', 'Per problem', LILAC), ('norag', 'Per subpart', LILAC)] + RAG
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.1, 4.5), sharey=True, gridspec_kw=dict(width_ratios=[1.15, 1]))
    for i, (k, lab, c) in enumerate(arms):
        y = i + .35 * (i > 1) + .35 * (i > 4); runs = [st.mean(S[k, r, e] for e in exams) for r in ('r1', 'r2')]; mean = st.mean(runs)
        ex = [st.mean(S[k, r, e] for r in ('r1', 'r2')) for e in exams]
        a.barh(y, mean, .66, color=c); a.scatter(runs, [y, y], s=15, color=INK, zorder=3); a.text(max(runs) + 2, y, f'{mean:.1f} ± {st.stdev(runs):.1f}', va='center', fontsize=12)
        N[f'rag/{k}'] = dict(mean=mean, runs=runs, sd_runs=st.stdev(runs), sd_exams=st.stdev(ex))
        if k not in ('whole', 'norag'):
            d = [st.mean(S[k, r, e] - S['norag', r, e] for r in ('r1', 'r2')) for e in exams]; lo, hi = RS.ci(d)
            b.plot([lo, hi], [y, y], color=c, lw=3, solid_capstyle='round'); b.scatter(st.mean(d), y, s=70, color=c, edgecolor='white', zorder=3)
            b.text(12.6, y, f'{st.mean(d):+.1f}'.replace('-', '−'), va='center', ha='right', weight='bold', color=c); N[f'rag/{k}'].update(diff=st.mean(d), ci=[lo, hi])
    a.set_yticks([i + .35 * (i > 1) + .35 * (i > 4) for i in range(7)], [x[1] for x in arms]); a.invert_yaxis(); a.set_xlim(0, 75); a.set_xlabel('Mean exam score (%)'); hgrid(a); hgrid(b)
    b.axvline(0, color=MUTED, lw=1.2); b.set_xlim(-8, 13); b.set_xticks([-5, 0, 5, 10]); b.set_xlabel('Change against per subpart, no retrieval'); a.set_title('Score'); b.set_title('Effect with 95% interval')
    b.spines['left'].set_visible(False); fig.subplots_adjust(left=.205, right=.985, top=.92, bottom=.125, wspace=.06); save(fig, 'c_results')


def rag_judged():
    J = json.load(open(HERE / 'data/glm_relevance_judgments.json')); fig, ax = plt.subplots(figsize=(9.1, 2.75))
    for i, (k, lab) in enumerate([('bm25', 'Past exams · BM25'), ('qwen', 'Past exams · Qwen'), ('sheetbm25', 'Cheat sheet · BM25'), ('sheetqwen', 'Cheat sheet · Qwen')]):
        left = 0; d = J['labels'][k]
        for key, c, tc in (('helpful', PLUM, 'white'), ('related', LILAC, INK), ('irrelevant', ROSE, 'white'), ('misleading', INK, 'white'), ('nothing', GREY, MUTED)):
            n = d[key]
            if not n: continue
            ax.barh(i, n, .68, left=left, color=c, edgecolor='white', label=None); ax.text(left + n / 2, i, n, ha='center', va='center', color=tc, weight='bold', fontsize=12.5 if n > 1 else 10); left += n
    ax.set_yticks(range(4), ['Past exams · BM25', 'Past exams · Qwen', 'Cheat sheet · BM25', 'Cheat sheet · Qwen']); ax.invert_yaxis(); ax.set_xlim(0, 50.2); ax.grid(False); ax.set_xticks([]); ax.spines['bottom'].set_visible(False); ax.spines['left'].set_visible(False)
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (PLUM, LILAC, ROSE, INK, GREY)]
    fig.legend(h, ['Helpful', 'Only related', 'Irrelevant', 'Misleading', 'Nothing retrieved'], ncol=5, loc='upper left', bbox_to_anchor=(.195, 1), handlelength=1, handleheight=1, columnspacing=1.1, handletextpad=.5)
    fig.subplots_adjust(left=.205, right=.99, top=.86, bottom=.02); save(fig, 'c_judged')


def rag_groups():
    R = RS.rows(); G = [('same', 'Same old subpart'), ('sibling', 'Same old problem,\ndifferent subpart'), ('other', 'Different old problem'), ('nothing', 'Qwen found nothing\nabove its threshold')]
    for name, cols in (('c_groups', [('bm25', 'BM25', LILAC), ('qwen', 'Qwen', PLUM)]), ('c_hybrid', [('bm25', 'BM25', LILAC), ('qwen', 'Qwen', PLUM), ('hybrid', 'Hybrid', ROSE)])):
        fig, ax = plt.subplots(figsize=(9.1, 3.5 if name == 'c_groups' else 4.0)); k = len(cols)
        for i, (g, lab) in enumerate(G):
            v = [r for r in R if r['group'] == g and None not in [r[c[0]] for c in cols]]
            for j, (c, l, col) in enumerate(cols):
                d = [r[c] - r['norag'] for r in v]; lo, hi = RS.ci(d); y = i + (j - (k - 1) / 2) * .26; N[f'{name}/{g}/{c}'] = dict(n=len(v), mean=st.mean(d), ci=[lo, hi])
                ax.plot([lo, hi], [y, y], color=col, lw=3, solid_capstyle='round'); ax.scatter(st.mean(d), y, s=75, color=col, edgecolor='white', zorder=3, label=l if i == 0 else None)
                ax.text(31.5, y, f'{st.mean(d):+.1f}'.replace('-', '−'), va='center', ha='right', weight='bold', color=col if col != LILAC else MUTED)
            if i: ax.axhline(i - .5, color=RULE, lw=.8)
        ax.set_yticks(range(4), [f"{l}\n({N[f'{name}/{g}/bm25']['n']} subparts)" for g, l in G], fontsize=12); ax.invert_yaxis(); ax.axvline(0, color=MUTED, lw=1.2); ax.set_xlim(-23, 32); ax.set_xticks(range(-20, 21, 10)); hgrid(ax)
        ax.set_xlabel('Change in subpart score against no retrieval (points of 100)'); ax.legend(ncol=3, loc='lower left', bbox_to_anchor=(-.02, .985), handletextpad=.2)
        fig.subplots_adjust(left=.22, right=.985, top=.9, bottom=.17); save(fig, name)


def pairwise():
    s = json.load(open(ROOT / 'llm-exam-solving/out/cheatsheet_mining/design/design-v1/effect_t05b/summary.json')); fig, ax = plt.subplots(figsize=(9.1, 2.3))
    for i, k in enumerate(('sheet', 'oracle')):
        left = 0
        for key, c, tc in (('better', PLUM, 'white'), ('tie', GREY, INK), ('worse', ROSE, 'white')):
            n = s[k][key]; ax.barh(i, n, .66, left=left, color=c, edgecolor='white'); ax.text(left + n / 2, i, n, ha='center', va='center', color=tc, weight='bold', fontsize=14); left += n
    ax.set_yticks([0, 1], ['Cheat-sheet entry', 'Hint written from the\nmaster answer']); ax.invert_yaxis(); ax.grid(False); ax.set_xticks([]); ax.set_xlim(0, 90.3); ax.spines[['bottom', 'left']].set_visible(False)
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (PLUM, GREY, ROSE)]; fig.legend(h, ['Better with it', 'Tie', 'Worse with it'], ncol=3, loc='upper left', bbox_to_anchor=(.2, 1), handlelength=1, handleheight=1)
    fig.subplots_adjust(left=.21, right=.99, top=.84, bottom=.02); save(fig, 'c_pairwise')


if __name__ == '__main__':
    two_bars(tagged('dataset_base', 'final-baselines-ac', 'requires_image_input'), ['kimi', 'glm', 'gemma', 'apertus'], [('basic', 'Text only', PLUM), ('images', 'Text + page images', ROSE)], 'Mean score on subparts that need a figure (%)', 'a_imginput')
    two_bars(tagged('dataset_igen', 'final-baselines-igen', 'requires_image_output'), ['kimi', 'glm', 'gemma', 'apertus'], IG, 'Mean score on subparts that need a drawing (%)', 'b_drawonly', .25)
    score_bars('dataset_base', M, AC, 'a_scores', .19); exam_spread(); runtime(); cutoffs(); garble(); skills()
    tool_outcomes('dataset_base', [('coding', '')], M, 'a_tools', (9.1, 3.9))
    score_bars('dataset_igen', ['kimi', 'glm', 'gemma', 'apertus'], IG, 'b_scores', .24)
    tool_outcomes('dataset_igen', [('imggen', 'Matplotlib + RDKit'), ('chem', 'ocdraw')], ['kimi', 'glm', 'gemma', 'apertus'], 'b_tools', (9.1, 5.0))
    dataset(); by_type(); rag_results(); rag_judged(); rag_groups(); pairwise()
    json.dump(N, open(HERE / 'data/numbers.json', 'w'), indent=1)
