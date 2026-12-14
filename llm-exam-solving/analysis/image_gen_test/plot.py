"""Charts for the out/image_gen_test_* runs. Run build_data.py first."""
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
RUN_ORDER = ['No image tool', 'Generic image tool', 'Chemistry image tool']
MODEL_ORDER = ['Apertus', 'Gemma', 'GLM', 'Kimi']
# Reference palette (dataviz skill), categorical slots 1-3 in fixed order: validated all-pairs.
RUN_COLOR = dict(zip(RUN_ORDER, ['#257de0', '#f47230', '#00b894']))
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.edgecolor': GRID, 'axes.labelcolor': TEXT2,
    'xtick.color': TEXT2, 'ytick.color': TEXT2, 'axes.titlecolor': TEXT, 'axes.titlesize': 11,
    'axes.titleweight': 'bold', 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True,
    'legend.frameon': False, 'figure.dpi': 150, 'savefig.bbox': 'tight',
})

crit = pd.read_csv(HERE / 'criterion_scores.csv')
tools = pd.read_csv(HERE / 'tool_calls.csv')
scored = crit.dropna(subset=['criterion']).copy()
scored['needs_drawing'] = scored['needs_drawing'].map({True: True, False: False, 'True': True, 'False': False})


def grouped_bars(ax, table, fmt='{:.0f}%', ylabel=None, ymax=100):
    """table: index = model, columns = run, values in percent."""
    n_series = len(table.columns)
    width = 0.8 / n_series
    for i, run in enumerate(table.columns):
        xs = [j + (i - (n_series - 1) / 2) * width for j in range(len(table.index))]
        bars = ax.bar(xs, table[run], width=width, color=RUN_COLOR[run], edgecolor='white', linewidth=1.5, label=run)
        for b, v in zip(bars, table[run]):
            if pd.notna(v):
                ax.text(b.get_x() + b.get_width() / 2, v + ymax * 0.01, fmt.format(v), ha='center', va='bottom',
                        fontsize=8, color=TEXT2)
    ax.set_xticks(range(len(table.index)), table.index)
    ax.set_ylim(0, ymax * 1.08)
    ax.grid(axis='x', visible=False)
    if ylabel:
        ax.set_ylabel(ylabel)


def save(fig, name):
    fig.savefig(HERE / name, facecolor='white')
    plt.close(fig)
    print('wrote', HERE / name)


# ---------------------------------------------------------------- 1. tool-call outcomes
OUTCOMES = ['Image produced', 'Ran, no image', 'Error, no image']
OUT_COLOR = dict(zip(OUTCOMES, ['#257de0', '#f2a600', '#ec4647']))   # slots 1, 4, 8 (adjacent pairs pass)
t = tools.groupby(['run', 'model', 'outcome']).size().unstack(fill_value=0).reindex(columns=OUTCOMES, fill_value=0)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
for ax, run in zip(axes, ['Generic image tool', 'Chemistry image tool']):
    sub = t.loc[run].reindex(MODEL_ORDER).fillna(0)
    total = sub.sum(axis=1)
    pct = sub.div(total, axis=0) * 100
    left = pd.Series(0.0, index=sub.index)
    for o in OUTCOMES:
        ax.barh(sub.index, pct[o], left=left, color=OUT_COLOR[o], edgecolor='white', linewidth=1.5, label=o, height=0.6)
        for m in sub.index:
            if pct.loc[m, o] >= 9:
                ax.text(left[m] + pct.loc[m, o] / 2, m, f'{pct.loc[m, o]:.0f}%', ha='center', va='center',
                        fontsize=8, color='white' if o != 'Ran, no image' else TEXT)
        left += pct[o]
    for m in sub.index:
        ax.text(101, m, f'n={int(total[m])}', va='center', fontsize=8, color=TEXT2)
    ax.set_xlim(0, 112)
    ax.invert_yaxis()
    ax.set_title(run, loc='left')
    ax.set_xlabel('Share of tool calls (%)')
    ax.grid(axis='y', visible=False)
axes[0].legend(ncol=3, loc='upper left', bbox_to_anchor=(0, -0.22))
fig.suptitle('Tool-call outcomes by model', x=0.07, ha='left', fontweight='bold', color=TEXT, y=1.02)
save(fig, '1_tool_call_outcomes.png')

# ---------------------------------------------------------------- 2. tasks lost before scoring
tocs = {}
import json
for f in (HERE.parents[1] / 'exams/allg_chem_1_oc_image_gen/tocs').glob('*_toc.json'):
    tocs[f.name.removesuffix('_toc.json')] = len(json.load(open(f)))
samples = crit.drop_duplicates('sample_id')
samples = samples.assign(n_tasks=samples['exam'].map(tocs))
lost = samples.groupby(['model', 'run'])[['n_tasks_failed', 'n_tasks']].sum()
lost = (lost['n_tasks_failed'] / lost['n_tasks'] * 100).unstack().reindex(index=MODEL_ORDER, columns=RUN_ORDER)
fig, ax = plt.subplots(figsize=(8, 3.6))
grouped_bars(ax, lost, ylabel='Tasks failed during solving (%)', ymax=max(60, lost.max().max()))
ax.set_title('Share of tasks dropped from the answer PDF (solver errors, mostly truncated output)', loc='left')
ax.legend(ncol=3, loc='upper left', bbox_to_anchor=(0, -0.1))
save(fig, '2_tasks_failed.png')

# ---------------------------------------------------------------- 3. overall score
per_sample = scored.groupby(['sample_id', 'run', 'model', 'exam'])[['awarded', 'max']].sum().reset_index()
per_sample['pct'] = per_sample['awarded'] / per_sample['max'] * 100
score = per_sample.groupby(['model', 'run'])['pct'].mean().unstack().reindex(index=MODEL_ORDER, columns=RUN_ORDER)
fig, ax = plt.subplots(figsize=(8, 3.8))
grouped_bars(ax, score, ylabel='Mean exam score (%)')
ax.set_title('Mean exam score by model and approach', loc='left')
ax.legend(ncol=3, loc='upper left', bbox_to_anchor=(0, -0.1))
n_ex = per_sample['exam'].nunique()
n_missing = crit[crit['criterion'].isna()]['sample_id'].nunique()
fig.text(0.07, -0.1, f'{len(per_sample)} scored submissions over {n_ex} exams ({n_missing} not gradable); '
         'tasks the solver failed count as 0 points.', fontsize=8, color=TEXT2)
save(fig, '3_score_by_model.png')

# ---------------------------------------------------------------- 4. drawing vs other tasks
d = scored.dropna(subset=['needs_drawing'])
agg = d.groupby(['needs_drawing', 'model', 'run'])[['awarded', 'max']].sum()
pct = (agg['awarded'] / agg['max'] * 100)
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for ax, need, title in zip(axes, [True, False], ['Tasks that require a drawing', 'Tasks without a drawing']):
    tab = pct.loc[need].unstack().reindex(index=MODEL_ORDER, columns=RUN_ORDER)
    grouped_bars(ax, tab, ylabel='Points awarded (%)' if need else None)
    pts = int(d[d['needs_drawing'] == need].drop_duplicates(['exam', 'criterion'])['max'].sum())
    ax.set_title(f'{title} ({pts} pts)', loc='left')
axes[0].legend(ncol=3, loc='upper left', bbox_to_anchor=(0, -0.1))
fig.text(0.07, -0.1, '"Requires a drawing" = rubric tag requires_image_output on the task. Points-weighted.',
         fontsize=8, color=TEXT2)
save(fig, '4_drawing_vs_other.png')

# ---------------------------------------------------------------- 5. how the grader treated drawing criteria
ABSENT = (r"\bno (\w+ ){0,3}(drawing|drawn|structure|diagram|projection|sketch|figure|image|chair|newman|fischer)"
          r"|not (drawn|shown|depicted)|(drawing|diagram|structure|projection)s? (is |are )?(missing|absent)"
          r"|missing (drawing|structure|diagram)|no matching|not found|without (a |any )?(drawing|structure|diagram)")
TEXTONLY = (r"\b(textual|in text|text[- ]only|only (as |in )?(text|words|described|a description)"
            r"|described (only|in words|verbally)|verbal|ascii|description (only|instead))")


def classify(e):
    e = str(e).lower()
    if re.search(TEXTONLY, e):
        return 'Grader notes a text-only answer'
    if re.search(ABSENT, e):
        return 'Grader notes the drawing is missing'
    return 'No such remark'


CATS = ['No such remark', 'Grader notes a text-only answer', 'Grader notes the drawing is missing']
CAT_COLOR = dict(zip(CATS, ['#cfcfcf', '#f2a600', '#ec4647']))
dr = d[d['needs_drawing'] == True].copy()
dr['cat'] = dr['explanation'].map(classify)
share = dr.groupby(['run', 'cat']).size().unstack(fill_value=0).reindex(index=RUN_ORDER, columns=CATS, fill_value=0)
share = share.div(share.sum(axis=1), axis=0) * 100
credit = dr.groupby(['run', 'cat'])[['awarded', 'max']].sum()
credit = (credit['awarded'] / credit['max'] * 100).unstack().reindex(index=RUN_ORDER, columns=CATS)

fig, axes = plt.subplots(1, 2, figsize=(12, 3.4), gridspec_kw={'width_ratios': [1.4, 1]})
ax = axes[0]
left = pd.Series(0.0, index=share.index)
for c in CATS:
    ax.barh(share.index, share[c], left=left, color=CAT_COLOR[c], edgecolor='white', linewidth=1.5, height=0.6, label=c)
    for r in share.index:
        if share.loc[r, c] >= 6:
            ax.text(left[r] + share.loc[r, c] / 2, r, f'{share.loc[r, c]:.0f}%', ha='center', va='center', fontsize=8,
                    color='white' if c == CATS[2] else TEXT)
    left += share[c]
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel('Share of drawing criteria (%)')
ax.set_title('What the grader says about drawing criteria', loc='left')
ax.grid(axis='y', visible=False)
ax.legend(ncol=3, loc='upper left', bbox_to_anchor=(-0.25, -0.2), fontsize=8)

ax = axes[1]
tab = credit.T.reindex(index=CATS)
tab.index = ['No remark', 'Text-only', 'Missing']
grouped_bars(ax, tab, ylabel='Points awarded (%)')
ax.set_title('Credit given in each case', loc='left')
ax.legend(ncol=1, loc='upper right', fontsize=8)
fig.text(0.07, -0.18, 'Keyword classification of the grader\'s per-criterion explanation (heuristic). '
         'Right: points awarded on the criteria in each remark group.', fontsize=8, color=TEXT2)
save(fig, '5_grader_on_drawings.png')

# ---------------------------------------------------------------- summary numbers for the README
with open(HERE / 'summary.md', 'w') as f:
    f.write('## Mean exam score (%)\n\n' + score.round(1).to_markdown() + '\n\n')
    f.write('## Tasks failed during solving (%)\n\n' + lost.round(1).to_markdown() + '\n\n')
    f.write('## Points awarded on drawing tasks (%)\n\n' + pct.loc[True].unstack().reindex(index=MODEL_ORDER, columns=RUN_ORDER).round(1).to_markdown() + '\n\n')
    f.write('## Points awarded on other tasks (%)\n\n' + pct.loc[False].unstack().reindex(index=MODEL_ORDER, columns=RUN_ORDER).round(1).to_markdown() + '\n\n')
    f.write('## Grader remarks on drawing criteria (% of criteria)\n\n' + share.round(1).to_markdown() + '\n\n')
    f.write('## Credit by remark (% points)\n\n' + credit.round(1).to_markdown() + '\n')
print('wrote', HERE / 'summary.md')
