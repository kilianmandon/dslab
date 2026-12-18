#!/usr/bin/env python3
"""Outcome of the tool calls per problem, from the solver logs -> report/tool_outcomes.json (read by make_figures.py).

Every problem with at least one tool call is counted in exactly one group.
Python (practical chemistry), by printed output:
  first    the first call gave output
  silent   the first call ran but printed nothing, a later call gave output
  crashed  the first call failed (error or timeout), a later call gave output
  never    no call gave output
Drawing tools, by images (an image counts even if the code crashed after saving it):
  first    the first call returned an image
  later    a later call did
  never    no call did
"""
import collections
import json
import re
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments/ipad_deck'))
import stats
MODELS = ('kimi', 'glm', 'gptoss', 'gemma', 'apertus')


def image_calls(ds):
    """(variant, model) -> one list per problem: did each call, in order, return an image?"""
    out = collections.defaultdict(list)
    folder = ROOT / 'llm-exam-solving' / ds
    for s in map(json.loads, open(folder / 'samples.jsonl')):
        problems = collections.defaultdict(list)
        for e in map(json.loads, open(folder / s['run_log'])):
            if e['kind'] == 'tool_call':
                o = e['tool_output']
                image = isinstance(o, list) and any(isinstance(p, dict) and 'image' in str(p.get('type')) for p in o)
                problems[stats.base_stage(e['stage_name'])].append((e['ts'], image))
        out[s['batch'].split('_')[-1], stats.mk(s['model'])] += [[i for _, i in sorted(p)] for p in problems.values()]
    return out


out = {}
rows = stats.scan('dataset_base')
for m in MODELS:
    rr = [r for r in rows if r['model'] == m and re.fullmatch(r'base_r\d_coding', r['batch'])]
    problems = [[c[0] for c in t] for r in rr for t in r['tools'].values()]
    c = collections.Counter('never' if 'ok' not in p else {'ok': 'first', 'empty': 'silent', 'error': 'crashed'}[p[0]] for p in problems)
    calls = collections.Counter(x for p in problems for x in p)
    out[f'coding/{m}'] = dict(tasks=sum(r['ntasks'] for r in rr), used=len(problems), **{k: c[k] for k in ('first', 'silent', 'crashed', 'never')},
                              calls=sum(calls.values()), good=calls['ok'] + calls['empty'])   # good: did not crash
rows, images = stats.scan('dataset_igen'), image_calls('dataset_igen')
for v in ('imggen', 'chem'):
    for m in MODELS:
        rr = [r for r in rows if r['model'] == m and re.fullmatch(rf'igen_r\d_{v}', r['batch'])]
        if not rr:
            continue
        problems = images[v, m]
        c = collections.Counter('first' if p[0] else 'later' if any(p) else 'never' for p in problems)
        out[f'{v}/{m}'] = dict(tasks=sum(r['ntasks'] for r in rr), used=len(problems), **{k: c[k] for k in ('first', 'later', 'never')},
                               calls=sum(map(len, problems)), good=sum(map(sum, problems)))     # good: returned an image
Path(__file__).with_name('tool_outcomes.json').write_text(json.dumps(out, indent=1))
for k, d in out.items():
    assert sum(d.get(x, 0) for x in ('first', 'silent', 'crashed', 'later', 'never')) == d['used']
    print(k, d)
