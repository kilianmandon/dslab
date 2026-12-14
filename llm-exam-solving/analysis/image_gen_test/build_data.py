"""Collect per-criterion scores and tool-call outcomes for the out/image_gen_test_* runs."""
import json, glob, ast, csv
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
LES = ROOT / 'llm-exam-solving'
OUT = Path(__file__).resolve().parent
RUBRICS = ROOT / 'rubric-generation/out/rubrics/allg_chem_1_oc_image_gen'
RUNS = {'image_gen_test_wo_image_gen': 'No image tool', 'image_gen_test_default_image_gen': 'Generic image tool',
        'image_gen_test_specialized_image_gen': 'Chemistry image tool'}
MODELS = {'Apertus': 'Apertus', 'gemma': 'Gemma', 'GLM': 'GLM', 'Kimi': 'Kimi'}
def model_short(m):
    return next(v for k, v in MODELS.items() if k.lower() in m.lower())

# criterion -> (needs drawing, task id) per exam
crit_tag = {}
for f in RUBRICS.glob('*_solution/bundle/task_tags_and_topics.json'):
    exam = f.parts[-3].removesuffix('_solution')
    for t in json.load(open(f))['tasks']:
        for c in t['criterion_ids']:
            crit_tag[(exam, c)] = (t['tags']['requires_image_output'], t['task_id'])

rows = []
for l in open(LES / 'dataset/samples.jsonl'):
    s = json.loads(l)
    if s.get('batch') not in RUNS:
        continue
    sc = LES / 'dataset/scores' / f"{s['sample_id']}.json"
    base = dict(sample_id=s['sample_id'], run=RUNS[s['batch']], model=model_short(s['model']), exam=s['exam'],
                n_tasks_failed=s.get('n_tasks_failed', 0))
    if not sc.exists():
        rows.append({**base, 'criterion': None}); continue
    for g in json.load(open(sc))['grades']:
        need, task = crit_tag.get((s['exam'], g['rubric_item']), (None, None))
        rows.append({**base, 'criterion': g['rubric_item'], 'task': task, 'needs_drawing': need,
                     'awarded': g['awarded_points'], 'max': g['max_points'], 'explanation': g['explanation']})
with open(OUT / 'criterion_scores.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[-1].keys()) if rows[-1]['criterion'] else list(rows[0].keys()))
    w.writeheader(); [w.writerow(r) for r in rows]

tools = []
for f in glob.glob(str(LES / 'out/image_gen_test*/*/*/run_log.jsonl')):
    p = Path(f).parts
    run, model = RUNS[p[-4]], model_short(p[-3])
    for l in open(f):
        d = json.loads(l)
        if d['kind'] != 'tool_call':
            continue
        o = d['tool_output']
        if isinstance(o, str):
            try: o = ast.literal_eval(o)
            except Exception: o = [{'type': 'text', 'text': o}]
        has_img = any(x.get('type') == 'image_url' for x in o)
        txt = ' '.join(x.get('text', '') for x in o if x.get('type') == 'text')
        err = 'Traceback' in txt or 'Error' in txt
        outcome = 'Image produced' if has_img else ('Error, no image' if err else 'Ran, no image')
        tools.append(dict(run=run, model=model, exam=p[-2], stage=d['stage_name'], tool=d['tool_name'][:40], outcome=outcome))
with open(OUT / 'tool_calls.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(tools[0].keys())); w.writeheader(); [w.writerow(r) for r in tools]
print(len(rows), 'criterion rows;', len(tools), 'tool calls')
