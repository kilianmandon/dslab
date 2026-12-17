"""Offline statistics for the iPad backup deck: reads the local datasets, writes a pickle for figs.py. No model calls.
    llm-exam-solving/.venv/bin/python experiments/ipad_deck/stats.py OUT.pkl"""
import collections, json, re, statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
S = ROOT / 'llm-exam-solving'
OUT = Path(__file__).resolve().parent / 'data'
KEYS = [('kimi', 'Kimi-K3.1'), ('glm', 'GLM-5.3'), ('gptoss', 'gpt-oss'), ('gemma', 'gemma-4'), ('apertus', 'Apertus')]
mk = lambda s: next(k for k, sub in KEYS if sub.lower() in s.lower())
ERR = re.compile(r'Traceback \(most recent call last\)|File "<stdin>"|\[timed out|(?<!Parse )\b\w*(?:Error|Exception): ')
BUDGET = 'Tool budget exhausted'
COMPLAINT = re.compile(r'corrupted|fragmented|garbled', re.I)


def tool_text(o):
    return '\n'.join(p.get('text', '') for p in o if isinstance(p, dict)) if isinstance(o, list) else str(o)


def base_stage(s):
    m = re.match(r'(task_solving_\d+)', s or '')
    return m[1] if m else (s or '').split('_turn')[0]


def scan(ds):
    rows = []
    for line in open(S / ds / 'samples.jsonl'):
        s = json.loads(line)
        r = dict(id=s['sample_id'], batch=s['batch'], exam=s['exam'], model=mk(s['model']), status=s['status'],
                 minutes=(float(s['t_end']) - float(s['t_start'])) / 60)
        p = S / ds / 'scores' / f"{s['sample_id']}.json"
        if p.exists():
            g = json.load(open(p))['grades']
            mx = sum(x['max_points'] for x in g)
            r['score'] = 100 * sum(x['awarded_points'] for x in g) / mx if mx else None
        else:
            r['score'] = None
        kinds, calls, tools, complaint = collections.Counter(), [], collections.defaultdict(list), 0
        ntasks = set(); garble_reasons = collections.Counter()
        for l in open(S / ds / s['run_log']):
            e = json.loads(l)
            k = e['kind']
            kinds[k] += 1
            if k == 'llm_call':
                mo = e['model_output']; u = mo.get('usage') or {}
                calls.append(dict(stage=e['stage_name'], sec=float(mo['t_end']) - float(mo['t_start']) if mo.get('t_end') and mo.get('t_start') else None,
                                  out=u.get('completion_tokens'), inp=u.get('prompt_tokens'), reas=u.get('reasoning_tokens'),
                                  think=len(mo.get('thinking') or ''), resp=len(mo.get('response') or ''), fin=mo.get('finish_reason')))
                if 'solving' in e['stage_name']:
                    ntasks.add(base_stage(e['stage_name']))
            elif k == 'tool_call':
                t = tool_text(e['tool_output'])
                # an image in the output = the code drew something, even if it printed nothing
                image = any(isinstance(p, dict) and 'image' in str(p.get('type')) for p in e['tool_output']) \
                    or 'artifacts/' in t or re.search(r'\.(png|svg)\b', t.split('[stderr]')[0]) is not None
                crash = ERR.search(t.replace('[no output', ''))
                state = 'error' if crash else 'empty' if '[no output' in t and not image else 'ok'
                last = BUDGET in t
                tools[base_stage(e['stage_name'])].append((e['ts'], state, t[:300] if state != 'ok' else '', last))
            elif k in ('garbled_retry', 'garbled_final'):
                garble_reasons[e.get('reason')] += 1
            elif k == 'task_solution' and COMPLAINT.search(e.get('solution') or ''):
                complaint += 1
        r.update(kinds=dict(kinds), calls=calls, ntasks=len(ntasks), complaint=complaint, garble=dict(garble_reasons),
                 tools={t: [(x[1], x[2], x[3]) for x in sorted(v, key=lambda x: x[0])] for t, v in tools.items()})
        rows.append(r)
    return rows


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    import pickle, sys
    cache = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT / 'scan.pkl'
    pickle.dump({ds: scan(ds) for ds in ('dataset_base', 'dataset_igen', 'dataset_rag')}, open(cache, 'wb'))
