"""Subpart-level retrieval comparison (Apertus, one call per subpart, 2 repeats, 11 exams): what BM25 and Qwen
picked from past exams, and how the rubric score of that subpart changed against no retrieval."""
import collections, csv, glob, json, random, re, statistics as st, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]


def load_scores():
    samples = {}
    for l in open(ROOT / 'llm-exam-solving/dataset_rag/samples.jsonl'):
        s = json.loads(l); samples[s['sample_id']] = s
    sc = collections.defaultdict(list); seen = set()
    for r in csv.DictReader(open(ROOT / 'experiments/reports/final-rag/task_scores.csv')):
        b = samples[r['sample_id']]['batch']
        if '_sp_' not in b or 'apertus' not in b or r['awarded_points'] == '':
            continue
        cfg = b.split('_sp_')[1].split('_apertus')[0]
        sc[cfg, samples[r['sample_id']]['exam'], r['task_id'].lower()].append(100 * float(r['awarded_points']) / float(r['max_points']))
    return sc


def picks(cfg, rep='r1'):
    d = {}
    for f in glob.glob(str(ROOT / f'llm-exam-solving/out/rags_{rep}_sp_{cfg}_apertus_k*/*/run_log.jsonl')):
        ex = f.split('/')[-2]
        for l in open(f):
            if 'past_exam_rag' not in l and 'cheatsheet' not in l: continue
            e = json.loads(l)
            if e.get('kind') in ('past_exam_rag', 'cheatsheet'):
                m = re.match(r'task_solving_(\d+)_(\w+)$', e['stage_name'])
                d[ex, int(m[1]), m[2]] = e.get('selected', [])
    return d


def rows():
    toc = {Path(f).name[:-9]: json.load(open(f)) for f in glob.glob(str(ROOT / 'llm-exam-solving/exams/ac_praktikum/tocs/*_toc.json'))}
    sc, B, Q, H = load_scores(), picks('bm25'), picks('qwen'), picks('hybrid')
    out = []
    for (ex, idx, lab), b in B.items():
        m = re.search(r'(\d+)', toc[ex][idx].get('task_name', '') if isinstance(toc[ex], list) else '')
        if not m: continue
        t = f'{m[1]}.{lab}'
        s = {c: st.mean(sc[c, ex, t]) if sc.get((c, ex, t)) else None for c in ('norag', 'bm25', 'qwen', 'hybrid')}
        if None in (s['norag'], s['bm25'], s['qwen']): continue
        q, h = Q.get((ex, idx, lab), []), H.get((ex, idx, lab), [])
        key = lambda x: (x[0]['document_id'], x[0].get('subpart')) if x else None
        kb, kq, kh = key(b), key(q), key(h)
        g = 'nothing' if not kq else 'same' if kq == kb else 'sibling' if kq[0] == kb[0] else 'other'
        out.append(dict(exam=ex, task=t, group=g, b=kb, q=kq, h=kh, **s))
    return out


def ci(xs, n=10000):
    rnd = random.Random(0); m = sorted(st.mean(rnd.choices(xs, k=len(xs))) for _ in range(n))
    return m[int(.025 * n)], m[int(.975 * n)]


if __name__ == '__main__':
    R = rows(); print(len(R))
    for g in ('same', 'sibling', 'other', 'nothing'):
        v = [r for r in R if r['group'] == g]
        for c in ('bm25', 'qwen', 'hybrid'):
            x = [r[c] - r['norag'] for r in v if r[c] is not None]
            print(g, len(v), c, f'{st.mean(x):+.1f}', 'CI %.1f %.1f' % ci(x), end=' | ')
        x = [r['bm25'] - r['qwen'] for r in v]; print('paired bm25-qwen', f'{st.mean(x):+.1f}', 'CI %.1f %.1f' % ci(x), 'better/worse', sum(a > 0 for a in x), sum(a < 0 for a in x))
    print('hybrid pick in sibling group: =bm25', sum(r['h'] == r['b'] for r in R if r['group'] == 'sibling'), '=qwen', sum(r['h'] == r['q'] for r in R if r['group'] == 'sibling'))
    for r in R:
        if r['group'] == 'sibling': print(r['exam'], r['task'], 'B', r['b'], 'Q', r['q'][1], 'H', r['h'][1] if r['h'] else None, [None if r[c] is None else round(r[c]) for c in ('norag', 'bm25', 'qwen', 'hybrid')])
