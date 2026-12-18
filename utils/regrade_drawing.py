#!/usr/bin/env python3
"""Grade every Kimi and GLM answer of the drawing exams twice more (3 gradings per answer in total).

  rubric-generation/.venv/bin/python utils/regrade_drawing.py setup     # prepare bundles, queue `regrade` jobs
  python3 utils/regrade_drawing.py report                               # scores per setting: original, mean and median of 3

Answers already regraded in consist1 are not graded again; their repeats r1 and r2 are used. The dataset is not changed.
"""
import itertools
import json
import shutil
import statistics as st
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'utils'))
WORK, DS = ROOT / 'command_line_scoring', ROOT / 'llm-exam-solving/dataset_igen'
TAG, MODELS, VARIANTS, REPEATS, CHUNK = 'drawing3', ('Kimi-K3.1-Pro', 'GLM-5.3-Flash'), ('noimg', 'imggen', 'chem'), (1, 2), 8
DONE = {a['sample_id'] for a in json.loads((WORK / 'runs_consist1_sample.json').read_text())['answers']}


def answers():
    for l in open(DS / 'samples.jsonl'):
        s = json.loads(l)
        m = s['model'].split('/')[-1]
        if m in MODELS and s['batch'].startswith(('igen_r1_', 'igen_r2_')):
            _, run, v = s['batch'].split('_')
            if v in VARIANTS:
                yield dict(id=s['sample_id'], model=m, run=run, variant=v, exam=Path(s['exam_pdf']).stem, pdf=s['solution_pdf'])


def graded(a, k):
    return WORK / f'runs_{"consist1" if a["id"] in DONE else TAG}_r{k}' / a['id'] / 'bundle/evals/exam_001.json'


def setup():
    import jobq
    from prepare_scoring import find_bundle
    todo = [a for a in answers() if a['id'] not in DONE]
    con = jobq.init()
    for k in REPEATS:
        runs = WORK / f'runs_{TAG}_r{k}'
        for a in todo:
            b = runs / a['id'] / 'bundle'
            shutil.copytree(find_bundle(ROOT / jobq.COURSE['igen'][1], a['exam'], []), b, symlinks=True)
            for d in ('RawExams', 'evals'):
                shutil.rmtree(b / d, ignore_errors=True)
                (b / d).mkdir()
            shutil.copy2(DS / a['pdf'], b / 'RawExams/exam_001.pdf')
        subprocess.run([sys.executable, str(ROOT / 'utils/strip_pdf_links.py'), str(runs)], check=True, stdout=subprocess.DEVNULL)
        low = [a['id'] for a in todo if a['exam'] in jobq.LOW_DPI_EXAMS]
        rest = [a['id'] for a in todo if a['exam'] not in jobq.LOW_DPI_EXAMS]
        n = -(-len(rest) // CHUNK)
        for p, (ids, dpi) in enumerate([(rest[i::n], None) for i in range(n)] + [(low, 80)], 1):
            con.execute('INSERT INTO jobs(name, kind, prio, spec, created) VALUES (?, "regrade", ?, ?, ?)',
                        (f'regrade:{TAG}:r{k}:{p}', k, json.dumps(dict(runs=runs.name, answers=ids, dpi=dpi)), jobq.now()))
        print(f'repeat {k}: {len(todo)} answers ({len(low)} at 80 dpi), {n + 1} jobs')


def points(p):
    return {g['rubric_item']: (float(g['awarded_points']), float(g['max_points'])) for g in json.loads(p.read_text())['grades']}


def pct(g):
    return 100 * sum(a for a, _ in g.values()) / sum(m for _, m in g.values())


def report():
    rows, missing = [], 0
    for a in answers():
        g = [points(p) for p in [DS / 'scores' / f'{a["id"]}.json'] + [graded(a, k) for k in REPEATS] if p.is_file()]
        missing += 3 - len(g)
        rows.append((a, list(map(pct, g)), g))
    print(f'{len(rows)} answers, {missing} gradings missing\n')
    print('| model | setting | answers | original | regrade 1 | regrade 2 | mean of all | median per answer | pairwise equal % | SD per grading | median range | range > 20 |\n' + '|---' * 12 + '|')
    for m, v in itertools.product(MODELS, VARIANTS):
        r = [x for x in rows if x[0]['model'] == m and x[0]['variant'] == v]
        full = [x for x in r if len(x[1]) == 3]
        if not full:
            continue
        eq = [a[i][0] == b[i][0] for x in full for a, b in itertools.combinations(x[2], 2) for i in a if i in b]
        rng = [max(x[1]) - min(x[1]) for x in full]
        print(f'| {m} | {v} | {len(full)}/{len(r)} | ' + ' | '.join(f'{st.mean(x[1][k] for x in full):.1f}' for k in range(3))
              + f' | {st.mean(st.mean(x[1]) for x in full):.1f} | {st.mean(st.median(x[1]) for x in full):.1f} | {100 * st.mean(eq):.1f} | '
              f'{st.mean(st.variance(x[1]) for x in full) ** .5:.1f} | {st.median(rng):.1f} | {sum(x > 20 for x in rng)} |')
    print('\n| exam | model | setting | run | original / regrades |\n|---|---|---|---|---|')
    for a, p, _ in sorted(rows, key=lambda x: min(x[1]) - max(x[1]))[:25]:
        print(f'| {a["exam"]} | {a["model"]} | {a["variant"]} | {a["run"]} | ' + ' / '.join(f'{x:.1f}' for x in p) + ' |')


if __name__ == '__main__':
    {'setup': setup, 'report': report}[sys.argv[1]]()
