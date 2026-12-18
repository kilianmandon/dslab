#!/usr/bin/env python3
"""Grader consistency: grade the same answers several times with identical requests.

  rubric-generation/.venv/bin/python utils/grader_consistency.py setup --tag consist1 --repeats 3   # choose, prepare, queue
  python3 utils/grader_consistency.py report --tag consist1

setup picks answers that already have a score (stratified by solver model, random within the
stratum, fixed seed), copies each with its rubric bundle to
command_line_scoring/runs_<tag>_r<k>/<sample_id>/bundle and adds `regrade` jobs to utils/jobq.py.
The choice is saved in command_line_scoring/runs_<tag>_sample.json. The saved score is kept as
"original"; the dataset itself is never changed. image_gen_06 is left out (graded at another dpi).
"""
import argparse
import hashlib
import itertools
import json
import random
import shutil
import statistics as st
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'utils'))
WORK = ROOT / 'command_line_scoring'
PARTS = 2                                     # jobs per repeat (14 answers = 14 parallel calls)
KIMI, APE, GLM, OSS, GEM = 'Kimi-K3.1-Pro', 'Apertus-v1.5-70B-thinking', 'GLM-5.3-Flash', 'gpt-oss-120b', 'gemma-4-31B-it'
# (course, solver model) -> number of answers. Gemma's tool variants are degenerate and left out.
STRATA = {('ac', KIMI): 3, ('ac', GLM): 3, ('ac', OSS): 3, ('ac', GEM): 3, ('ac', APE): 3,
          ('igen', KIMI): 4, ('igen', GLM): 4, ('igen', APE): 3, ('igen', GEM): 2}
SKIP_VARIANTS = {GEM: ('superbasic', 'coding', 'imggen', 'chem')}


def points(path):
    return {g['rubric_item']: (float(g['awarded_points']), float(g['max_points']))
            for g in json.loads(Path(path).read_text())['grades']}


def pct(g):
    return 100 * sum(a for a, _ in g.values()) / sum(m for _, m in g.values())


def setup(args):
    import jobq
    from prepare_scoring import find_bundle, load_samples
    sample_file = WORK / f'runs_{args.tag}_sample.json'
    if sample_file.exists():
        sys.exit(f'{sample_file} exists; choose another --tag')
    rng, chosen = random.Random(args.seed), []
    for (course, model), n in STRATA.items():
        data, rubrics, _ = jobq.COURSE[course]
        ds = ROOT / 'llm-exam-solving' / data
        pool = [s for s in load_samples(ds / 'samples.jsonl')
                if s['model'].split('/')[-1] == model and s.get('solution_pdf') and (ds / s['solution_pdf']).is_file()
                and (ds / 'scores' / f'{s["sample_id"]}.json').is_file()
                and Path(s['exam_pdf']).stem not in jobq.LOW_DPI_EXAMS
                and s['batch'].rsplit('_', 1)[-1] not in SKIP_VARIANTS.get(model, ())]
        rng.shuffle(pool)
        exams, variants, picked = set(), {}, []
        while len(picked) < n:                # different exams, variants as even as possible
            free = [s for s in pool if s['exam_pdf'] not in exams]
            if not free:
                sys.exit(f'not enough answers for {course}/{model}')
            s = min(free, key=lambda s: variants.get(s['batch'].rsplit('_', 1)[-1], 0))
            v = s['batch'].rsplit('_', 1)[-1]
            variants[v] = variants.get(v, 0) + 1
            exams.add(s['exam_pdf'])
            picked.append(dict(sample_id=s['sample_id'], course=course, model=model, variant=v,
                               exam=Path(s['exam_pdf']).stem, pdf=str((ds / s['solution_pdf']).relative_to(ROOT)),
                               score=str((ds / 'scores' / f'{s["sample_id"]}.json').relative_to(ROOT)), rubrics=rubrics))
        chosen += picked
    for k in range(1, args.repeats + 1):
        runs = WORK / f'runs_{args.tag}_r{k}'
        for c in chosen:
            src = find_bundle(ROOT / c['rubrics'], c['exam'], [])
            bundle = runs / c['sample_id'] / 'bundle'
            shutil.copytree(src, bundle, symlinks=True)
            for d in ('RawExams', 'evals'):
                shutil.rmtree(bundle / d, ignore_errors=True)
                (bundle / d).mkdir()
            shutil.copy2(ROOT / c['pdf'], bundle / 'RawExams' / 'exam_001.pdf')
        subprocess.run([sys.executable, str(ROOT / 'utils/strip_pdf_links.py'), str(runs)], check=True,
                       stdout=subprocess.DEVNULL)
    sample_file.write_text(json.dumps(dict(seed=args.seed, repeats=args.repeats, answers=chosen), indent=2))
    print(f'{len(chosen)} answers x {args.repeats} repeats prepared')
    if args.no_queue:
        return
    con = jobq.init()
    for k in range(1, args.repeats + 1):
        for p in range(PARTS):
            spec = dict(runs=f'runs_{args.tag}_r{k}', answers=[c['sample_id'] for c in chosen[p::PARTS]])
            con.execute('INSERT INTO jobs(name, kind, prio, spec, created) VALUES (?, "regrade", 0, ?, ?)',
                        (f'regrade:{args.tag}:r{k}:{p + 1}', json.dumps(spec), jobq.now()))
    print(f'{args.repeats * PARTS} jobs queued')


def report(args):
    d = json.loads((WORK / f'runs_{args.tag}_sample.json').read_text())
    rows, missing, mixed = [], 0, 0
    for c in d['answers']:
        new, prints = [], set()
        for k in range(1, d['repeats'] + 1):
            f = WORK / f'runs_{args.tag}_r{k}' / c['sample_id'] / 'bundle/evals/exam_001.json'
            if not f.is_file():
                missing += 1
                continue
            new.append(points(f))
            fp = json.loads((f.parent / '.provenance' / f.name).read_text())['fingerprint']
            prints.add(hashlib.sha256(json.dumps(fp, sort_keys=True).encode()).hexdigest())
        mixed += len(prints) > 1
        if len(new) > 1:
            rows.append((c, points(ROOT / c['score']), new))
    print(f'{len(rows)} answers, {missing} gradings missing, {mixed} answers with non-identical requests\n')

    def line(name, rs):
        if not rs:
            return
        spread = [max(map(pct, n)) - min(map(pct, n)) for _, _, n in rs]
        sd = st.mean(st.variance(list(map(pct, n))) for _, _, n in rs) ** .5
        off = [st.mean(map(pct, n)) - pct(o) for _, o, n in rs]
        same = tot = pair = npair = part = 0
        for _, _, n in rs:
            for item in n[0]:
                v = [g[item][0] for g in n]
                tot += 1
                same += len(set(v)) == 1
                part += len(set(v)) > 1 or 0 < v[0] < n[0][item][1]
                for a, b in itertools.combinations(v, 2):
                    npair += 1
                    pair += a == b
        print(f'| {name} | {len(rs)} | {tot} | {100 * same / tot:.1f} | {100 * pair / npair:.1f} | {sd:.2f} | '
              f'{st.median(spread):.1f} | {max(spread):.1f} | {st.mean(off):+.1f} |')

    print('| group | answers | criteria | all gradings equal % | pairwise equal % | SD of score (points) | '
          'median max-min | largest max-min | new mean - original |\n|---|---|---|---|---|---|---|---|---|')
    line('all', rows)
    for c in ('ac', 'igen'):
        line(c, [r for r in rows if r[0]['course'] == c])
    for m in (KIMI, GLM, OSS, GEM, APE):
        line(m, [r for r in rows if r[0]['model'] == m])
    for name, lo, hi in (('score < 30', -1, 30), ('score 30-80', 30, 80), ('score >= 80', 80, 101)):
        line(name, [r for r in rows if lo <= st.mean(map(pct, r[2])) < hi])
    print('\n| answer | exam | model | variant | original | regrades |\n|---|---|---|---|---|---|')
    for c, o, n in rows:
        print(f'| {c["sample_id"]} | {c["exam"]} | {c["model"]} | {c["variant"]} | {pct(o):.1f} | '
              + ' / '.join(f'{pct(g):.1f}' for g in n) + ' |')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name, f in (('setup', setup), ('report', report)):
        p = sub.add_parser(name)
        p.add_argument('--tag', required=True)
        p.set_defaults(f=f)
        if name == 'setup':
            p.add_argument('--repeats', type=int, default=3)
            p.add_argument('--seed', type=int, default=1)
            p.add_argument('--no-queue', action='store_true')
    a = ap.parse_args()
    a.f(a)
