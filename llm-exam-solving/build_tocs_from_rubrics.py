"""Pre-generate solver TOCs (exams/<course>/tocs/) from the rubric generator's problem plans.

No model calls. For every exam PDF in exams/<course>/ with a rubric bundle
<rubrics>/<course>/<exam>_solution/, the problems in internal/checkpoints/plan.json
become TOC entries: one per problem, named "Aufgabe <id> (<points> Punkte): <title>".

The plan's page numbers refer to the combined question/solution PDF. They are mapped to
exam-PDF pages by text similarity (most exams have identical pagination; some have an
extra or missing page), with a monotonic alignment, so a page never maps backwards.

Every entry also gets "subparts": the subpart letters of the problem with their points, from the
rubric's draft.json (task ids "2.a", "2.a.i", "2.f2" -> letter "a"/"f"; items without a letter are
counted with the preceding letter). Only labels and points are used, never the rubric's page numbers
(they refer to the solution PDF) or its question text. The solver uses them for the assisted
subpart split (RunConfig.solve_per_subpart); the subpart pages come from the exam text itself.
--subparts-only adds this field to existing TOC files without rebuilding them.

Writes, like exams/allg_chem_1_oc_image_gen/tocs/:
  <exam>_toc.json             list of {"task_name", "pages"}
  <exam>_toc_first_task.json  first entry only (quick test runs)
  all_tocs.json               {exam: toc}
  page_mapping.json           solution page -> exam page per exam, with similarity scores

Usage (from llm-exam-solving/):
  .venv/bin/python build_tocs_from_rubrics.py --course ac_praktikum
  .venv/bin/python build_tocs_from_rubrics.py --course ac_praktikum --force   # overwrite existing tocs
"""
import argparse
import json
import re
import sys
from pathlib import Path

import pymupdf

from subtask_splitter import problem_page_ranges

HERE = Path(__file__).resolve().parent


def words(text):
    return set(w for w in re.findall(r'[^\W\d_]{3,}', text.casefold()))


def page_words(pdf):
    with pymupdf.open(pdf) as doc:
        return [words(p.get_text()) for p in doc]


def similarity(a, b):
    """Share of the exam page's words found on the solution page (the solution page adds answers).
    Normalised by at least 20 words, so near-empty pages do not match everything."""
    return len(a & b) / max(len(a), 20)


def align(sol_pages, exam_pages):
    """Monotonic best match of every solution page to an exam page (dynamic programming)."""
    n, m = len(sol_pages), len(exam_pages)
    sim = [[similarity(exam_pages[j], sol_pages[i]) for j in range(m)] for i in range(n)]
    # best[i][j]: best total score for solution pages 0..i with page i mapped to exam page j
    best = [[float('-inf')] * m for _ in range(n)]
    back = [[0] * m for _ in range(n)]
    best[0] = sim[0][:]
    for i in range(1, n):
        run_max, arg = float('-inf'), 0
        for j in range(m):
            if best[i - 1][j] > run_max:
                run_max, arg = best[i - 1][j], j
            best[i][j] = run_max + sim[i][j]
            back[i][j] = arg
    j = max(range(m), key=lambda k: best[n - 1][k])
    mapping = [0] * n
    for i in range(n - 1, -1, -1):
        mapping[i] = j
        j = back[i][j]
    return {i + 1: (mapping[i] + 1, round(sim[i][mapping[i]], 3)) for i in range(n)}


def rubric_subparts(bundle):
    """{problem id: [{"label": "a", "points": 6.0, "rubric_tasks": ["1.a"]}, ...]} from draft.json."""
    draft = json.loads((bundle / 'draft.json').read_text(encoding='utf-8'))
    out = {}
    for task in draft['tasks']:
        problem, _, rest = task['task_id'].partition('.')
        m = re.match(r'([a-z])(?![a-z])', rest)
        parts = out.setdefault(problem, [])
        if m and (not parts or parts[-1]['label'] != m.group(1)):
            parts.append({'label': m.group(1), 'points': 0.0, 'rubric_tasks': []})
        if not parts:            # no letter at all (whole-problem rubric task): no subparts known
            continue
        parts[-1]['points'] += float(task.get('max_points') or 0)
        parts[-1]['rubric_tasks'].append(task['task_id'])
    return out


def add_subparts(toc, bundle):
    subparts = rubric_subparts(bundle)
    for entry in toc:
        m = re.match(r'Aufgabe\s+(\S+?)\s', entry['task_name'] + ' ')
        parts = subparts.get(m.group(1)) if m else None
        if parts and len(parts) > 1:
            entry['subparts'] = parts
        else:
            entry.pop('subparts', None)
    return toc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--course', required=True, help='folder name under exams/ and the rubric root, e.g. ac_praktikum')
    ap.add_argument('--rubrics', type=Path, default=HERE.parent / 'rubric-generation/out/rubrics')
    ap.add_argument('--force', action='store_true', help='overwrite existing TOC files')
    ap.add_argument('--min-similarity', type=float, default=0.5,
                    help='warn when a mapped page pair shares less than this share of words')
    ap.add_argument('--subparts-only', action='store_true',
                    help='only add/refresh the "subparts" field of existing TOC files')
    args = ap.parse_args()

    exam_dir = HERE / 'exams' / args.course
    toc_dir = exam_dir / 'tocs'
    toc_dir.mkdir(exist_ok=True)
    all_tocs, mappings, warnings = {}, {}, []
    if args.subparts_only:
        for toc_file in sorted(toc_dir.glob('*_toc.json')):
            exam = toc_file.name.removesuffix('_toc.json')
            bundle = args.rubrics / args.course / f'{exam}_solution' / 'bundle'
            if not (bundle / 'draft.json').is_file():
                print(f'WARNING: {exam}: no draft.json, skipped', file=sys.stderr)
                continue
            toc = add_subparts(json.loads(toc_file.read_text(encoding='utf-8')), bundle)
            toc_file.write_text(json.dumps(toc, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
            all_tocs[exam] = toc
            print(f'{exam}: subparts for {sum("subparts" in e for e in toc)}/{len(toc)} problems')
        merged = toc_dir / 'all_tocs.json'
        existing = json.loads(merged.read_text(encoding='utf-8')) if merged.exists() else {}
        merged.write_text(json.dumps({**existing, **all_tocs}, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        return
    for exam_pdf in sorted(exam_dir.glob('*.pdf')):
        exam = exam_pdf.stem
        run = args.rubrics / args.course / f'{exam}_solution'
        plan_path = run / 'internal/checkpoints/plan.json'
        source = run / 'bundle/Sources/solutions.pdf'
        if not plan_path.is_file() or not source.is_file():
            warnings.append(f'{exam}: no rubric plan/source under {run}, skipped')
            continue
        out = toc_dir / f'{exam}_toc.json'
        if out.exists() and not args.force:
            warnings.append(f'{exam}: {out.name} exists, skipped (use --force)')
            continue
        plan = json.loads(plan_path.read_text(encoding='utf-8'))
        mapping = align(page_words(source), page_words(exam_pdf))
        weak = {s: v for s, v in mapping.items() if v[1] < args.min_similarity}
        if weak:
            warnings.append(f'{exam}: weak page matches (solution page: (exam page, similarity)) {weak}')
        exam_words = page_words(exam_pdf)
        ranges = []
        for problem in plan['problems']:
            mapped = [mapping[p][0] for p in problem['exam_pages']]
            ranges.append(set(range(min(mapped), max(mapped) + 1)))   # fill gaps inside a problem
        # An exam page with content that no problem covers goes to the problems on both sides of it:
        # an extra page costs little, a missing one loses the question.
        covered = set().union(*ranges)
        for page in range(1, len(exam_words) + 1):
            if page in covered or len(exam_words[page - 1]) < 10:
                continue
            before = [i for i, r in enumerate(ranges) if max(r) < page]
            after = [i for i, r in enumerate(ranges) if min(r) > page]
            for i in ([before[-1]] if before else []) + ([after[0]] if after else []):
                ranges[i].add(page)
            warnings.append(f'{exam}: exam page {page} matched no problem, added to its neighbours')
        # Prefer page ranges from the problem start markers in the exam text ("1)", "2a)", ...): the
        # plan's page numbers come from a model and are sometimes off. Fall back to the plan mapping
        # when a start marker is missing.
        with pymupdf.open(exam_pdf) as doc:
            exam_texts = [(i, p.get_text('text', sort=True)) for i, p in enumerate(doc, 1)]
        numbers = [int(re.match(r'\d+', p['problem_id']).group()) for p in plan['problems']]
        by_marker = problem_page_ranges(exam_texts, numbers) if len(set(numbers)) == len(numbers) else None
        source = 'markers' if by_marker else 'rubric plan'
        if by_marker:
            for n, page_set in zip(numbers, ranges):
                if set(by_marker[n]) != page_set:
                    warnings.append(f'{exam}: Aufgabe {n}: markers give pages {by_marker[n]}, plan mapping gave {sorted(page_set)}; using markers')
            ranges = [set(by_marker[n]) for n in numbers]
        else:
            warnings.append(f'{exam}: problem start markers incomplete, using the rubric plan page mapping')
        toc = []
        for problem, page_set in zip(plan['problems'], ranges):
            pages = sorted(page_set)
            title = problem['title'].strip().rstrip('.')
            toc.append({'task_name': f"Aufgabe {problem['problem_id']} ({problem['max_points']:g} Punkte): {title}",
                        'pages': pages})
        toc = add_subparts(toc, run / 'bundle')
        out.write_text(json.dumps(toc, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        (toc_dir / f'{exam}_toc_first_task.json').write_text(json.dumps(toc[:1], indent=2, ensure_ascii=False) + '\n',
                                                              encoding='utf-8')
        all_tocs[exam] = toc
        mappings[exam] = {str(s): {'exam_page': e, 'similarity': sim} for s, (e, sim) in mapping.items()}
        shifted = sum(s != e for s, (e, _) in mapping.items())
        print(f'{exam}: {len(toc)} problems (pages from {source}), {len(mapping)} solution pages'
              + (f', {shifted} page(s) re-mapped' if shifted else ''))
    if all_tocs:
        merged = toc_dir / 'all_tocs.json'
        existing = json.loads(merged.read_text(encoding='utf-8')) if merged.exists() else {}
        merged.write_text(json.dumps({**existing, **all_tocs}, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        pm = toc_dir / 'page_mapping.json'
        existing = json.loads(pm.read_text(encoding='utf-8')) if pm.exists() else {}
        pm.write_text(json.dumps({**existing, **mappings}, indent=2) + '\n', encoding='utf-8')
    for w in warnings:
        print('WARNING:', w, file=sys.stderr)


if __name__ == '__main__':
    main()
