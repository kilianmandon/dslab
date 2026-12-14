"""Evaluate subtask_splitter against the rubric plans' subparts (letters + start pages)."""
import json, re, sys
from pathlib import Path
import pymupdf
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
from subtask_splitter import split_problem, problem_starts

RUB = HERE.parent / 'rubric-generation/out/rubrics/ac_praktikum'
pm = json.loads((HERE / 'exams/ac_praktikum/tocs/page_mapping.json').read_text())
rows, verbose, toc_issues = [], '-v' in sys.argv, []
for pdf in sorted((HERE / 'exams/ac_praktikum').glob('*.pdf')):
    exam = pdf.stem
    toc = json.loads((HERE / f'exams/ac_praktikum/tocs/{exam}_toc.json').read_text())
    plan = json.loads((RUB / f'{exam}_solution/internal/checkpoints/plan.json').read_text())
    with pymupdf.open(pdf) as d:
        texts = [p.get_text('text', sort=True) for p in d]
    probs = plan['problems']
    allpages = [(i, x) for i, x in enumerate(texts, 1)]
    numbers = [int(re.match(r'\d+', pr['problem_id']).group()) for pr in probs]
    starts = problem_starts(allpages, numbers)
    for k, n in enumerate(numbers):
        if n not in starts:
            toc_issues.append(f"{exam}/P{n}: no start marker found")
            continue
        first = starts[n][0]
        last = starts[numbers[k + 1]][0] if k + 1 < len(numbers) and numbers[k + 1] in starts else len(texts)
        if not set(range(first, last + 1)) <= set(toc[k]['pages']):
            toc_issues.append(f"{exam}/P{n}: markers say pages {first}-{last}, TOC has {toc[k]['pages']}")
    for k, (t, pr) in enumerate(zip(toc, probs)):
        n = int(re.match(r'\d+', pr['problem_id']).group())
        nxt = int(re.match(r'\d+', probs[k + 1]['problem_id']).group()) if k + 1 < len(probs) else None
        res = split_problem(allpages, n, nxt)
        truth, tpages = [], []
        for part in pr['parts']:
            m = re.match(rf"{pr['problem_id']}\.([a-z])", part['task_id'])
            if not m:
                continue
            if truth and truth[-1] == m.group(1):
                continue
            truth.append(m.group(1))
            tpages.append(pm[exam][str(part['question_pages'][0])]['exam_page'])
        got = [p['label'] for p in res['parts']]
        roman = not truth and len(pr['parts']) > 1
        tp = len(set(got) & set(truth))
        page_ok = [p['page'] == tpages[truth.index(p['label'])] for p in res['parts'] if p['label'] in truth]
        rows.append(dict(key=f"{exam}/P{n}", truth=truth, got=got, exact=got == truth, roman=roman, tp=tp,
                         page_ok=sum(page_ok), page_n=len(page_ok), found_start=res['found_start'],
                         empty=sum(len(p['text']) < 15 for p in res['parts']), lens=[len(p['text']) for p in res['parts']]))
        if verbose and got != truth:
            print(f"{exam}/P{n}: truth {' '.join(truth) or '(none)'} | got {' '.join(got) or '(none)'}")
ev = [r for r in rows if not r['roman'] and (r['truth'] or r['got'])]
T, G, TP = sum(len(r['truth']) for r in ev), sum(len(r['got']) for r in ev), sum(r['tp'] for r in ev)
print(f"problems: {len(rows)} ({len(ev)} with letter subparts; {sum(r['roman'] for r in rows)} roman-numbered excluded)")
print(f"exact letter sequence: {sum(r['exact'] for r in ev)}/{len(ev)}")
print(f"subparts: precision {TP}/{G} = {TP/G:.1%}, recall {TP}/{T} = {TP/T:.1%}")
print(f"start page agrees with plan: {sum(r['page_ok'] for r in ev)}/{sum(r['page_n'] for r in ev)}")
print(f"problem start marker found: {sum(r['found_start'] for r in rows)}/{len(rows)}; near-empty segments: {sum(r['empty'] for r in rows)}")
lens = sorted(l for r in rows for l in r['lens'])
print(f"segment length chars: median {lens[len(lens)//2]}, p10 {lens[len(lens)//10]}, p90 {lens[9*len(lens)//10]}, max {lens[-1]}")
print(f"TOC page ranges not covering the marker-based range: {len(toc_issues)}")
for x in toc_issues: print('  ', x)
