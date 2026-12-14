"""Prepare scoring bundles for all samples that have no score yet.

For every sample in <dataset>/samples.jsonl without <dataset>/scores/<sample_id>.json:
  1. group by exam (name of exam_pdf without extension),
  2. find <rubricgen>/**/<exam>_solution/bundle,
  3. copy that bundle to <out>/<exam>/bundle (RawExams/ and evals/ emptied),
  4. copy the samples' solution PDFs into RawExams/ as exam_001.pdf, exam_002.pdf, ...
  5. write <out>/<exam>/id_mapping.json (number -> sample_id and metadata).

Afterwards run the scoring toolkit on each <out>/<exam>/bundle/exam_config.json, then
collect_scores.py copies the results back to <dataset>/scores/<sample_id>.json.

Usage:
    python prepare_scoring.py --dataset dataset/ --rubricgen rubricgen-out/ --out scoring_work/
    python prepare_scoring.py ... --exams ac_praktikum_2010_S ac_praktikum_2010_W   # only these exams
    python prepare_scoring.py ... --force                                             # replace existing <out>/<exam>
"""
import argparse
import json
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

DEFAULT_PATTERN = r"^(?:(?:exam|student)_?)?(?P<id>[0-9]+)$"


def load_samples(path):
    samples = []
    with open(path, encoding='utf-8') as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                samples.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f'warning: {path}:{i} is not valid JSON ({e}), skipped', file=sys.stderr)
    return samples


def find_bundle(rubricgen, exam, warnings):
    """Exact folder name <exam>_solution (so '<exam>_solution.failed-...' never matches) with a bundle/."""
    candidates = sorted(d for d in rubricgen.rglob(f'{exam}_solution') if d.is_dir() and (d / 'bundle').is_dir())
    if not candidates:
        return None
    if len(candidates) > 1:
        warnings.append(f'{exam}: {len(candidates)} rubric folders found, using {candidates[0]}; '
                        f'others: {[str(c) for c in candidates[1:]]}')
    return candidates[0] / 'bundle'


def empty_dir(path):
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', required=True, type=Path, help='folder with samples.jsonl, pdfs/, scores/')
    ap.add_argument('--rubricgen', required=True, type=Path, help='rubric generation output (searched recursively)')
    ap.add_argument('--out', required=True, type=Path, help='work folder for the scoring bundles')
    ap.add_argument('--exams', nargs='*', help='only prepare these exam names')
    ap.add_argument('--prefix', default='exam_', help="file name prefix in RawExams (default 'exam_')")
    ap.add_argument('--force', action='store_true', help='replace an existing <out>/<exam> folder')
    ap.add_argument('--only-batches', nargs='*', metavar='PREFIX',
                    help='only samples whose batch label starts with one of these prefixes')
    args = ap.parse_args()

    samples = load_samples(args.dataset / 'samples.jsonl')
    scores_dir = args.dataset / 'scores'
    warnings, skipped = [], defaultdict(list)

    todo = defaultdict(list)
    for s in samples:
        sid = s.get('sample_id')
        if not sid:
            skipped['no sample_id'].append(str(s)[:80])
            continue
        if (scores_dir / f'{sid}.json').exists():
            skipped['already scored'].append(sid)
            continue
        if not s.get('exam_pdf'):
            skipped['no exam_pdf'].append(sid)
            continue
        if not s.get('solution_pdf'):
            skipped['no solution_pdf'].append(sid)
            continue
        pdf = args.dataset / s['solution_pdf']
        if not pdf.is_file():
            skipped['solution pdf missing on disk'].append(f'{sid} ({pdf})')
            continue
        exam = Path(s['exam_pdf']).stem
        if args.exams and exam not in args.exams:
            continue
        if args.only_batches and not str(s.get('batch', '')).startswith(tuple(args.only_batches)):
            continue
        todo[exam].append(s)

    manifest = []
    for exam in sorted(todo):
        bundle_src = find_bundle(args.rubricgen, exam, warnings)
        if bundle_src is None:
            skipped['no rubric bundle for exam'] += [f'{s["sample_id"]} ({exam})' for s in todo[exam]]
            continue

        exam_dir = args.out / exam
        if exam_dir.exists():
            if not args.force:
                warnings.append(f'{exam}: {exam_dir} already exists, skipped (use --force to replace, '
                                f'or collect its scores first)')
                skipped['work folder exists'] += [s['sample_id'] for s in todo[exam]]
                continue
            shutil.rmtree(exam_dir)

        bundle = exam_dir / 'bundle'
        shutil.copytree(bundle_src, bundle, symlinks=True)

        config = json.loads((bundle / 'exam_config.json').read_text(encoding='utf-8'))
        paths = config.get('paths', {})
        raw_dir = bundle / paths.get('exams', 'RawExams')
        evals_dir = bundle / paths.get('evals', 'evals')
        empty_dir(raw_dir)
        empty_dir(evals_dir)
        pattern = re.compile(config.get('filename_pattern') or DEFAULT_PATTERN)
        max_bytes = config.get('max_combined_pdf_bytes')

        group = sorted(todo[exam], key=lambda s: (s.get('batch', ''), s.get('model', ''), s['sample_id']))
        width = max(3, len(str(len(group))))
        mapping = {}
        for n, s in enumerate(group, 1):
            stem = f'{args.prefix}{n:0{width}d}'
            m = pattern.match(stem)
            if not m or int(m.group('id')) != n:
                sys.exit(f'file name {stem!r} does not match the bundle pattern {pattern.pattern!r}; '
                         f'change --prefix')
            src = args.dataset / s['solution_pdf']
            shutil.copy2(src, raw_dir / f'{stem}.pdf')
            if max_bytes and src.stat().st_size > max_bytes:
                warnings.append(f'{exam}/{stem}: {src.stat().st_size} bytes > max_combined_pdf_bytes={max_bytes}')
            mapping[stem] = {'number': n, 'sample_id': s['sample_id'], 'exam': exam,
                             'model': s.get('model'), 'batch': s.get('batch'),
                             'solution_pdf': s['solution_pdf'], 'status': s.get('status')}

        (exam_dir / 'id_mapping.json').write_text(json.dumps({
            'exam': exam,
            'rubric_bundle_source': str(bundle_src.resolve()),
            'exam_id': config.get('exam_id'),
            'bundle': 'bundle',
            'raw_exams': str(raw_dir.relative_to(exam_dir)),
            'evals': str(evals_dir.relative_to(exam_dir)),
            'entries': mapping,
        }, indent=2), encoding='utf-8')
        manifest.append({'exam': exam, 'n_samples': len(mapping), 'config': str(bundle / 'exam_config.json')})
        print(f'{exam}: {len(mapping)} samples -> {raw_dir}')

    args.out.mkdir(parents=True, exist_ok=True)
    report = {'prepared': manifest, 'skipped': dict(skipped), 'warnings': warnings}
    (args.out / 'prepare_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')

    print(f'\n{sum(m["n_samples"] for m in manifest)} samples in {len(manifest)} bundles prepared.')
    for reason, items in skipped.items():
        print(f'skipped ({reason}): {len(items)}')
    for w in warnings:
        print(f'warning: {w}')
    if manifest:
        print('\nScoring configs (one per exam):')
        for m in manifest:
            print(f'  {m["config"]}')
    print(f'Report: {args.out / "prepare_report.json"}')


if __name__ == '__main__':
    main()