"""Copy scoring results back into the dataset under their real sample IDs.

Reads every <work>/<exam>/id_mapping.json written by prepare_scoring.py, finds the
toolkit output <work>/<exam>/bundle/evals/exam_001.json (etc.) and copies it to
<dataset>/scores/<sample_id>.json. Existing scores are kept unless --overwrite is given.

Usage:
    python collect_scores.py --work scoring_work/ --dataset dataset/
    python collect_scores.py --work scoring_work/ --dataset dataset/ --overwrite
"""
import argparse
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

DEFAULT_PATTERN = r"^(?:(?:exam|student)_?)?(?P<id>[0-9]+)$"


def index_evals(evals_dir, pattern):
    """number -> eval file, so exam_001.json, exam_1.json or 001.json all map to 1."""
    found = {}
    for f in sorted(evals_dir.glob('*.json')) if evals_dir.is_dir() else []:
        m = pattern.match(f.stem)
        if m:
            found.setdefault(int(m.group('id')), f)
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--work', required=True, type=Path, help='work folder from prepare_scoring.py')
    ap.add_argument('--dataset', required=True, type=Path)
    ap.add_argument('--overwrite', action='store_true', help='replace existing scores/<sample_id>.json')
    args = ap.parse_args()

    scores_dir = args.dataset / 'scores'
    scores_dir.mkdir(parents=True, exist_ok=True)
    stats = defaultdict(list)

    mappings = sorted(args.work.glob('*/id_mapping.json'))
    if not mappings:
        raise SystemExit(f'no */id_mapping.json in {args.work}')

    for mp in mappings:
        exam_dir = mp.parent
        mapping = json.loads(mp.read_text(encoding='utf-8'))
        bundle = exam_dir / mapping.get('bundle', 'bundle')
        try:
            config = json.loads((bundle / 'exam_config.json').read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            config = {}
        pattern = re.compile(config.get('filename_pattern') or DEFAULT_PATTERN)
        evals = index_evals(exam_dir / mapping.get('evals', 'bundle/evals'), pattern)

        n_exam = 0
        for stem, entry in mapping['entries'].items():
            sid = entry['sample_id']
            src = evals.get(entry['number'])
            if src is None:
                stats['no eval yet'].append(f'{mapping["exam"]}/{stem} ({sid})')
                continue
            try:
                json.loads(src.read_text(encoding='utf-8'))
            except (OSError, json.JSONDecodeError) as e:
                stats['eval is not valid JSON'].append(f'{src} ({e})')
                continue
            dst = scores_dir / f'{sid}.json'
            if dst.exists() and not args.overwrite:
                stats['score exists (kept)'].append(sid)
                continue
            tmp = dst.with_suffix('.json.tmp')
            shutil.copy2(src, tmp)
            tmp.replace(dst)                       # atomic: no half-written scores
            stats['copied'].append(sid)
            n_exam += 1
        print(f'{mapping["exam"]}: {n_exam}/{len(mapping["entries"])} copied')

    print()
    for reason, items in stats.items():
        print(f'{reason}: {len(items)}')
    for reason in ('no eval yet', 'eval is not valid JSON'):
        for item in stats.get(reason, [])[:20]:
            print(f'  {reason}: {item}')
    report = args.work / 'collect_report.json'
    report.write_text(json.dumps(dict(stats), indent=2), encoding='utf-8')
    print(f'Report: {report}')


if __name__ == '__main__':
    main()