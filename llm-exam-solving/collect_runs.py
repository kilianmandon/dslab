"""Collect pipeline runs into one dataset folder for scoring / evaluation.

A run is any folder containing run_log.json(l). For each run, this script
  - reads the config line (first line of the run log),
  - copies final_solution.pdf (if any) to <dataset>/pdfs/<exam>__<model>__<id>.pdf,
  - copies the run log to <dataset>/logs/<id>.jsonl (so samples stay traceable
    even if the original output folders are moved or deleted),
  - appends one record to <dataset>/samples.jsonl.

Runs WITHOUT a final_solution.pdf are recorded too (pdf = null), so that
failed runs count as failures downstream instead of silently disappearing.

Re-running is safe: sample_id is a hash of the run's identity, and runs
already in samples.jsonl are skipped. So you can point it at new output
batches over time and the dataset just grows.

Usage:
  python collect_runs.py out/ --dataset dataset/ --batch 2026-11-05_ac_praktikum
  python collect_runs.py out/ --dataset dataset/ --move   # move instead of copy
  python collect_runs.py out/ --dataset dataset/ --dry-run
"""
import argparse
import hashlib
import json
import re
import shutil
import time
from pathlib import Path

LOG_NAMES = ('run_log.json', 'run_log.jsonl')


def slug(s: str) -> str:
    return re.sub(r'[^A-Za-z0-9._-]+', '-', s).strip('-')


def read_log(log_path: Path):
    """Return (config_event, summary) from a run log."""
    config_event, summary = None, {
        'n_tasks_failed': 0, 'fatal': False, 'finished': False, 't_start': None, 't_end': None,
    }
    with open(log_path) as f:
        for i, line in enumerate(f):
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = ev.get('kind')
            if i == 0:
                summary['t_start'] = ev.get('ts')
            if kind == 'config' and config_event is None:
                config_event = ev
            elif kind == 'task_failed':
                summary['n_tasks_failed'] += 1
            elif kind == 'fatal':
                summary['fatal'] = True
            elif kind == 'finished':
                summary['finished'] = True
                summary['t_end'] = ev.get('ts')
    return config_event, summary


def find_runs(root: Path):
    for name in LOG_NAMES:
        for log in root.rglob(name):
            yield log.parent, log


def load_existing_ids(manifest: Path):
    if not manifest.exists():
        return set()
    with open(manifest) as f:
        return {json.loads(l)['sample_id'] for l in f if l.strip()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('source', type=Path, help='folder to crawl for runs')
    ap.add_argument('--dataset', type=Path, default=Path('dataset'))
    ap.add_argument('--batch', default=None, help='batch label (default: source folder name)')
    ap.add_argument('--move', action='store_true', help='move PDFs instead of copying')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    batch = args.batch or args.source.resolve().name
    pdf_dir = args.dataset / 'pdfs'
    log_dir = args.dataset / 'logs'
    manifest = args.dataset / 'samples.jsonl'
    if not args.dry_run:
        pdf_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
    existing = load_existing_ids(manifest)

    new_records, n_skipped, n_noconfig = [], 0, 0
    for run_dir, log in sorted(find_runs(args.source)):
        config_event, summary = read_log(log)
        if config_event is None:
            print(f'  no config line, skipping: {run_dir}')
            n_noconfig += 1
            continue

        config = config_event.get('config', {})
        exam_pdf = config_event.get('pdf', '')
        exam = Path(exam_pdf).stem
        model = config.get('model', 'unknown')
        model_short = slug(model.split('/')[-1])

        # Identity of a run: what was run + when it started. Stable across re-runs
        # of this script, different for repeated runs of the same exam/model.
        ident = json.dumps({'config': config, 'pdf': exam_pdf, 'ts': config_event.get('ts')},
                           sort_keys=True)
        sample_id = hashlib.sha1(ident.encode()).hexdigest()[:10]
        if sample_id in existing:
            n_skipped += 1
            continue

        out_log = log_dir / f'{sample_id}.jsonl'
        if not args.dry_run:
            shutil.copy2(log, out_log)     # always copy logs, even with --move

        src_pdf = run_dir / 'final_solution.pdf'
        out_pdf = None
        if src_pdf.exists():
            out_pdf = pdf_dir / f'{slug(exam)}__{model_short}__{sample_id}.pdf'
            if not args.dry_run:
                (shutil.move if args.move else shutil.copy2)(src_pdf, out_pdf)

        record = {
            'sample_id': sample_id,
            'batch': batch,
            'exam': exam,
            'exam_pdf': exam_pdf,
            'model': model,
            'config': config,
            'solution_pdf': str(out_pdf.relative_to(args.dataset)) if out_pdf else None,
            'run_log': str(out_log.relative_to(args.dataset)),
            'status': ('ok' if out_pdf and not summary['n_tasks_failed'] and not summary['fatal']
                       else 'partial' if out_pdf else 'failed'),
            **summary,
            'source_run_dir': str(run_dir.resolve()),
            'collected_at': time.time(),
        }
        new_records.append(record)
        existing.add(sample_id)
        print(f"  {record['status']:7s} {exam:30s} {model_short:35s} {sample_id}")

    if not args.dry_run and new_records:
        with open(manifest, 'a') as f:
            for r in new_records:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')

    counts = {s: sum(r['status'] == s for r in new_records) for s in ('ok', 'partial', 'failed')}
    print(f'\n{len(new_records)} new samples ({counts}), {n_skipped} already collected, '
          f'{n_noconfig} without config line'
          + (' [dry run, nothing written]' if args.dry_run else f' -> {manifest}'))


if __name__ == '__main__':
    main()