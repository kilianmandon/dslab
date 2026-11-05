"""Run rubric generation for every exam PDF in a folder, in parallel threads.

Each exam runs the normal CLI `main(["generate", ...])` in its own thread, so all calls share
the process-wide rate limiter in provider.py. Everything an exam prints (stdout and stderr)
goes to <output-root>/<exam>/../logs/<exam>.log instead of the terminal.

Usage:
    python batch_processing.py --exams-dir exams/ --output-root out/rubrics --workers 15
    python batch_processing.py --exams-dir exams/ --output-root out/rubrics --allow-generated-solutions \
        -- --model swiss-ai/Apertus-70B --reasoning-effort low      # everything after -- goes to `generate`
    python batch_processing.py ... --resume                          # continue interrupted runs

Exams are assumed to contain their own solutions (--exam-has-solutions).
"""
import argparse
import importlib
import json
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


# ---------------------------------------------------------------- per-thread stdout/stderr

class ThreadRoutedStream:
    """Replaces sys.stdout / sys.stderr. Writes from a thread that registered a log file go
    there; everything else (main thread, unregistered threads) goes to the original stream."""

    def __init__(self, original):
        self._original = original
        self._local = threading.local()

    def set_target(self, f):
        self._local.target = f

    def clear_target(self):
        self._local.target = None

    def _stream(self):
        return getattr(self._local, 'target', None) or self._original

    def write(self, s):
        return self._stream().write(s)

    def flush(self):
        return self._stream().flush()

    def isatty(self):
        return self._stream().isatty()

    def fileno(self):                      # some libraries ask for it; give the real one
        return self._original.fileno()

    def __getattr__(self, name):           # encoding, errors, buffer, ...
        return getattr(self._original, name)


STDOUT = ThreadRoutedStream(sys.stdout)
STDERR = ThreadRoutedStream(sys.stderr)
print_lock = threading.Lock()


def say(msg):
    """Progress line on the real terminal, safe from any thread."""
    with print_lock:
        sys.__stdout__.write(msg + '\n')
        sys.__stdout__.flush()


# ---------------------------------------------------------------- one exam

def run_one(main, name, pdf, out_dir, log_path, args, extra):
    argv = ['generate', '--exam', str(pdf), '--exam-has-solutions', '--output', str(out_dir)]
    if args.allow_generated_solutions:
        argv.append('--allow-generated-solutions')
    if args.resume:
        argv.append('--resume')
    argv += extra

    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log_path, 'a', encoding='utf-8', buffering=1) as log:
        log.write(f'\n===== {time.strftime("%Y-%m-%d %H:%M:%S")}  argv: {argv}\n')
        STDOUT.set_target(log)
        STDERR.set_target(log)
        try:
            code = main(argv)
        except BaseException:              # main catches Exceptions itself; this is a safety net
            traceback.print_exc()
            code = 1
        finally:
            STDOUT.clear_target()
            STDERR.clear_target()
    return {'exam': name, 'pdf': str(pdf), 'exit_code': code, 'seconds': round(time.time() - t0, 1),
            'output': str(out_dir), 'log': str(log_path)}


# ---------------------------------------------------------------- batch

def load_main(entry):
    sys.path.insert(0, os.getcwd())        # run from the project root, like generate_rubric.py
    module_name, _, func = entry.partition(':')
    return getattr(importlib.import_module(module_name), func or 'main')


def main():
    argv = sys.argv[1:]
    extra = []
    if '--' in argv:                        # pass-through arguments for `generate`
        i = argv.index('--')
        argv, extra = argv[:i], argv[i + 1:]

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--exams-dir', required=True, type=Path, help='folder with exam PDFs (searched recursively)')
    ap.add_argument('--output-root', required=True, type=Path, help='one run directory per exam is created here')
    ap.add_argument('--workers', type=int, default=15)
    ap.add_argument('--allow-generated-solutions', action='store_true')
    ap.add_argument('--resume', action='store_true', help='pass --resume to generate for existing run directories')
    ap.add_argument('--entry', default='generate_rubric:main',
                    help='where main() lives, as module:function (default generate_rubric:main)')
    ap.add_argument('--glob', default='*.pdf')
    args = ap.parse_args(argv)

    pdfs = sorted(p for p in args.exams_dir.rglob(args.glob) if p.is_file())
    if not pdfs:
        sys.exit(f'no PDFs matching {args.glob} in {args.exams_dir}')

    jobs, skipped = [], []
    log_dir = args.output_root / 'logs'
    for pdf in pdfs:
        rel = pdf.relative_to(args.exams_dir).with_suffix('')
        name = '__'.join(rel.parts)        # unique even if two folders contain the same file name
        out_dir = args.output_root / name
        if out_dir.exists() and not args.resume:
            skipped.append(name)
            continue
        jobs.append((name, pdf, out_dir, log_dir / f'{name}.log'))

    say(f'{len(pdfs)} exams found, {len(jobs)} to run, {len(skipped)} skipped (output exists; use --resume)')
    if not jobs:
        return

    entry_main = load_main(args.entry)
    # route stdout/stderr per thread before any exam starts (the CLI imports the pipeline lazily
    # inside main(), so logging handlers created there pick up the proxies)
    sys.stdout, sys.stderr = STDOUT, STDERR

    results = []
    executor = ThreadPoolExecutor(max_workers=args.workers)
    futures = {executor.submit(run_one, entry_main, name, pdf, out, log, args, extra): name
               for name, pdf, out, log in jobs}
    try:
        for n, fut in enumerate(as_completed(futures), 1):
            name = futures[fut]
            try:
                res = fut.result()
            except Exception as e:
                res = {'exam': name, 'exit_code': 1, 'seconds': None, 'error': repr(e)}
            results.append(res)
            status = 'ok    ' if res['exit_code'] == 0 else f"FAILED (exit {res['exit_code']})"
            say(f"[{n}/{len(jobs)}] {status} {res['exam']}  {res.get('seconds')}s  log: {res.get('log', '-')}")
    except KeyboardInterrupt:
        say('Interrupted: waiting for running exams to finish their current call, not starting new ones '
            '(Ctrl+C again to abort hard). Re-run with --resume to continue.')
        executor.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
        sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
        if results:
            args.output_root.mkdir(parents=True, exist_ok=True)
            summary = args.output_root / 'batch_summary.json'
            summary.write_text(json.dumps(sorted(results, key=lambda r: r['exam']), indent=2), encoding='utf-8')
            n_ok = sum(r['exit_code'] == 0 for r in results)
            say(f'{n_ok}/{len(results)} succeeded. Summary: {summary}')


if __name__ == '__main__':
    main()