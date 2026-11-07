#!/usr/bin/env python3
"""Run the scoring toolkit on every bundle in runs/<exam>/bundle, several exams at a time.

Per exam:
    prepare_exam.py      --config <bundle>/exam_config.json          (subprocess, no API calls)
    score_exams.py       --config <bundle>/exam_config.json          (in THIS process, in a thread)
    compile_ai_grades.py --config <bundle>/exam_config.json --require-complete   (subprocess)

Before running this tool, you probably want to run 
python utils/strip_pdf_links.py command_line_scoring/runs/ to strip accidentally generated links from generated pdfs.
Also, the workflow generally involves

python utils/collect_scores.py --work command_line_scoring/runs/ --dataset llm-exam-solving/dataset/
to collect scores from exams that were scored, then deleting the runs folder and doing

python utils/prepare_scoring.py --dataset llm-exam-solving/dataset/ --rubricgen rubric-generation/out/rubrics --out command_line_scoring/runs/

cd command_line_scoring
python score_all.py

Scoring runs as threads in one process, so every exam shares score_exams.RATE_LIMITER
(default 14 concurrent requests, 12 per minute) and its 429 handling: one rate-limited
request pauses all of them. Local PDF work is serialized by a global lock.

Run it with the interpreter that has the scoring dependencies (openai, pypdf, pymupdf,
python-dotenv), e.g. the rubric generator's:
    rubric-generation/.venv/bin/python command_line_scoring/score_all.py --check
    rubric-generation/.venv/bin/python command_line_scoring/score_all.py --model <exact model id>

Options:
    --exam-workers 14     exams in parallel
    --workers 2           submissions per exam in parallel (score_exams.py --workers)
    --stagger 10          minimum seconds between exam starts
    --exams A B           only these exams
    --check               dry run: prepare + score_exams.py --check, no API calls, no compile
    -- ...                everything after -- is passed to score_exams.py
Limiter limits: SCORING_MAX_CONCURRENT, SCORING_MAX_CALLS_PER_MINUTE (environment).

All output of an exam goes to runs/<exam>/scoring.log; the terminal shows one line per exam.
"""
from __future__ import annotations

import argparse
import contextvars
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent

# ------------------------------------------------------------------ per-exam log routing

_LOG_TARGET: contextvars.ContextVar = contextvars.ContextVar("log_target", default=None)


class RoutedStream:
    """Replaces sys.stdout/sys.stderr. Writes go to the log file set in the current context
    (one per exam thread, inherited by score_exams.py's worker threads via copy_context),
    otherwise to the real terminal."""

    def __init__(self, original):
        self._original = original

    def _stream(self):
        return _LOG_TARGET.get() or self._original

    def write(self, s):
        return self._stream().write(s)

    def flush(self):
        return self._stream().flush()

    def isatty(self):
        return self._stream().isatty()

    def fileno(self):
        return self._original.fileno()

    def __getattr__(self, name):
        return getattr(self._original, name)


_print_lock = threading.Lock()


def say(msg):
    with _print_lock:
        sys.__stdout__.write(msg + "\n")
        sys.__stdout__.flush()


class Stagger:
    """Lets each caller start at least `seconds` after the previous one."""

    def __init__(self, seconds):
        self.seconds = seconds
        self.lock = threading.Lock()
        self.next_start = 0.0

    def wait(self):
        with self.lock:
            now = time.monotonic()
            delay = max(0.0, self.next_start - now)
            self.next_start = max(now, self.next_start) + self.seconds
        if delay:
            time.sleep(delay)


# ------------------------------------------------------------------ one exam

def run_exam(exam_dir, toolkit, args, score_extra, stagger, score_exams):
    config = exam_dir / "bundle" / "exam_config.json"
    log_path = exam_dir / "scoring.log"
    stagger.wait()
    t0 = time.time()

    def result(ok, step=None, code=None):
        return {"exam": exam_dir.name, "ok": ok, "failed_step": step, "exit_code": code,
                "seconds": round(time.time() - t0, 1), "log": str(log_path)}

    with open(log_path, "a", encoding="utf-8", buffering=1) as log:
        token = _LOG_TARGET.set(log)
        try:
            print(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')}  {exam_dir.name}")

            def subprocess_step(script, *extra):
                cmd = [sys.executable, str(toolkit / script), "--config", str(config), *extra]
                print(f"\n$ {' '.join(cmd)}")
                log.flush()
                return subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                                      cwd=toolkit.parent, env=os.environ.copy()).returncode

            code = subprocess_step("prepare_exam.py")
            if code:
                return result(False, "prepare_exam.py", code)

            score_argv = ["--config", str(config), "--workers", str(args.workers), *score_extra]
            if args.check:
                score_argv.append("--check")
            print(f"\n$ score_exams.run({score_argv})  [in-process thread]")
            try:
                code = score_exams.run(score_argv)
            except Exception as exc:                 # unexpected error inside the scorer
                print(f"ERROR: {type(exc).__name__}: {exc}")
                code = 1
            if code:
                return result(False, "score_exams.py", code)

            if not args.check and not args.no_compile:
                code = subprocess_step("compile_ai_grades.py", "--require-complete")
                if code:
                    return result(False, "compile_ai_grades.py", code)
            return result(True)
        finally:
            _LOG_TARGET.reset(token)


# ------------------------------------------------------------------ main

def main():
    argv = sys.argv[1:]
    score_extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, score_extra = argv[:i], argv[i + 1:]

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--toolkit", type=Path, default=HERE, help="folder with the toolkit scripts (default: this folder)")
    ap.add_argument("--runs", type=Path, default=None, help="folder with <exam>/bundle (default: <toolkit>/runs)")
    ap.add_argument("--exam-workers", type=int, default=14, help="exams scored in parallel")
    ap.add_argument("--workers", type=int, default=2, help="submissions per exam in parallel")
    ap.add_argument("--stagger", type=float, default=3, help="minimum seconds between exam starts")
    ap.add_argument("--exams", nargs="*", help="only these exam names")
    ap.add_argument("--check", action="store_true", help="no API calls: score_exams.py --check, no compile")
    ap.add_argument("--no-compile", action="store_true", help="skip compile_ai_grades.py")
    ap.add_argument("--provider", default="swissai", help="SCORING_PROVIDER (default swissai; '' = leave as is)")
    ap.add_argument("--model", help="SWISSAI_MODEL for scoring (otherwise from the environment / .env files)")
    args = ap.parse_args(argv)

    toolkit = args.toolkit.resolve()
    runs = (args.runs or toolkit / "runs").resolve()
    for script in ("prepare_exam.py", "score_exams.py", "compile_ai_grades.py", "rate_limiter.py"):
        if not (toolkit / script).is_file():
            sys.exit(f"{script} not found in {toolkit}; pass --toolkit")

    # Environment first: score_exams reads limiter settings at import, settings() at run time.
    if args.provider:
        os.environ["SCORING_PROVIDER"] = args.provider
    if args.model:
        os.environ["SWISSAI_MODEL"] = args.model

    sys.path.insert(0, str(toolkit))
    try:
        import score_exams
    except ImportError as exc:
        sys.exit(f"Cannot import the scoring toolkit ({exc}). Run this script with the interpreter that has its "
                 f"dependencies, e.g. rubric-generation/.venv/bin/python {Path(__file__).name}")

    exams = sorted(d for d in runs.iterdir() if (d / "bundle" / "exam_config.json").is_file())
    if args.exams:
        exams = [d for d in exams if d.name in args.exams]
    if not exams:
        sys.exit(f"no <exam>/bundle/exam_config.json found in {runs}")

    limiter = score_exams.RATE_LIMITER
    say(f"{len(exams)} exams, {args.exam_workers} in parallel x {args.workers} submissions each, "
        f"starts {args.stagger:g}s apart" + (" (check only)" if args.check else ""))
    say(f"python: {sys.executable}\nSCORING_PROVIDER={os.environ.get('SCORING_PROVIDER', '(unset)')}  "
        f"SWISSAI_MODEL={os.environ.get('SWISSAI_MODEL', '(from .env)')}  "
        f"limiter: {limiter.max_concurrent} concurrent, {limiter.max_calls}/min")

    sys.stdout, sys.stderr = RoutedStream(sys.__stdout__), RoutedStream(sys.__stderr__)
    stagger = Stagger(args.stagger)
    results = []
    pool = ThreadPoolExecutor(max_workers=args.exam_workers)
    try:
        futures = {pool.submit(run_exam, d, toolkit, args, score_extra, stagger, score_exams): d for d in exams}
        for n, fut in enumerate(as_completed(futures), 1):
            try:
                r = fut.result()
            except Exception as e:
                r = {"exam": futures[fut].name, "ok": False, "error": repr(e)}
            results.append(r)
            status = "ok    " if r["ok"] else f"FAILED in {r.get('failed_step', '?')} (exit {r.get('exit_code', '?')})"
            say(f"[{n}/{len(exams)}] {status} {r['exam']}  {r.get('seconds')}s  log: {r.get('log', '-')}")
    except KeyboardInterrupt:
        say("Interrupted: no new exams start; running requests finish or fail. Completed results remain.")
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
        if results:
            summary = runs / "scoring_summary.json"
            summary.write_text(json.dumps(sorted(results, key=lambda r: r["exam"]), indent=2), encoding="utf-8")
            n_ok = sum(r["ok"] for r in results)
            say(f"{n_ok}/{len(results)} exams succeeded. Summary: {summary}")
    return 0 if results and all(r["ok"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())