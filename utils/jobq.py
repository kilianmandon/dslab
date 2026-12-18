#!/usr/bin/env python3
"""Shared job queue for solving and scoring runs, worked on by one worker per API key.

Instead of fixed lanes and stages, every exam run is one job in a SQLite database
(<repo>/jobq.db). Each key runs one worker process with N slots; a free slot takes the next
job (lowest priority number first, then insertion order). When all solve jobs of one exam in one
repeat are finished, a score job for that exam is added with priority 0, so it runs before
waiting solve jobs and results come in exam by exam. Report jobs run when nothing else is left.

  python3 utils/jobq.py plan "igen:1 ac:3:kimi,gptoss ac:1 ac:2 igen:2"   # add jobs in this order
  python3 utils/jobq.py status                    # progress per batch, running jobs, keys, ETA
  python3 utils/jobq.py list --state failed       # job list (filters: --state, --like)
  python3 utils/jobq.py cancel 'base_r2_%'        # pending jobs whose name matches (SQL LIKE) -> cancelled
  python3 utils/jobq.py requeue 'igen_r2_%'       # failed/cancelled -> pending
  python3 utils/jobq.py prio 'base_r3_%' 5        # change priority of pending jobs
  python3 utils/jobq.py worker --key peer --slots 14   # run as a systemd unit (see utils/jobq_start.sh)

Plan items are course:repeat[:model,model]; courses and variants come from
llm-exam-solving/run_baselines.py (COURSES, DEFAULT_MODELS, ONLY_VARIANTS). Job names:
  solve:<prefix>_r<r>_<variant>/<model>/<exam>     (= the output folder under llm-exam-solving/out/)
  score:<course>:<r>:<exam>
  report:<course>
  regrade:<tag>:r<k>:<part>                        grader consistency: already graded answers, graded again
                                                   (added by utils/grader_consistency.py, not by plan)

Keys: a worker re-executes itself with SWISSAI_RESEARCH_API_KEY set, so utils/apikey_ctl.py sees
it. `apikey_ctl.py stop NAME` writes the pause flag and kills the worker and its scoring
subprocesses; systemd restarts the worker, which then waits without making API calls until
`apikey_ctl.py resume NAME`. Jobs of a dead worker are put back to pending (partial runs are
redone from scratch, complete ones are only collected).
"""
import argparse
import datetime as dt
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root
SOLVER_DIR = f'{ROOT}/llm-exam-solving'
DB = f'{ROOT}/jobq.db'
LOGDIR = f'{ROOT}/jobq_logs'
KEYS_FILE = f'{ROOT}/api_keys.json'
PAUSE_DIR = f'{ROOT}/.key_pause'
PY = f'{ROOT}/rubric-generation/.venv/bin/python'     # scoring toolkit
SPY = f'{SOLVER_DIR}/.venv/bin/python'                # solver
SCORING_MODEL = 'RCP-AIaaS/zai-org/GLM-5.3-Flash'
MAX_SCORE_JOBS = 2                                    # concurrent score jobs per worker (while solve jobs wait)
TUNING = f'{ROOT}/jobq_tuning.json'                   # optional, re-read by the workers every claim:
# {"max_score_jobs": 2, "max_score_jobs_idle": 6, "score_workers": 2}   (idle = no solve job pending)


def tuning():
    t = {'max_score_jobs': MAX_SCORE_JOBS, 'max_score_jobs_idle': 6, 'score_workers': 2,
         'max_regrade_jobs': 1, 'regrade_workers': 14}   # parallel calls within one regrade job
    try:
        t.update(json.load(open(TUNING)))
    except (OSError, ValueError):
        pass
    return t
MAX_ATTEMPTS = 2                                      # a job that crashes twice is marked failed
SCORE_ATTEMPTS = 4                                    # score_all runs per score job (each resumes)
SCORE_REQUEUES = 3                                    # incomplete score jobs go back to the end of the queue
LATE_PRIO = 50000                                     # after all solve jobs, before reports


class Incomplete(Exception):
    pass

COURSE = {   # course -> (dataset folder under llm-exam-solving, rubrics, batch prefix)
    'ac': ('dataset_base', 'rubric-generation/out/rubrics/ac_praktikum', 'base'),
    'igen': ('dataset_igen', 'rubric-generation/out/rubrics_visual/allg_chem_1_oc_image_gen', 'igen'),
}
LOW_DPI_EXAMS = {'image_gen_06_konformation_ringe'}  # too large for the API at the default dpi (HTTP 413); a single too-large sample elsewhere: score it by hand at SWISSAI_PDF_DPI=80 in its own runs dir (dpi is part of the request hash)

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
  id INTEGER PRIMARY KEY,
  name TEXT UNIQUE NOT NULL,
  kind TEXT NOT NULL,            -- solve | score | report
  grp TEXT,                      -- course:repeat:exam (solve and score jobs)
  prio INTEGER NOT NULL,
  spec TEXT NOT NULL,            -- json
  state TEXT NOT NULL DEFAULT 'pending',   -- pending | running | done | failed | cancelled
  key TEXT, pid INTEGER, attempts INTEGER NOT NULL DEFAULT 0,
  created REAL, started REAL, finished REAL, note TEXT
);
CREATE INDEX IF NOT EXISTS jobs_state ON jobs(state, prio, id);
CREATE INDEX IF NOT EXISTS jobs_grp ON jobs(grp);
"""


def db():
    con = sqlite3.connect(DB, timeout=60, isolation_level=None)
    con.row_factory = sqlite3.Row
    con.execute('PRAGMA journal_mode=WAL')
    con.execute('PRAGMA busy_timeout=60000')
    return con


def init():
    con = db()
    con.executescript(SCHEMA)
    return con


def now():
    return time.time()


def hhmm(t):
    return dt.datetime.fromtimestamp(t).astimezone(dt.timezone(dt.timedelta(hours=1))).strftime('%a %H:%M')


def log(msg, name='jobq'):
    os.makedirs(LOGDIR, exist_ok=True)
    line = f'[{dt.datetime.now():%F %T}] {msg}'
    print(line, flush=True)
    with open(f'{LOGDIR}/{name}.log', 'a') as f:
        f.write(line + '\n')


# ---------------------------------------------------------------- plan / CLI

def baseline_defs():
    sys.path.insert(0, SOLVER_DIR)
    import run_baselines as rb   # noqa: E402  (solver code; imports openai etc.)
    return rb


def cmd_plan(args):
    rb = baseline_defs()
    from pathlib import Path
    con = init()
    base = con.execute('SELECT COALESCE(MAX(prio), 0) FROM jobs WHERE kind = "solve"').fetchone()[0]
    added = skipped = 0
    for i, item in enumerate(args.plan.split()):
        parts = item.split(':')
        course, r = parts[0], int(parts[1])
        models = parts[2].split(',') if len(parts) > 2 else rb.DEFAULT_MODELS
        order = sorted(models, key=lambda m: ['kimi', 'apertus', 'glm', 'gptoss'].index(m)
                       if m in ('kimi', 'apertus', 'glm', 'gptoss') else 9)   # slowest first
        folder, prefix, variants = rb.COURSES[course]
        exams = sorted(Path(SOLVER_DIR, folder).glob('*.pdf'))
        prio = base + 10 * (i + 1)
        for variant in variants:
            for m in order:
                allowed = rb.ONLY_VARIANTS.get((m, course))
                if allowed is not None and variant not in allowed:
                    continue
                for exam in exams:
                    name = f'solve:{prefix}_r{r}_{variant}/{m}/{exam.stem}'
                    spec = dict(course=course, repeat=r, variant=variant, model=m, exam=exam.stem)
                    cur = con.execute('INSERT OR IGNORE INTO jobs(name, kind, grp, prio, spec, created) '
                                      'VALUES (?, "solve", ?, ?, ?, ?)',
                                      (name, f'{course}:{r}:{exam.stem}', prio, json.dumps(spec), now()))
                    added += cur.rowcount
                    skipped += 1 - cur.rowcount
        con.execute('INSERT OR IGNORE INTO jobs(name, kind, prio, spec, created) VALUES (?, "report", 100000, ?, ?)',
                    (f'report:{course}', json.dumps(dict(course=course)), now()))
    print(f'{added} solve jobs added, {skipped} already queued')


def cmd_status(args):
    con = init()
    rows = con.execute('SELECT * FROM jobs').fetchall()
    batches = {}
    for j in rows:
        if j['kind'] == 'solve':
            b = j['name'][6:].split('/')[0].rsplit('_', 1)[0]          # e.g. base_r1
            v = j['name'][6:].split('/')[0].rsplit('_', 1)[1]
            key = (j['prio'], b)
        else:
            key = (j['prio'] if j['kind'] == 'report' else -1, j['kind'])
        batches.setdefault(key, {}).setdefault(j['state'], 0)
        batches[key][j['state']] += 1
    print(f'{"group":22s} {"pending":>8s} {"running":>8s} {"done":>6s} {"failed":>7s} {"cancelled":>9s}')
    for (p, b), c in sorted(batches.items()):
        print(f'{b:22s} {c.get("pending", 0):8d} {c.get("running", 0):8d} {c.get("done", 0):6d} '
              f'{c.get("failed", 0):7d} {c.get("cancelled", 0):9d}')
    run = [j for j in rows if j['state'] == 'running']
    print(f'\nrunning ({len(run)}):')
    per_key = {}
    for j in sorted(run, key=lambda j: j['started']):
        per_key[j['key']] = per_key.get(j['key'], 0) + 1
        if args.verbose:
            print(f'  {j["key"]:8s} {(now() - j["started"]) / 60:6.1f} min  {j["name"]}')
    keys = list(json.load(open(KEYS_FILE)))
    for k in keys:
        flag = 'PAUSED' if os.path.exists(f'{PAUSE_DIR}/{k}') else 'active'
        print(f'  {k:8s} {flag:7s} {per_key.get(k, 0)} running')
    # ETA: solve-time per model from done jobs (wall time incl. queueing inside the worker)
    done = [j for j in rows if j['kind'] == 'solve' and j['state'] == 'done' and j['note'] != 'existing']
    if done:
        recent = [j for j in done if j['finished'] > now() - 3600]
        rate = len(recent) / 1.0 if recent else None
        left = sum(1 for j in rows if j['kind'] == 'solve' and j['state'] in ('pending', 'running'))
        if rate:
            print(f'\nlast hour: {len(recent)} solve jobs done; {left} left -> roughly {left / rate:.1f} h '
                  f'(ETA {hhmm(now() + 3600 * left / rate)} Zurich, scoring overlaps)')
    failed = [j for j in rows if j['state'] == 'failed']
    if failed:
        print(f'\nfailed ({len(failed)}): ' + ', '.join(j['name'] for j in failed[:10]))


def cmd_list(args):
    con = init()
    q, p = 'SELECT * FROM jobs WHERE 1=1', []
    if args.state:
        q += ' AND state = ?'; p.append(args.state)
    if args.like:
        q += ' AND name LIKE ?'; p.append(args.like)
    for j in con.execute(q + ' ORDER BY prio, id', p):
        print(f'{j["id"]:6d} {j["state"]:9s} p{j["prio"]:<6d} {j["key"] or "":8s} a{j["attempts"]} {j["name"]}'
              + (f'  [{j["note"]}]' if j['note'] else ''))


def cmd_cancel(args):
    n = init().execute('UPDATE jobs SET state = "cancelled" WHERE state = "pending" AND name LIKE ?',
                       (args.pattern,)).rowcount
    print(f'{n} jobs cancelled')


def cmd_requeue(args):
    n = init().execute('UPDATE jobs SET state = "pending", attempts = 0, note = NULL '
                       'WHERE state IN ("failed", "cancelled") AND name LIKE ?', (args.pattern,)).rowcount
    print(f'{n} jobs back to pending')


def cmd_prio(args):
    n = init().execute('UPDATE jobs SET prio = ? WHERE state = "pending" AND name LIKE ?',
                       (args.prio, args.pattern)).rowcount
    print(f'{n} jobs changed')


# ---------------------------------------------------------------- worker

def paused(name):
    return os.path.exists(f'{PAUSE_DIR}/{name}')


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, TypeError):
        return False
    except PermissionError:
        return True


def reclaim(con):
    for j in con.execute('SELECT id, name, pid FROM jobs WHERE state = "running"').fetchall():
        if not alive(j['pid']):
            con.execute('UPDATE jobs SET state = "pending", key = NULL, pid = NULL WHERE id = ? AND state = "running"',
                        (j['id'],))
            log(f'reclaimed {j["name"]} (worker {j["pid"]} gone)')


def claim(con, key, allow_score, allow_regrade=False):
    con.execute('BEGIN IMMEDIATE')
    try:
        kinds = '"solve"' + (', "score"' if allow_score else '') + (', "regrade"' if allow_regrade else '')
        j = con.execute(f'SELECT * FROM jobs WHERE state = "pending" AND kind IN ({kinds}) '
                        'ORDER BY prio, id LIMIT 1').fetchone()
        if j is None:
            busy = con.execute('SELECT COUNT(*) FROM jobs WHERE state IN ("pending", "running") '
                               'AND kind != "report"').fetchone()[0]
            if busy == 0:
                j = con.execute('SELECT * FROM jobs WHERE state = "pending" AND kind = "report" '
                                'ORDER BY id LIMIT 1').fetchone()
        if j is not None:
            con.execute('UPDATE jobs SET state = "running", key = ?, pid = ?, started = ?, attempts = attempts + 1 '
                        'WHERE id = ?', (key, os.getpid(), now(), j['id']))
        con.execute('COMMIT')
        return j
    except BaseException:
        con.execute('ROLLBACK')
        raise


def finish(con, job, state, note=None):
    con.execute('UPDATE jobs SET state = ?, finished = ?, note = ? WHERE id = ?', (state, now(), note, job['id']))


class Worker:
    def __init__(self, key, slots):
        self.key, self.slots = key, slots
        self.lock = threading.Lock()
        self.scoring = 0
        self.regrading = 0
        sys.path.insert(0, SOLVER_DIR)
        os.chdir(SOLVER_DIR)
        from dotenv import load_dotenv
        load_dotenv()
        self.client = None

    def load_solver(self):
        """Solver libraries need ~100 MB; loaded with the first solve job only."""
        with self.lock:
            if self.client is not None:
                return
            import openai
            from streaming_client import StreamingClient
            self.rb = baseline_defs()
            self.client = self.make_client(openai, StreamingClient)

    @staticmethod
    def make_client(openai, StreamingClient):
        return StreamingClient(openai.Client(api_key=os.environ['SWISSAI_RESEARCH_API_KEY'],
                                             base_url='https://api.swissai.svc.cscs.ch/v1', max_retries=0))

    def log(self, msg):
        log(msg, f'worker_{self.key}')

    # -- solve: one exam run, same logic as exam_solving.solve_all, then collect into the dataset
    def solve(self, job):
        self.load_solver()
        import copy
        import dataclasses
        from pathlib import Path
        from exam_solving import NATIVE_REASONING_MODELS, NATIVE_TOOL_MODELS
        from pipeline import basic_pipeline, split_tasks_pipeline
        from utils import RunLog
        s = json.loads(job['spec'])
        folder, prefix, variants = self.rb.COURSES[s['course']]
        exam = Path(folder) / f'{s["exam"]}.pdf'
        name = job['name'][6:]
        out = Path('out') / name
        config = copy.deepcopy(variants[s['variant']])
        config.model = self.rb.MODELS[s['model']]
        config.history_reasoning = 'native' if config.model in NATIVE_REASONING_MODELS else 'content'
        config.native_tool_calls = config.model in NATIVE_TOOL_MODELS
        note = None
        if (out / 'final_solution.pdf').exists():
            note = 'existing'
        else:
            if out.exists():
                shutil.rmtree(out)
            out.mkdir(parents=True)
            toc_path = exam.parent / 'tocs' / f'{exam.stem}_toc.json'
            toc = json.loads(toc_path.read_text(encoding='utf-8')) if toc_path.exists() else None
            run_log = RunLog(str(out / 'run_log.jsonl'), name)
            run_log.event('config', stage_name='global', config=dataclasses.asdict(config), pdf=str(exam))
            try:
                if config.use_task_splitting:
                    split_tasks_pipeline(str(exam), str(out), self.client, config, run_log, toc)
                else:
                    basic_pipeline(str(exam), str(out), self.client, config, run_log)
            except Exception:
                run_log.event('fatal', stage_name='global', message=f'Run crashed: \n{traceback.format_exc()}')
                self.log(f'{name}: run crashed\n{traceback.format_exc()}')
            finally:
                run_log.event('finished')
            if not (out / 'final_solution.pdf').exists():
                note = 'no PDF'
        data = COURSE[s['course']][0]
        r = subprocess.run(['flock', f'{LOGDIR}/{data}.lock', SPY, '-B', 'collect_runs.py', str(out),
                            '--dataset', f'{data}/', '--batch', name.split('/')[0]],
                           capture_output=True, text=True)
        if r.returncode:
            self.log(f'{name}: collect failed: {r.stderr[-500:]}')
        return note

    # -- score: one exam of one repeat (all variants and models of that repeat)
    def score(self, job):
        s = json.loads(job['spec'])
        course, r, exam = s['course'], s['repeat'], s['exam']
        data, rubr, prefix = COURSE[course]
        runs = f'{ROOT}/command_line_scoring/runs_{prefix}_r{r}_q'
        lg = open(f'{LOGDIR}/score_{prefix}_r{r}_{exam}.log', 'a')
        lock = f'{LOGDIR}/{data}.lock'
        # an existing bundle is reused (score_all resumes: finished grades are kept); --force only when
        # a solve job of this exam was re-run after scoring (spec force=1, set by after_solve)
        force = ['--force'] if s.get('force') and os.path.exists(f'{runs}/{exam}') else []
        subprocess.run(['flock', lock, PY, 'utils/prepare_scoring.py', '--dataset', f'llm-exam-solving/{data}/',
                        '--rubricgen', rubr, '--out', f'{runs}/', '--exams', exam,
                        '--only-batches', f'{prefix}_r{r}_', *force], cwd=ROOT, stdout=lg, stderr=lg)
        if not os.path.exists(f'{runs}/{exam}/bundle/exam_config.json'):
            return 'nothing to score'
        subprocess.run([PY, 'utils/strip_pdf_links.py', f'{runs}/{exam}/'], cwd=ROOT, stdout=lg, stderr=lg)
        env = dict(os.environ)
        if exam in LOW_DPI_EXAMS:
            env['SWISSAI_PDF_DPI'] = '80'
        ok = False
        for attempt in range(SCORE_ATTEMPTS):
            if attempt:
                time.sleep(90 * attempt)      # HTTP 499/504 from the scoring endpoint come in bursts
            rc = subprocess.run([PY, 'command_line_scoring/score_all.py', '--runs', runs, '--model', SCORING_MODEL,
                                 '--no-compile', '--exams', exam, '--exam-workers', '1', '--workers', str(tuning()['score_workers'])],
                                cwd=ROOT, env=env, stdout=lg, stderr=lg).returncode
            if rc == 0:
                ok = True
                break
        subprocess.run(['flock', lock, PY, 'utils/collect_scores.py', '--work', f'{runs}/',
                        '--dataset', f'llm-exam-solving/{data}/'], cwd=ROOT, stdout=lg, stderr=lg)
        if not ok:
            raise Incomplete(f'scoring incomplete after {SCORE_ATTEMPTS} attempts')
        return None

    # -- regrade: bundles prepared by utils/grader_consistency.py, one answer each; finished grades are kept
    def regrade(self, job):
        s = json.loads(job['spec'])
        runs = f'{ROOT}/command_line_scoring/{s["runs"]}'
        lg = open(f'{LOGDIR}/{job["name"].replace(":", "_")}.log', 'a')
        env = dict(os.environ)
        if s.get('dpi'):
            env['SWISSAI_PDF_DPI'] = str(s['dpi'])
        for attempt in range(SCORE_ATTEMPTS):
            if attempt:
                time.sleep(30 * attempt)
            rc = subprocess.run([PY, 'utils/score_all_threads.py', '--runs', runs, '--model', SCORING_MODEL,
                                 '--no-compile', '--exams', *s['answers'], '--exam-workers', str(tuning()['regrade_workers']), '--workers', '1'],
                                cwd=ROOT, env=env, stdout=lg, stderr=lg).returncode
            if rc == 0:
                return None
        raise Incomplete(f'regrading incomplete after {SCORE_ATTEMPTS} attempts')

    def report(self, job):
        course = json.loads(job['spec'])['course']
        data, rubr, prefix = COURSE[course]
        out = f'evaluation/reports/baselines_{course}_{dt.datetime.now():%Y%m%d-%H%M%S}'
        rc = subprocess.run(['python3', '-B', '-m', 'evaluation', '--dataset', f'llm-exam-solving/{data}',
                             '--rubrics', rubr, '--available-exams', '--output', out], cwd=ROOT,
                            stdout=open(f'{LOGDIR}/report_{course}.log', 'a'), stderr=subprocess.STDOUT).returncode
        return f'{out}/report.md (exit {rc})'

    def after_solve(self, con, job):
        """All solve jobs of the exam/repeat finished -> queue (or re-queue) its score job."""
        grp = job['grp']
        open_ = con.execute('SELECT COUNT(*) FROM jobs WHERE grp = ? AND kind = "solve" '
                            'AND state IN ("pending", "running")', (grp,)).fetchone()[0]
        if open_:
            return
        course, r, exam = grp.split(':')
        name = f'score:{grp}'
        spec = json.dumps(dict(course=course, repeat=int(r), exam=exam))
        cur = con.execute('INSERT OR IGNORE INTO jobs(name, kind, grp, prio, spec, created) VALUES (?, "score", ?, 0, ?, ?)',
                          (name, grp, spec, now()))
        spec = json.dumps(dict(course=course, repeat=int(r), exam=exam, force=1))   # for a re-score
        if cur.rowcount == 0 and job['note'] != 'existing':
            # score job existed already (a solve job was re-run later): score again
            con.execute('UPDATE jobs SET state = "pending", attempts = 0, prio = 0, spec = ? '
                        'WHERE name = ? AND state IN ("done", "failed")', (spec, name))
        self.log(f'queued {name}')

    def slot(self, i):
        con = db()
        while True:
            if paused(self.key):
                time.sleep(30)
                continue
            t = tuning()
            try:
                solving_left = con.execute('SELECT COUNT(*) FROM jobs WHERE kind = "solve" AND state = "pending"').fetchone()[0]
            except sqlite3.OperationalError:
                solving_left = 1
            limit = t['max_score_jobs'] if solving_left else t['max_score_jobs_idle']
            with self.lock:
                allow_score = self.scoring < limit
                allow_regrade = self.regrading < t['max_regrade_jobs']
                if allow_regrade:
                    self.regrading += 1           # reserved here so two slots cannot both claim one
            job = None
            try:
                job = claim(con, self.key, allow_score, allow_regrade)
            except sqlite3.OperationalError as e:
                self.log(f'slot {i}: claim failed ({e}), retrying')
                time.sleep(5)
                continue
            finally:
                if allow_regrade and (job is None or job['kind'] != 'regrade'):
                    with self.lock:
                        self.regrading -= 1
            if job is None:
                time.sleep(20)
                continue
            t0 = now()
            self.log(f'slot {i}: start {job["name"]} (attempt {job["attempts"] + 1})')
            if job['kind'] == 'score':
                with self.lock:
                    self.scoring += 1
            try:
                note = getattr(self, job['kind'])(job)
                finish(con, job, 'done', note)
                job = con.execute('SELECT * FROM jobs WHERE id = ?', (job['id'],)).fetchone()
                if job['kind'] == 'solve':
                    self.after_solve(con, job)
                self.log(f'slot {i}: done {job["name"]} in {(now() - t0) / 60:.1f} min' + (f' [{note}]' if note else ''))
            except Incomplete as e:
                state = 'pending' if job['attempts'] + 1 <= SCORE_REQUEUES else 'failed'
                spec = {k: v for k, v in json.loads(job['spec']).items() if k != 'force'}   # resume, keep grades
                con.execute('UPDATE jobs SET state = ?, prio = ?, finished = ?, note = ?, spec = ? WHERE id = ?',
                            (state, LATE_PRIO, now(), str(e), json.dumps(spec), job['id']))
                self.log(f'slot {i}: {job["name"]}: {e} -> {state} (retried after the solve jobs)')
            except Exception:
                tb = traceback.format_exc()
                state = 'failed' if job['attempts'] + 1 >= MAX_ATTEMPTS else 'pending'
                finish(con, job, state, tb.strip().splitlines()[-1][:200])
                self.log(f'slot {i}: error in {job["name"]} -> {state}\n{tb}')
                if state == 'failed' and job['kind'] == 'solve':
                    self.after_solve(con, con.execute('SELECT * FROM jobs WHERE id = ?', (job['id'],)).fetchone())
            finally:
                if job['kind'] == 'score':
                    with self.lock:
                        self.scoring -= 1
                elif job['kind'] == 'regrade':
                    with self.lock:
                        self.regrading -= 1

    def run(self):
        self.log(f'worker start: key {self.key}, {self.slots} slots, pid {os.getpid()}')
        con = db()
        reclaim(con)
        for i in range(self.slots):
            threading.Thread(target=self.slot, args=(i,), daemon=True).start()
            time.sleep(2)
        while True:
            time.sleep(60)
            try:
                reclaim(con)
            except sqlite3.OperationalError:
                pass


def cmd_worker(args):
    keys = json.load(open(KEYS_FILE))
    if args.key not in keys:
        sys.exit(f'unknown key {args.key}')
    if os.environ.get('SWISSAI_RESEARCH_API_KEY') != keys[args.key]:
        # re-exec so the key is in the process environment (apikey_ctl.py finds workers by it)
        env = dict(os.environ, SWISSAI_RESEARCH_API_KEY=keys[args.key])
        os.execve(SPY, [SPY, '-B', os.path.abspath(__file__), *sys.argv[1:]], env)
    init()
    Worker(args.key, args.slots).run()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('plan'); p.add_argument('plan'); p.set_defaults(f=cmd_plan)
    p = sub.add_parser('status'); p.add_argument('-v', '--verbose', action='store_true'); p.set_defaults(f=cmd_status)
    p = sub.add_parser('list'); p.add_argument('--state'); p.add_argument('--like'); p.set_defaults(f=cmd_list)
    p = sub.add_parser('cancel'); p.add_argument('pattern'); p.set_defaults(f=cmd_cancel)
    p = sub.add_parser('requeue'); p.add_argument('pattern'); p.set_defaults(f=cmd_requeue)
    p = sub.add_parser('prio'); p.add_argument('pattern'); p.add_argument('prio', type=int); p.set_defaults(f=cmd_prio)
    p = sub.add_parser('worker'); p.add_argument('--key', required=True); p.add_argument('--slots', type=int, default=14)
    p.set_defaults(f=cmd_worker)
    args = ap.parse_args()
    args.f(args)


if __name__ == '__main__':
    main()
