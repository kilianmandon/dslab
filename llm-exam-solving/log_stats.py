"""Summarise exam-solving run logs (jsonl).

Usage:
    python log_stats.py runs/**/*.jsonl            # per-run + aggregate summary
    python log_stats.py runs/ --csv out/            # also write tasks.csv / runs.csv
    python log_stats.py runs/ --details             # per-task tables for every run

Works with old logs (no `config` event, model_output stored as a CallResult(...) repr)
and new logs (config event, model_output as dict).
"""
import argparse
import ast
import csv
import hashlib
import json
import math
import re
import statistics
import zlib
import sys
from collections import defaultdict
from pathlib import Path

TOOL_ERR_RE = re.compile(r'Traceback \(most recent call last\)|\[timed out after|\[no output')
BUDGET_MSG = 'Tool budget exhausted'


# ---------------------------------------------------------------- loading

def parse_model_output(mo):
    """dict (new logs) or 'CallResult(response=..., ...)' repr string (old logs) -> dict."""
    if isinstance(mo, dict):
        return mo
    if isinstance(mo, str) and mo.startswith('CallResult('):
        try:
            call = ast.parse(mo, mode='eval').body
            return {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
        except (SyntaxError, ValueError):
            pass
    return {'response': str(mo)}


def load_events(path):
    events = []
    with open(path, encoding='utf-8') as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                print(f'warning: {path}:{i} is not valid json, skipped', file=sys.stderr)
                continue
            if ev.get('kind') == 'llm_call':
                ev['model_output'] = parse_model_output(ev.get('model_output'))
            events.append(ev)
    return events


def text_of(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return ''.join(p.get('text', '') for p in content if isinstance(p, dict))
    return ''


# ---------------------------------------------------------------- exam structure heuristics

TOP_WITH_SUB = re.compile(r'^\s*(?:Aufgabe|Task|Problem)?\s*(\d{1,2})\s*\)?\s*([a-z])\)')
TOP_ALONE = re.compile(r'^\s*(?:(?:Aufgabe|Task|Problem)\s*(\d{1,2})[.:)]?|(\d{1,2})\))\s')
SUB_ALONE = re.compile(r'^\s*([a-z])\)\s')
POINTS = re.compile(r'(\d+(?:[.,]\d+)?)\s*(?:Punkte|Pkt\.?|points?)\b', re.I)
POINT_RANGE = re.compile(r'\d+(?:[.,]\d+)?\s*[–-]\s*\d+(?:[.,]\d+)?\s*(?:Punkte|points)', re.I)


def split_pages(text):
    pages = {}
    for m in re.finditer(r'--- Start of Page (\d+) ---(.*?)--- End of Page \1 ---', text, re.S):
        pages[int(m.group(1))] = m.group(2)
    return pages


def parse_exam(pages):
    """Guess top-level tasks, their subtasks, points and pages from the raw page text.
    Top-level numbers must increase by exactly 1, which filters most false positives."""
    tasks = {}
    cur = None
    for pno in sorted(pages):
        for line in pages[pno].splitlines():
            if POINT_RANGE.search(line) or re.search(r'Notenschl|Gesamtpunkte|grading', line, re.I):
                continue
            n, sub = None, None
            m = TOP_WITH_SUB.match(line)
            if m:
                n, sub = int(m.group(1)), m.group(2).lower()
            else:
                m = TOP_ALONE.match(line)
                if m:
                    n = int(m.group(1) or m.group(2))
                else:
                    m = SUB_ALONE.match(line)
                    if m and cur is not None:
                        sub = m.group(1).lower()
            if n is not None and n != cur:
                if (cur is None and n == 1) or (cur is not None and n == cur + 1):
                    cur = n
                    tasks[cur] = {'subtasks': [], 'points': 0.0, 'pages': set()}
                else:
                    n, sub = None, None  # not a plausible next task, ignore marker
            if cur is None:
                continue
            tasks[cur]['pages'].add(pno)
            if sub and sub not in tasks[cur]['subtasks']:
                tasks[cur]['subtasks'].append(sub)
            for p in POINTS.findall(line):
                tasks[cur]['points'] += float(p.replace(',', '.'))
    return tasks


def parse_points_table(pages):
    """Look for a header row '1 2 3 ... n' followed by a row with n (or n+1, incl. total) numbers."""
    if not pages:
        return None
    lines = [l for l in pages[min(pages)].splitlines() if l.strip()]
    for i, line in enumerate(lines[:-1]):
        ints = [int(x) for x in re.findall(r'\b\d+\b', line)]
        if len(ints) >= 2 and ints == list(range(1, len(ints) + 1)):
            vals = [float(x.replace(',', '.')) for x in re.findall(r'\d+(?:[.,]\d+)?', lines[i + 1])]
            if len(vals) in (len(ints), len(ints) + 1):
                return {k + 1: v for k, v in enumerate(vals[:len(ints)])}
    return None


# ---------------------------------------------------------------- answer checks

ANS_LABEL = re.compile(
    r'(?m)^[#*>\s\-]*(?:Task\s*|Aufgabe\s*)?(\d{1,2})?\s*\(?([a-z])\)'
    r'|^[#*>\s\-]*(?:Task\s*|Aufgabe\s*)?(\d{1,2})([a-z])\b')
NUM = re.compile(r'\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?')
DE_WORDS = re.compile(r'\b(der|die|das|und|ist|nicht|mit|wird|eine|von)\b', re.I)
EN_WORDS = re.compile(r'\b(the|and|is|not|with|which|of|this|that|from)\b', re.I)


def answer_labels(text, task_num):
    own, foreign = set(), set()
    for m in ANS_LABEL.finditer(text):
        num, letter = (m.group(1), m.group(2)) if m.group(2) else (m.group(3), m.group(4))
        if num and int(num) != task_num:
            foreign.add(f'{num}{letter}')
        else:
            own.add(letter)
    return own, foreign


def numbers(text):
    """{value: significant digits as written}. Bare small integers are skipped."""
    out = {}
    for s in NUM.findall(text):
        s = s.replace(',', '.')
        try:
            v = float(s)
        except ValueError:
            continue
        if v >= 10 or '.' in s or 'e' in s.lower():
            mant = re.split('[eE]', s)[0].replace('.', '').lstrip('0')
            out[v] = max(out.get(v, 0), len(mant) or 1)
    return out


def _round_sig(x, sig):
    if x == 0:
        return 0.0
    return round(x, sig - 1 - int(math.floor(math.log10(abs(x)))))


def new_numbers(answer, source):
    """Numbers in the answer that are neither in the source nor a rounding of a source number
    (5.88 matches 5.877121..., 4.92e-4 matches 0.000492307...)."""
    src = list(numbers(source))
    new = []
    for v, sig in numbers(answer).items():
        if any(math.isclose(v, x, rel_tol=1e-6) or
               math.isclose(v, _round_sig(x, sig), rel_tol=1e-9) or
               math.isclose(v, _round_sig(x, max(1, sig - 1)), rel_tol=0.05 * 10 ** -(sig - 2))
               for x in src):
            continue
        new.append(v)
    return sorted(new)


def degeneration(text):
    """Heuristics for broken generations: highly repetitive text compresses extremely well,
    and garbage often switches script (Hangul/CJK/Arabic in a German/English exam)."""
    if len(text) < 500:
        return None, None
    ratio = len(zlib.compress(text.encode())) / len(text.encode())
    foreign = sum(1 for ch in text if '\u0600' <= ch <= '\u06ff' or '\u3040' <= ch <= '\u9fff'
                  or '\uac00' <= ch <= '\ud7af') / len(text)
    return round(ratio, 3), round(foreign, 3)


def language(text):
    de, en = len(DE_WORDS.findall(text)), len(EN_WORDS.findall(text))
    if de + en < 5:
        return '?'
    return 'de' if de > en else 'en'


# ---------------------------------------------------------------- per-run analysis

def normalize_toc(toc):
    """TOC as a list of {'task_name', 'pages'} dicts, whatever shape the model produced:
    a list, {'tasks': [...]}, a single task dict, or {'Task 1: ...': [pages], ...}."""
    if isinstance(toc, dict):
        lists = [v for v in toc.values() if isinstance(v, list) and v and all(isinstance(x, dict) for x in v)]
        if lists:
            toc = lists[0]
        elif 'task_name' in toc or 'task' in toc:
            toc = [toc]
        else:
            toc = [{'task_name': str(k), 'pages': v} for k, v in toc.items()]
    if not isinstance(toc, list):
        return []
    out = []
    for t in toc:
        if isinstance(t, dict):
            out.append({'task_name': str(t.get('task_name') or t.get('task') or t.get('name') or '?'),
                        'pages': t.get('pages')})
        else:
            out.append({'task_name': str(t), 'pages': None})
    return out


STAGE_RE = re.compile(r'^(task_solving|solution_formatting|pdf_formatting)_(\d+)(?:_turn_(\d+))?')


def analyse_run(path, label=None, meta=None):
    meta = meta or {}
    events = load_events(path)
    run = {'file': str(path)}
    cfg_ev = next((e for e in events if e.get('kind') == 'config'), None) or {}
    config = cfg_ev.get('config') or {}
    calls = [e for e in events if e.get('kind') == 'llm_call']

    # identity
    toc_call = next((c for c in calls if str(c.get('stage_name', '')).startswith('toc_extraction')), None)
    exam_text = ''
    system_prompts = set()
    if toc_call:
        exam_text = ''.join(text_of(m.get('content')) for m in toc_call['query'] if m.get('role') == 'user')
    for c in calls:
        if str(c.get('stage_name', '')).startswith('task_solving'):
            system_prompts |= {text_of(m.get('content')) for m in c['query'] if m.get('role') == 'system'}
    run['setup'] = meta.get('setup', '-')
    run['model_id'] = config.get('model', '-')
    run['model'] = meta.get('model') or config.get('model') or label or Path(path).parent.name
    tool_flag = next((config[k] for k in ('use_code_tool', 'use_coding') if k in config), None)
    if tool_flag is not None:
        run['condition'] = 'tool' if tool_flag else 'no_tool'
    else:
        run['condition'] = 'tool' if any('<run_python>' in s for s in system_prompts) else 'no_tool'
    run['exam'] = meta.get('exam') or config.get('exam') or config.get('exam_pdf') or cfg_ev.get('pdf') or (
        'sha:' + hashlib.sha1(exam_text[:2000].encode()).hexdigest()[:8] if exam_text else '?')
    run['has_config'] = bool(config)

    # exam structure
    pages = split_pages(exam_text)
    parsed = parse_exam(pages)
    table = parse_points_table(pages)
    toc = next((e.get('toc') for e in events if e.get('kind') == 'log' and e.get('toc')), None) or []
    toc_fmt = next((c for c in calls if str(c.get('stage_name', '')).startswith('toc_') and
                    'formatting' in c['stage_name']), None)
    if not toc and toc_fmt:
        resp = toc_fmt['model_output'].get('response', '')
        m = re.search(r'```(?:json)?\s*(.*?)```', resp, re.S)
        try:
            toc = json.loads(m.group(1) if m else resp)
        except (json.JSONDecodeError, TypeError):
            toc = []
    toc = normalize_toc(toc)
    run['toc_tasks'] = len(toc)
    run['parsed_tasks'] = len(parsed)
    run['table_tasks'] = len(table) if table else None
    expected = run['table_tasks'] or run['parsed_tasks']
    run['toc_ok'] = (run['toc_tasks'] == expected) if expected else None
    run['points_mismatch'] = ({n: (parsed.get(n, {}).get('points'), p) for n, p in table.items()
                               if not math.isclose(parsed.get(n, {}).get('points', -1), p)}
                              if table else None)

    # group events per task index
    per_task = defaultdict(lambda: {'solve': [], 'fmt': [], 'tools': [], 'pdf_errors': None, 'failed': None})
    for e in events:
        m = STAGE_RE.match(str(e.get('stage_name', '')))
        if not m:
            continue
        kind, idx = m.group(1), int(m.group(2))
        t = per_task[idx]
        if e.get('kind') == 'llm_call':
            (t['solve'] if kind == 'task_solving' else t['fmt']).append(e)
        elif e.get('kind') == 'tool_call':
            t['tools'].append(e)
        elif e.get('kind') == 'task_failed':
            t['failed'] = e.get('error')
        elif e.get('kind') == 'log' and kind == 'pdf_formatting':
            ne = e.get('n_errors')
            if isinstance(ne, list):
                ne = ne[0] if ne else None
            try:
                t['pdf_errors'] = int(ne)
            except (TypeError, ValueError):
                t['pdf_errors'] = ne

    tasks = []
    for idx in sorted(set(per_task) | set(range(len(toc)))):
        t = per_task[idx]
        name = toc[idx].get('task_name', '?') if idx < len(toc) else '?'
        m = re.search(r'\d+', name)
        task_num = int(m.group()) if m else idx + 1
        solve_outs = [c['model_output'] for c in t['solve']]
        fmt_out = t['fmt'][-1]['model_output'] if t['fmt'] else {}
        transcript = '\n'.join(o.get('response', '') for o in solve_outs) + '\n' + \
                     '\n'.join(str(x.get('tool_output', '')) for x in t['tools'])
        final = fmt_out.get('response', '')
        all_outs = solve_outs + ([fmt_out] if fmt_out else [])

        def tsum(key):
            vals = [(o.get('usage') or {}).get(key) for o in all_outs]
            vals = [v for v in vals if v is not None]
            return sum(vals) if vals else None

        starts = [o['t_start'] for o in all_outs if o.get('t_start')]
        ends = [o['t_end'] for o in all_outs if o.get('t_end')]
        think_times = [o['t_thinking_end'] - o['t_start'] for o in solve_outs
                       if o.get('t_thinking_end') and o.get('t_start')]
        last_solve_user = text_of(t['solve'][-1]['query'][-1].get('content')) if t['solve'] else ''

        exp_subs = parsed.get(task_num, {}).get('subtasks', [])
        own, foreign = answer_labels(final, task_num)
        nn = new_numbers(final, transcript) if final else []
        solve_text = '\n'.join(o.get('response', '') for o in solve_outs)
        compress_ratio, foreign_script = degeneration(solve_text)

        tasks.append({
            'setup': run['setup'], 'model': run['model'], 'condition': run['condition'], 'exam': run['exam'], 'file': str(path),
            'task_idx': idx, 'task_name': name,
            'failed': t['failed'] is not None, 'error': t['failed'],
            'turns': len(t['solve']),
            'tool_calls': len(t['tools']),
            'tool_errors': sum(bool(TOOL_ERR_RE.search(str(x.get('tool_output', '')))) for x in t['tools']),
            'mean_code_lines': (statistics.mean(len(str(x.get('tool_input', '')).strip().splitlines())
                                                for x in t['tools']) if t['tools'] else None),
            'budget_hit': BUDGET_MSG in last_solve_user,
            'fabricated_output': any('<output>' in o.get('response', '') for o in solve_outs),
            'tag_in_reasoning_only': any('<run_python>' in (o.get('thinking') or '') and
                                         '<run_python>' not in o.get('response', '') for o in solve_outs),
            'finish_reasons': ','.join(sorted({o.get('finish_reason') or '?' for o in all_outs})),
            'empty_response': any(not o.get('response', '').strip() for o in solve_outs),
            'wall_s': round(max(ends) - min(starts), 1) if starts and ends else None,
            'max_call_s': round(max((o['t_end'] - o['t_start'] for o in all_outs
                                     if o.get('t_end') and o.get('t_start')), default=0), 1) or None,
            'cut_stream': any(o.get('usage') is None and o.get('t_end') and o.get('t_start') and
                              o['t_end'] - o['t_start'] > 60 for o in all_outs),
            'think_s': round(sum(think_times), 1) if think_times else None,
            'prompt_tokens': tsum('prompt_tokens'),
            'completion_tokens': tsum('completion_tokens'),
            'answer_chars': len(final),
            'expected_subtasks': ''.join(exp_subs),
            'missing_subtasks': ''.join(s for s in exp_subs if s not in own),
            'foreign_subtasks': ','.join(sorted(foreign)),
            'formatter_new_numbers': len(nn),
            'formatter_new_examples': ','.join(f'{v:g}' for v in nn[:5]),
            'answer_lang': language(final),
            'compress_ratio': compress_ratio,
            'foreign_script': foreign_script,
            'degenerate': (compress_ratio is not None and compress_ratio < 0.1) or
                          (foreign_script is not None and foreign_script > 0.05),
            'no_usage': any(o.get('usage') is None for o in all_outs),
            'pdf_errors': t['pdf_errors'],
        })
    run['tasks'] = tasks
    run['failed_tasks'] = sum(t['failed'] for t in tasks)
    return run


# ---------------------------------------------------------------- reporting

def fmt(v):
    if v is None:
        return '-'
    if isinstance(v, bool):
        return 'y' if v else ''
    if isinstance(v, float):
        return f'{v:.2f}'
    return str(v)


def print_table(rows, cols):
    widths = [max(len(c), *(len(fmt(r.get(c))) for r in rows)) for c in cols]
    print('  '.join(c.ljust(w) for c, w in zip(cols, widths)))
    for r in rows:
        print('  '.join(fmt(r.get(c)).ljust(w) for c, w in zip(cols, widths)))


def mean_of(rows, key):
    vals = [r[key] for r in rows if isinstance(r.get(key), (int, float)) and not isinstance(r.get(key), bool)]
    return statistics.mean(vals) if vals else None


def rate(rows, key):
    return sum(bool(r.get(key)) for r in rows) / len(rows) if rows else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('paths', nargs='+', help='jsonl files or directories')
    ap.add_argument('--label', help='model label for logs without a config event or folder layout')
    ap.add_argument('--layout', default='setup/model/exam',
                    help='meaning of the folders above each log, relative to the given root '
                         '(default: setup/model/exam, i.e. out/<setup>/<model>/<exam>/run_log.jsonl)')
    ap.add_argument('--by-exam', action='store_true', help='also aggregate per exam')
    ap.add_argument('--details', action='store_true', help='print per-task table for every run')
    ap.add_argument('--csv', help='directory to write runs.csv and tasks.csv')
    args = ap.parse_args()

    layout = [x for x in args.layout.split('/') if x]
    files = []  # (path, meta)
    for p in map(Path, args.paths):
        if p.is_dir():
            for f in sorted(p.rglob('*.jsonl')):
                dirs = f.relative_to(p).parent.parts
                # match layout against the folders directly above the log file
                meta = dict(zip(reversed(layout), reversed(dirs)))
                if 'setup' in layout and 'setup' not in meta:
                    meta['setup'] = p.resolve().name  # pointed directly at out/<setup>
                files.append((f, meta))
        else:
            files.append((p, {}))
    runs = []
    for f, meta in files:
        try:
            runs.append(analyse_run(f, args.label, meta))
        except Exception as e:
            print(f'warning: could not analyse {f}: {type(e).__name__}: {e}', file=sys.stderr)
    if not runs:
        sys.exit('no .jsonl logs found')
    all_tasks = [t for r in runs for t in r['tasks']]

    print('=== runs ===')
    print_table(runs, ['setup', 'model', 'model_id', 'condition', 'exam', 'has_config', 'toc_tasks', 'parsed_tasks',
                       'table_tasks', 'toc_ok', 'failed_tasks'])
    for r in runs:
        if r['points_mismatch']:
            print(f"  points mismatch in {r['file']} (task: parsed, table): {r['points_mismatch']}")

    task_cols = ['task_idx', 'turns', 'tool_calls', 'tool_errors', 'mean_code_lines', 'budget_hit',
                 'fabricated_output', 'tag_in_reasoning_only', 'finish_reasons', 'wall_s', 'think_s',
                 'prompt_tokens', 'completion_tokens', 'expected_subtasks', 'missing_subtasks',
                 'foreign_subtasks', 'formatter_new_numbers', 'formatter_new_examples', 'answer_lang',
                 'pdf_errors', 'failed']
    if args.details:
        for r in runs:
            print(f"\n=== {r['file']}  ({r['model']}, {r['condition']}) ===")
            print_table(r['tasks'], task_cols)

    groups = defaultdict(list)
    for t in all_tasks:
        groups[(t['setup'], t['model'], t['condition'])].append(t)
    agg = []
    for (setup, model, cond), rows in sorted(groups.items()):
        ok = [t for t in rows if not t['failed']]
        agg.append({
            'setup': setup, 'model': model, 'condition': cond,
            'runs': len({t['file'] for t in rows}), 'tasks': len(rows),
            'toc_ok': (lambda rs: sum(bool(r['toc_ok']) for r in rs) / len(rs) if rs else None)(
                [r for r in runs if (r['setup'], r['model'], r['condition']) == (setup, model, cond)
                 and r['toc_ok'] is not None]),
            'fail_rate': rate(rows, 'failed'),
            'tasks_w_tool': (sum(t['tool_calls'] > 0 for t in rows) / len(rows)),
            'calls/task': mean_of(rows, 'tool_calls'),
            'err/call': (sum(t['tool_errors'] for t in rows) / max(1, sum(t['tool_calls'] for t in rows))),
            'budget_hit': rate(rows, 'budget_hit'),
            'fabricated': rate(rows, 'fabricated_output'),
            'length_cut': sum('length' in t['finish_reasons'] for t in rows) / len(rows),
            'wall_s': mean_of(rows, 'wall_s'),
            'prompt_tok': mean_of(rows, 'prompt_tokens'),
            'compl_tok': mean_of(rows, 'completion_tokens'),
            'cut_stream': rate(rows, 'cut_stream'),
            'missing_sub*': rate(ok, 'missing_subtasks'),
            'foreign_sub': rate(rows, 'foreign_subtasks'),
            'fmt_new_nums*': mean_of(ok, 'formatter_new_numbers'),
            'degenerate*': rate(ok, 'degenerate'),
            'no_usage': rate(rows, 'no_usage'),
        })
    print('\n=== aggregate per setup x model (rates are fractions of tasks; * = over non-failed tasks only) ===')
    print_table(agg, list(agg[0].keys()) if agg else [])

    errs = defaultdict(lambda: defaultdict(int))
    for t in all_tasks:
        if t['failed']:
            msg = re.sub(r'\d+(\.\d+)?', 'N', str(t['error']))[:90]
            errs[(t['setup'], t['model'])][msg] += 1
    if errs:
        print('\n=== task failures by error message (numbers replaced by N) ===')
        for key in sorted(errs):
            print(f'{key[0]} / {key[1]}:')
            for msg, n in sorted(errs[key].items(), key=lambda kv: -kv[1])[:6]:
                print(f'  {n:4d}  {msg}')

    if args.by_exam:
        by_exam = defaultdict(list)
        for t in all_tasks:
            by_exam[(t['exam'], t['setup'], t['model'])].append(t)
        rows = [{'exam': e, 'setup': s, 'model': m, 'tasks': len(r),
                 'failed': sum(x['failed'] for x in r),
                 'degenerate': sum(bool(x['degenerate']) for x in r),
                 'tool_calls': sum(x['tool_calls'] for x in r),
                 'missing_sub': sum(bool(x['missing_subtasks']) for x in r),
                 'wall_s': mean_of(r, 'wall_s')}
                for (e, s, m), r in sorted(by_exam.items())]
        print('\n=== per exam ===')
        print_table(rows, list(rows[0].keys()))

    if args.csv:
        out = Path(args.csv)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / 'tasks.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(all_tasks[0].keys()) if all_tasks else [])
            w.writeheader(); w.writerows(all_tasks)
        with open(out / 'runs.csv', 'w', newline='') as f:
            keys = [k for k in runs[0] if k != 'tasks'] if runs else []
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader(); w.writerows([{k: r[k] for k in keys} for r in runs])
        print(f'\nwrote {out / "tasks.csv"} and {out / "runs.csv"}')


if __name__ == '__main__':
    main()