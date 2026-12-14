"""Mine a cheat sheet that helps a weaker solver (Apertus), judged by a stronger model (GLM).

No rubric scoring in the loop. Retrieval is per subpart, exactly as in pipeline.solve(). Per round:
  Phase A, every training problem P (one TOC entry), in parallel:
    1. The solver answers P with the current sheet (whole problem, as in the pipeline).
    2. The miner (GLM) sees P's question pages, master solution and the answer and proposes up to
       MAX_EDITS edits (add / update / delete general entries).
    3. Leakage filter: edits that copy long passages of P's text or its result numbers are dropped.
    4. The judge scores the answer 0-10 (progress curve).
  Phase B, every proposal from P - evaluated on SUBPARTS OF OTHER EXAMS:
    5. Affected units: subparts of other training exams whose retrieved entries change with the
       candidate sheet (and include an edited entry). Up to N_UNITS are sampled; none -> not kept.
    6. Per unit and seed (SEEDS): the solver answers only that subpart (problem intro + subpart)
       with the entries retrieved for it, once with the current sheet (cached) and once with the
       candidate sheet; the judge compares the two blind (A/B order alternates by seed) against
       the master answer of that subpart. Kept if wins - losses >= --accept-net.
  Null calibration: N_NULL fake proposals compare the current sheet with itself (different seeds)
  in the same way; their acceptance rate estimates how often noise alone passes the test.
Accepted edits are merged at the end of the round.

Afterwards the final sheet is evaluated on unseen exams with the normal pipeline and rubric
scoring (`run` command), comparing runs with and without the sheet.

Usage (from llm-exam-solving/):
  .venv/bin/python -B cheatsheet_miner.py mine --name mine-v1 --rounds 3 --dry-run
  .venv/bin/python -B cheatsheet_miner.py mine --name mine-v1 --rounds 3
  .venv/bin/python -B cheatsheet_miner.py mine --name mine-v1 --rounds 2 --resume   # adds rounds
  .venv/bin/python -B cheatsheet_miner.py run --sheet out/cheatsheet_mining/mine-v1/sheet_final.json \
      --exam ac_praktikum_2016_S --exam ac_praktikum_2016_W --name cs-apertus-v1
"""
import argparse
import copy
import json
import os
import random
import re
import threading
import time
import traceback
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pymupdf

import cheatsheet
from subpart_retrieval import subpart_queries
from subtask_splitter import split_problem
from utils import RunConfig, RunLog

HERE = Path(__file__).resolve().parent
OUT_ROOT = HERE / "out" / "cheatsheet_mining"
RUBRICS = HERE.parent / "rubric-generation" / "out" / "rubrics"
COURSE = "ac_praktikum"
SOLVER = "CSCS-Inference/swiss-ai/Apertus-v1.5-70B-thinking"
MINER = "CSCS-Inference/zai-org/GLM-5.3-Flash"
TRAIN = tuple(f"ac_praktikum_{y}_{s}" for y in (2010, 2011, 2012, 2013) for s in "SW")
MAX_EDITS = 3
N_UNITS = 3
SEEDS = (11, 22, 33)
N_NULL = 6
MAX_INTRO_CHARS = 2000

# ------------------------------------------------------------------ prompts

MINER_SYSTEM = """You maintain a cheat sheet for a weaker model (the "solver") that takes written chemistry exams \
(inorganic/analytical lab course, German). For each exam problem the solver automatically receives the few \
cheat-sheet entries whose keywords best match the problem text. Your goal: entries that make similar problems \
on FUTURE, UNSEEN exams easier to solve - facts, reactions, formulas, standard procedures, typical pitfalls."""

MINER_TASK = """Above: the exam problem (question pages), the official master solution, the solver's answer, \
and the cheat-sheet entries the solver received for this problem.

1. Compare the solver's answer with the master solution. What knowledge or method was missing or wrong?
2. Decide whether cheat-sheet entries would have helped. Not every failure is fixable by notes \
(e.g. misreading the question); then propose no edits.
3. Propose at most {max_edits} edits.

Rules for entries:
- GENERAL and reusable: write the underlying rule, reaction type, formula or procedure, so it helps on other \
exams with the same topic. Your edits are tested ONLY on problems from OTHER exams that retrieve them; they are \
kept only if they improve the solver's answers there. Never copy this problem's wording, numbers, results or \
answer text; no "in this problem", no "problem type: ..." restating this question.
- Concise: at most {max_chars} characters of content; write equations and formulas explicitly.
- keywords: 6-15 search terms in GERMAN and English, as they would appear in an exam question on this topic \
(e.g. "Fällungstitration", "Mohr", "Löslichkeitsprodukt", "solubility product"). Retrieval is keyword-based.
- Prefer updating an existing entry (by id) over adding a near-duplicate; delete entries that are wrong.

Answer with JSON only:
{{"assessment": "<2-4 sentences: what the solver got wrong or missed>",
 "edits": [{{"op": "add", "title": "...", "keywords": ["..."], "content": "..."}},
           {{"op": "update", "id": "e0003", "title": "...", "keywords": ["..."], "content": "..."}},
           {{"op": "delete", "id": "e0005"}}]}}"""

JUDGE_SYSTEM = """You grade answers to a chemistry exam problem against the official master solution."""

JUDGE_TASK = """Above: the exam problem, the master solution, and two answers A and B to the same problem.

Compare A and B for correctness and completeness relative to the master solution (all subparts; reactions, \
calculations, final values, reasoning). Ignore length, style and formatting. Then give each answer a quality \
score from 0 (useless) to 10 (as good as the master solution).

Answer with JSON only:
{"better": "A" | "B" | "tie", "score_A": <0-10>, "score_B": <0-10>, "reason": "<1-3 sentences>"}"""

JUDGE_UNIT_TASK = """Above: one subpart of an exam problem (with the problem introduction), the official master \
answer for this subpart, and two answers A and B to it.

Compare A and B for correctness and completeness relative to the master answer (reactions, calculations, \
final values, reasoning). Judge only this subpart; ignore anything the answers say about other subparts, and \
ignore length, style and formatting.

Answer with JSON only:
{"better": "A" | "B" | "tie", "reason": "<1-2 sentences>"}"""

# ------------------------------------------------------------------ data


def page_content(pdf, pages, label, image_dir, use_images=True, dpi=110):
    """Text (+ images) of 1-based pages of a PDF, as chat content items."""
    from pipeline import build_pdf_content, preprocess_pdf
    image_dir = Path(image_dir)
    if not (image_dir / "page_001.png").exists():
        preprocess_pdf(pdf, image_dir, dpi=dpi)
    with pymupdf.open(pdf) as doc:
        loaded = [{"text": p.get_text("text", sort=True), "image": str(image_dir / f"page_{i:03d}.png")}
                  for i, p in enumerate(doc, 1)]
    items = build_pdf_content(loaded, use_images=use_images, pages_subset=pages)
    return [{"type": "text", "text": f"===== {label} ====="}] + items


def load_problems(exams, work):
    """One entry per TOC problem: question pages (exam PDF) and master-solution pages (rubric source)."""
    problems = []
    for exam in exams:
        exam_pdf = HERE / "exams" / COURSE / f"{exam}.pdf"
        toc = json.loads((HERE / "exams" / COURSE / "tocs" / f"{exam}_toc.json").read_text(encoding="utf-8"))
        run = RUBRICS / COURSE / f"{exam}_solution"
        plan = json.loads((run / "internal/checkpoints/plan.json").read_text(encoding="utf-8"))
        if len(plan["problems"]) != len(toc):
            raise ValueError(f"{exam}: TOC and rubric plan disagree on the number of problems")
        with pymupdf.open(exam_pdf) as doc:
            exam_texts = [p.get_text("text", sort=True) for p in doc]
        with pymupdf.open(run / "bundle/Sources/solutions.pdf") as doc:
            sol_texts = [p.get_text("text", sort=True) for p in doc]
        numbers = [int(re.match(r"\d+", p["problem_id"]).group()) for p in plan["problems"]]
        for idx, (task, prob) in enumerate(zip(toc, plan["problems"])):
            sol_pages = sorted(set(prob["solution_pages"]) | set(prob["exam_pages"]))
            n, nxt = numbers[idx], (numbers[idx + 1] if idx + 1 < len(numbers) else None)
            ex = split_problem(list(enumerate(exam_texts, 1)), n, nxt)
            so = split_problem(list(enumerate(sol_texts, 1)), n, nxt)
            queries = dict(subpart_queries(task["task_name"], [(p, exam_texts[p - 1]) for p in task["pages"]]))
            answers = {part["label"]: part["text"] for part in so["parts"]}
            intro = ex["intro"][:MAX_INTRO_CHARS]
            units = [{"key": f"{exam}/P{prob['problem_id']}{part['label']}", "exam": exam, "label": part["label"],
                      "task_name": task["task_name"], "query": queries[part["label"]],
                      "question": f"{intro}\n\n{part['label']}) {part['text']}".strip(),
                      "answer": answers[part["label"]]}
                     for part in ex["parts"] if part["label"] in answers and part["label"] in queries]
            problems.append({"key": f"{exam}/P{prob['problem_id']}", "exam": exam, "idx": idx, "task": task, "units": units,
                             "queries": subpart_queries(task["task_name"], [(p, exam_texts[p - 1]) for p in task["pages"]]),
                             "question_text": "\n".join(exam_texts[p - 1] for p in task["pages"]),
                             "solution_text": "\n".join(sol_texts[p - 1] for p in sol_pages if p <= len(sol_texts)),
                             "exam_pdf": str(exam_pdf), "solution_pdf": str(run / "bundle/Sources/solutions.pdf"),
                             "solution_pages": sorted(set(prob["solution_pages"]) | set(prob["exam_pages"])),
                             "image_dir": str(work / "pages" / exam), "sol_image_dir": str(work / "pages" / f"{exam}_solution")})
    return problems


def parse_json(text):
    """Last top-level JSON object in a model response (tolerates code fences and prose)."""
    text = text.strip()
    fence = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidates = fence[::-1] + [text[text.find("{"): text.rfind("}") + 1]]
    for c in candidates:
        try:
            return json.loads(c)
        except (json.JSONDecodeError, ValueError):
            continue
    raise ValueError(f"no JSON object in response: {text[:300]!r}")


# ------------------------------------------------------------------ sheet edits


def apply_edits(sheet, edits, next_id, origin):
    """Return (new sheet, next_id, applied edits). Invalid edits are dropped, never fatal."""
    sheet = copy.deepcopy(sheet)
    by_id = {e["id"]: e for e in sheet["entries"]}
    applied = []
    for e in edits[:MAX_EDITS]:
        op = e.get("op")
        content = str(e.get("content", "")).strip()[:cheatsheet.MAX_CONTENT_CHARS]
        keywords = [str(k).strip() for k in e.get("keywords", []) if str(k).strip()][:20]
        if op == "add" and str(e.get("title", "")).strip() and content:
            entry = {"id": f"e{next_id:04d}", "title": str(e["title"]).strip(), "keywords": keywords,
                     "content": content, "origin": origin}
            next_id += 1
            sheet["entries"].append(entry)
            applied.append({"op": "add", "id": entry["id"], "title": entry["title"]})
        elif op == "update" and e.get("id") in by_id:
            target = by_id[e["id"]]
            if str(e.get("title", "")).strip():
                target["title"] = str(e["title"]).strip()
            if keywords:
                target["keywords"] = keywords
            if content:
                target["content"] = content
            target.setdefault("history", []).append(origin)
            applied.append({"op": "update", "id": e["id"], "title": target["title"]})
        elif op == "delete" and e.get("id") in by_id:
            sheet["entries"] = [x for x in sheet["entries"] if x["id"] != e["id"]]
            by_id.pop(e["id"])
            applied.append({"op": "delete", "id": e["id"]})
    return sheet, next_id, applied


# ------------------------------------------------------------------ leakage filter

LEAK_NGRAM = 10


def _words(text):
    return re.findall(r"\w+", text.lower())


def _numbers(text):
    return {n.replace(",", ".") for n in re.findall(r"\d+[.,]\d+|\d{3,}", text)}


def leak_reason(edit, problem, common_numbers=frozenset()):
    """Why an edit is problem-specific (None if it looks general): it repeats a run of
    LEAK_NGRAM words from the question or master solution, or at least two numbers that occur in
    the master solution but not in the question (i.e. results). common_numbers (e.g. constants and
    molar masses that occur in several exams) never count as results."""
    if edit.get("op") == "delete":
        return None
    text = f"{edit.get('title', '')}\n{edit.get('content', '')}"
    w = _words(text)
    source = _words(problem["question_text"] + "\n" + problem["solution_text"])
    grams = {tuple(source[i:i + LEAK_NGRAM]) for i in range(len(source) - LEAK_NGRAM + 1)}
    for i in range(len(w) - LEAK_NGRAM + 1):
        if tuple(w[i:i + LEAK_NGRAM]) in grams:
            return f"copies text: {' '.join(w[i:i + LEAK_NGRAM])!r}"
    results = (_numbers(problem["solution_text"]) - _numbers(problem["question_text"]) - common_numbers) & _numbers(text)
    if len(results) >= 2:
        return f"contains result numbers {sorted(results)}"
    return None


# ------------------------------------------------------------------ miner


class Miner:
    def __init__(self, args, client, work, judge_client=None):
        self.args, self.client, self.work = args, client, work
        self.judge_client = judge_client or client   # separate client = separate client-side rate limit
        self.cache, self.cache_lock = {}, threading.Lock()
        self.log = RunLog(work / "miner_log.jsonl", args.name)
        self.lock = threading.Lock()
        from exam_solving import NATIVE_REASONING_MODELS, NATIVE_TOOL_MODELS
        self.solver_cfg = RunConfig(model=args.solver, use_images=args.solver_images,
                                    cheatsheet_top_k=args.top_k, cheatsheet_per_query=args.per_query,
                                    native_tool_calls=args.solver in NATIVE_TOOL_MODELS,
                                    history_reasoning="native" if args.solver in NATIVE_REASONING_MODELS else "content")
        self.miner_cfg = RunConfig(model=args.miner, reasoning_effort=args.miner_effort,
                                   native_tool_calls=args.miner in NATIVE_TOOL_MODELS,
                                   history_reasoning="native" if args.miner in NATIVE_REASONING_MODELS else "content")

    # -- model calls
    def solve(self, problem, sheet_path, tag):
        from pipeline import build_pdf_content, preprocess_pdf, solve
        image_dir = Path(problem["image_dir"])
        if not (image_dir / "page_001.png").exists():
            with self.lock:
                if not (image_dir / "page_001.png").exists():
                    preprocess_pdf(problem["exam_pdf"], image_dir)
        with pymupdf.open(problem["exam_pdf"]) as doc:
            pages = [{"text": p.get_text("text", sort=True), "image": str(image_dir / f"page_{i:03d}.png")}
                     for i, p in enumerate(doc, 1)]
        cfg = replace(self.solver_cfg, cheatsheet_file=str(sheet_path) if sheet_path else None, seed=SEEDS[0])
        out_dir = self.work / "solver_artifacts" / tag
        return solve(pages, problem["task"], problem["idx"], self.client, cfg, self.log, out_dir=str(out_dir))

    def ask(self, system, content, stage):
        from code_execution import stream_with_recovery
        messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
        for attempt in range(2):
            resp = stream_with_recovery(self.judge_client, self.miner_cfg, messages, f"{stage}" + (f"_retry{attempt}" if attempt else ""),
                                        self.log, timeout=1200)
            try:
                return parse_json(resp.response)
            except ValueError:
                if attempt:
                    raise

    def context(self, problem):
        q = page_content(problem["exam_pdf"], problem["task"]["pages"], f"EXAM PROBLEM: {problem['task']['task_name']}",
                         problem["image_dir"], use_images=True)
        s = page_content(problem["solution_pdf"], problem["solution_pages"], "MASTER SOLUTION (official)",
                         problem["sol_image_dir"], use_images=True)
        return q + s

    def judge(self, problem, ctx, old, new, stage):
        """Two blind comparisons with swapped order. Returns (net, old_score, new_score, verdicts)."""
        net, scores_old, scores_new, verdicts = 0, [], [], []
        for order in ("old_first", "new_first"):
            a, b = (old, new) if order == "old_first" else (new, old)
            content = ctx + [{"type": "text", "text": f"===== ANSWER A =====\n{a}"},
                             {"type": "text", "text": f"===== ANSWER B =====\n{b}"},
                             {"type": "text", "text": JUDGE_TASK}]
            v = self.ask(JUDGE_SYSTEM, content, f"{stage}_judge_{order}")
            new_label = "B" if order == "old_first" else "A"
            better = str(v.get("better", "tie")).strip().upper()
            net += 1 if better == new_label else 0 if better == "TIE" else -1
            sa, sb = float(v.get("score_A", 0)), float(v.get("score_B", 0))
            scores_new.append(sb if new_label == "B" else sa)
            scores_old.append(sa if new_label == "B" else sb)
            verdicts.append({"order": order, **v})
        return net, sum(scores_old) / 2, sum(scores_new) / 2, verdicts

    def retrieved(self, sheet, problem):
        return cheatsheet.retrieve_subparts(sheet, problem["queries"], self.args.per_query, self.args.top_k)

    # -- phase A: base answer, proposal, leakage filter, progress score
    def propose(self, rnd, problem, sheet, sheet_path, next_id):
        key, stage = problem["key"], f"r{rnd:02d}_{problem['key'].replace('/', '_')}"
        rec = {"round": rnd, "problem": key}
        try:
            old = self.solve(problem, sheet_path, f"{stage}_base")
            rec["base_answer"] = old
            ctx = self.context(problem)
            shown = [{"id": e["id"], "title": e["title"], "keywords": e.get("keywords", []), "content": e["content"]}
                     for _, e, _ in self.retrieved(sheet, problem)]
            rec["seen"] = [x["id"] for x in shown]
            content = ctx + [
                {"type": "text", "text": f"===== SOLVER'S ANSWER =====\n{old}"},
                {"type": "text", "text": "===== CHEAT-SHEET ENTRIES THE SOLVER RECEIVED =====\n"
                                         + json.dumps(shown, ensure_ascii=False, indent=1)},
                {"type": "text", "text": "===== ALL ENTRY TITLES (id: title) =====\n"
                                         + "\n".join(f"{e['id']}: {e['title']}" for e in sheet["entries"])},
                {"type": "text", "text": MINER_TASK.format(max_edits=MAX_EDITS, max_chars=cheatsheet.MAX_CONTENT_CHARS)}]
            proposal = self.ask(MINER_SYSTEM, content, f"{stage}_mine")
            rec["assessment"] = proposal.get("assessment")
            edits, rec["leaks"] = [], []
            for e in (proposal.get("edits") or [])[:MAX_EDITS]:
                reason = leak_reason(e, problem) if isinstance(e, dict) else "not an object"
                if reason:
                    rec["leaks"].append({"title": e.get("title") if isinstance(e, dict) else None, "reason": reason})
                else:
                    edits.append(e)
            rec["edits"] = edits
            rec["score_base"] = self.score_only(problem, ctx, old, stage)
        except Exception:
            rec["outcome"] = "error"
            rec["error"] = traceback.format_exc()[-2000:]
        return rec

    # -- phase B helpers
    def unit_entries(self, sheet, unit):
        return [e for _, e, _ in cheatsheet.retrieve_subparts(sheet, [(unit["label"], unit["query"])],
                                                              self.args.per_query, self.args.per_query)]

    @staticmethod
    def signature(entries):
        return tuple((e["id"], e["title"], e["content"]) for e in entries)

    def solve_unit(self, unit, entries, seed, tag):
        from code_execution import query_with_tool_calls_loop
        from prompts.prompts import PROMPTS
        content = []
        if entries:
            content.append({"type": "text", "text": cheatsheet.render([(0.0, e) for e in entries])})
        content.append({"type": "text", "text": unit["question"]})
        messages = PROMPTS.SINGLE_TASK_SOLUTION_REASONING.messages(
            content, task_name=f"{unit['task_name']}, only subpart {unit['label']})")
        cfg = replace(self.solver_cfg, seed=seed)
        out = query_with_tool_calls_loop(self.client, cfg.model, messages, cfg, [], str(self.work / "solver_artifacts" / tag),
                                         timeout=1200, run_log=self.log, stage_name=tag)
        if not out:
            raise RuntimeError("empty answer")
        return out

    def cached(self, key, fn):
        with self.cache_lock:
            fut, own = self.cache.get(key), False
            if fut is None:
                fut, own = Future(), True
                self.cache[key] = fut
        if own:
            try:
                fut.set_result(fn())
            except Exception as exc:
                fut.set_exception(exc)
        return fut.result()

    def base_answer(self, rnd, unit, entries, seed):
        key = (unit["key"], self.signature(entries), seed)
        tag = f"r{rnd:02d}_base_{unit['key'].replace('/', '_')}_s{seed}_{abs(hash(key)) % 10**6}"
        return self.cached(key, lambda: self.solve_unit(unit, entries, seed, tag))

    def judge_unit(self, unit, base, new, flip, stage):
        a, b = (new, base) if flip else (base, new)
        content = [{"type": "text", "text": f"===== EXAM SUBPART: {unit['task_name']}, subpart {unit['label']}) =====\n{unit['question']}"},
                   {"type": "text", "text": f"===== MASTER ANSWER (official; may repeat the question) =====\n{unit['answer']}"},
                   {"type": "text", "text": f"===== ANSWER A =====\n{a}"},
                   {"type": "text", "text": f"===== ANSWER B =====\n{b}"},
                   {"type": "text", "text": JUDGE_UNIT_TASK}]
        v = self.ask(JUDGE_SYSTEM, content, stage)
        better = str(v.get("better", "tie")).strip().upper()
        new_label = "A" if flip else "B"
        return (1 if better == new_label else 0 if better == "TIE" else -1), v

    def compare_units(self, rnd, stage, units, base_entries, new_entries, new_seed_offset=0):
        """Judged pairs over units x SEEDS. new_entries(unit) gives the candidate arm's entries."""
        pairs = []
        for unit in units:
            for k, seed in enumerate(SEEDS):
                tag = f"{stage}_{unit['key'].replace('/', '_')}_s{seed}"
                try:
                    base = self.base_answer(rnd, unit, base_entries(unit), seed)
                    if new_seed_offset:
                        new = self.base_answer(rnd, unit, base_entries(unit), seed + new_seed_offset)
                    else:
                        new = self.solve_unit(unit, new_entries(unit), seed, f"{tag}_cand")
                    net, v = self.judge_unit(unit, base, new, flip=bool(k % 2), stage=f"{tag}_judge")
                    pairs.append({"unit": unit["key"], "seed": seed, "net": net, "verdict": v})
                except Exception as exc:
                    pairs.append({"unit": unit["key"], "seed": seed, "error": str(exc)[:300]})
        return pairs

    def decide(self, rec, pairs):
        ok = [p for p in pairs if "error" not in p]
        rec.update(pairs=pairs, net=sum(p["net"] for p in ok), judged=len(ok))
        accepted = len(ok) >= self.args.min_pairs and rec["net"] >= self.args.accept_net
        rec["outcome"] = "accepted" if accepted else "rejected"
        return accepted

    # -- phase B: judge a proposal on subparts of other exams
    def evaluate(self, rnd, rec, problems, sheet, next_id):
        problem = next(p for p in problems if p["key"] == rec["problem"])
        stage = f"r{rnd:02d}_{problem['key'].replace('/', '_')}"
        try:
            cand, _, applied = apply_edits(sheet, rec["edits"], next_id, {"round": rnd, "problem": problem["key"]})
            rec["proposed"] = applied
            if not applied:
                rec["outcome"] = "leaked" if rec["leaks"] else "no_edits"
                return rec, []
            touched = {a["id"] for a in applied if a["op"] != "delete"}
            deleted = {a["id"] for a in applied if a["op"] == "delete"}
            pool = []
            for t in problems:
                if t["exam"] == problem["exam"]:
                    continue
                for unit in t["units"]:
                    before, after = self.unit_entries(sheet, unit), self.unit_entries(cand, unit)
                    if self.signature(before) != self.signature(after) and (
                            touched & {e["id"] for e in after} or deleted & {e["id"] for e in before}):
                        pool.append(unit)
            units = random.Random(f"{rnd}/{problem['key']}").sample(pool, min(N_UNITS, len(pool)))
            rec["unit_pool"], rec["units"] = len(pool), [u["key"] for u in units]
            if not units:
                rec["outcome"] = "no_transfer"
                return rec, []
            pairs = self.compare_units(rnd, stage, units, lambda u: self.unit_entries(sheet, u),
                                       lambda u: self.unit_entries(cand, u))
            return rec, (rec["edits"] if self.decide(rec, pairs) else [])
        except Exception:
            rec["outcome"] = "error"
            rec["error"] = traceback.format_exc()[-2000:]
            return rec, []

    def null_test(self, rnd, i, problems, sheet):
        """A fake proposal: the current sheet against itself with other seeds."""
        rec = {"round": rnd, "null_test": i}
        try:
            units = random.Random(f"null/{rnd}/{i}").sample([u for p in problems for u in p["units"]], N_UNITS)
            rec["units"] = [u["key"] for u in units]
            pairs = self.compare_units(rnd, f"r{rnd:02d}_null{i}", units, lambda u: self.unit_entries(sheet, u),
                                       None, new_seed_offset=1000)
            self.decide(rec, pairs)
        except Exception:
            rec["outcome"] = "error"
            rec["error"] = traceback.format_exc()[-2000:]
        return rec

    def score_only(self, problem, ctx, answer, stage):
        """Absolute 0-10 score of one answer (progress curve)."""
        try:
            content = ctx + [{"type": "text", "text": f"===== ANSWER A =====\n{answer}"},
                             {"type": "text", "text": f"===== ANSWER B =====\n{answer}"},
                             {"type": "text", "text": JUDGE_TASK}]
            v = self.ask(JUDGE_SYSTEM, content, f"{stage}_score")
            return float(v.get("score_A", 0))
        except Exception:
            return None

    # -- rounds
    def run(self, problems, start_round, rounds, sheet, next_id):
        for rnd in range(start_round, start_round + rounds):
            sheet_path = self.work / f"sheet_r{rnd:02d}_start.json"
            cheatsheet.save_sheet(sheet, sheet_path)
            t0 = time.time()
            with ThreadPoolExecutor(self.args.workers) as pool:
                recs = list(pool.map(lambda p: self.propose(rnd, p, sheet, sheet_path, next_id), problems))
            phase_a_errors = [r for r in recs if r.get("outcome") == "error"]
            todo = [r for r in recs if r.get("outcome") != "error"]
            with ThreadPoolExecutor(self.args.workers) as pool:
                futures = [pool.submit(self.null_test, rnd, i, problems, sheet) for i in range(self.args.null_tests)]
                results = list(pool.map(lambda r: self.evaluate(rnd, r, problems, sheet, next_id), todo))
                nulls = [f.result() for f in futures]
            results += [(r, []) for r in phase_a_errors]
            with open(self.work / "null_tests.jsonl", "a", encoding="utf-8") as f:
                for r in nulls:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            # Merge accepted edits in problem order. Ids are re-assigned here, so parallel
            # proposals never collide; updates/deletes of entries removed earlier are skipped.
            merged_ops = []
            for rec, edits in results:
                if edits:
                    sheet, next_id, applied = apply_edits(sheet, edits, next_id,
                                                          {"round": rnd, "problem": rec["problem"]})
                    rec["merged"] = applied
                    merged_ops += applied
                with open(self.work / "steps.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            sheet["version"] = rnd
            cheatsheet.save_sheet(sheet, self.work / f"sheet_r{rnd:02d}_end.json")
            cheatsheet.save_sheet(sheet, self.work / "sheet_final.json")
            outcomes = {}
            for rec, _ in results:
                outcomes[rec["outcome"]] = outcomes.get(rec["outcome"], 0) + 1
            scores = [r["score_base"] for r, _ in results if r.get("score_base") is not None]
            summary = {"round": rnd, "minutes": round((time.time() - t0) / 60, 1), "outcomes": outcomes,
                       "mean_judge_score_at_round_start": round(sum(scores) / len(scores), 2) if scores else None,
                       "null_tests_accepted": f"{sum(r.get('outcome') == 'accepted' for r in nulls)}/{len(nulls)}",
                       "null_net": [r.get("net") for r in nulls],
                       "entries": len(sheet["entries"]), "ops_merged": len(merged_ops), "next_id": next_id}
            with open(self.work / "rounds.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(summary) + "\n")
            print(json.dumps(summary), flush=True)
        return sheet, next_id


# ------------------------------------------------------------------ CLI


def make_client():
    from dotenv import load_dotenv
    import openai
    from streaming_client import StreamingClient
    load_dotenv(HERE / ".env")
    load_dotenv(HERE.parent / "rubric-generation/.env")
    if not os.environ.get("SWISSAI_RESEARCH_API_KEY"):
        raise ValueError("Set SWISSAI_RESEARCH_API_KEY in the environment or an existing .env file.")
    api = openai.Client(api_key=os.environ["SWISSAI_RESEARCH_API_KEY"],
                        base_url="https://api.swissai.svc.cscs.ch/v1", max_retries=0)
    return StreamingClient(api)


def cmd_mine(args):
    work = OUT_ROOT / args.name
    state_path = work / "state.json"
    if work.exists() and not args.resume:
        raise FileExistsError(f"{work} exists; choose a new --name or pass --resume to add rounds")
    if args.resume and not state_path.exists():
        raise FileNotFoundError(f"nothing to resume in {work}")
    work.mkdir(parents=True, exist_ok=True)
    problems = load_problems(args.exam or TRAIN, work)
    if args.max_problems:
        problems = problems[:args.max_problems]
    if args.resume:
        state = json.loads(state_path.read_text())
        sheet, next_id, start = cheatsheet.load_sheet(work / "sheet_final.json"), state["next_id"], state["rounds_done"] + 1
    else:
        sheet = cheatsheet.load_sheet(args.init_sheet) if args.init_sheet else cheatsheet.empty_sheet()
        next_id = 1 + max([int(e["id"][1:]) for e in sheet["entries"] if e["id"][1:].isdigit()] or [0])
        start = 1
    print(f"{len(problems)} training problems from {len({p['exam'] for p in problems})} exams; "
          f"rounds {start}..{start + args.rounds - 1}; solver {args.solver}; miner/judge {args.miner}")
    if args.dry_run:
        for p in problems:
            print(f"  {p['key']}: exam pages {p['task']['pages']}, solution pages {p['solution_pages']}, "
                  f"queries {[l for l, _ in p['queries']]} | {p['task']['task_name'][:60]}")
        if not args.resume:
            for f in work.iterdir():
                f.unlink()
            work.rmdir()
        return 0
    (work / "args.json").write_text(json.dumps(vars(args), indent=2, default=str))
    miner = Miner(args, make_client(), work, judge_client=make_client())
    os.chdir(HERE)  # the renderer and tool code resolve paths from here
    sheet, next_id = miner.run(problems, start, args.rounds, sheet, next_id)
    state_path.write_text(json.dumps({"rounds_done": start + args.rounds - 1, "next_id": next_id}))
    return 0


def cmd_run(args):
    """Normal pipeline on (unseen) exams with a frozen sheet; score the outputs as usual afterwards."""
    from exam_solving import NATIVE_REASONING_MODELS, NATIVE_TOOL_MODELS, solve_all
    sheet_path = Path(args.sheet).resolve()
    cheatsheet.load_sheet(sheet_path)
    leaked = set(args.exam) & set(TRAIN)
    if leaked and not args.allow_train_exams:
        raise ValueError(f"these exams were used for mining: {sorted(leaked)} (pass --allow-train-exams to run anyway)")
    destination = HERE / "out" / args.name
    if destination.exists():
        raise FileExistsError(f"choose a new run name; {destination} exists")
    config = RunConfig(model=args.model, use_images=args.use_images,
                       native_tool_calls=args.model in NATIVE_TOOL_MODELS,
                       history_reasoning="native" if args.model in NATIVE_REASONING_MODELS else "content",
                       cheatsheet_file=None if args.no_sheet else str(sheet_path),
                       cheatsheet_top_k=args.top_k, cheatsheet_per_query=args.per_query,
                       cheatsheet_retriever=args.sheet_retriever, cheatsheet_threshold=args.sheet_threshold,
                       solve_per_subpart=args.per_subpart)
    pdfs, names, tocs = [], [], []
    for repeat in range(1, args.repeats + 1):
        for exam in args.exam:
            pdfs.append(str(HERE / "exams" / COURSE / f"{exam}.pdf"))
            prefix = f"{args.name}/repeat-{repeat:02d}" if args.repeats > 1 else args.name
            names.append(f"{prefix}/{exam}")
            tocs.append(json.loads((HERE / "exams" / COURSE / "tocs" / f"{exam}_toc.json").read_text(encoding="utf-8")))
    if args.dry_run:
        print(json.dumps({"config": vars(config), "outputs": [str(HERE / "out" / n) for n in names]}, indent=2, default=str))
        return 0
    os.chdir(HERE)
    client = make_client()
    if config.cheatsheet_file and args.sheet_retriever == "qwen":   # retrieval shares the solver's request budget
        from gated_retrieval import use_rate_limiter
        use_rate_limiter(client.rate_limiter)
    solve_all(client, [args.model] * len(names), pdfs, names, [replace(config) for _ in names], tocs)
    return 0


def run_answers(run_dir):
    """{(repeat, exam, problem idx): solution text} from the task_solution events of a `run` output."""
    out = {}
    for log in sorted(Path(run_dir).glob("**/run_log.jsonl")):
        rel = log.parent.relative_to(run_dir).parts
        repeat, exam = (rel[0], rel[1]) if len(rel) == 2 else ("repeat-01", rel[0])
        for line in log.open(encoding="utf-8"):
            d = json.loads(line)
            if d.get("kind") == "task_solution":
                out[(repeat, exam, int(d["stage_name"].rsplit("_", 1)[1]))] = d["solution"]
    return out


def cmd_compare(args):
    """Blind pairwise judgment (both A/B orders) of a sheet run vs a control run, per problem."""
    from types import SimpleNamespace
    run, control = run_answers(args.run), run_answers(args.control)
    keys = sorted(set(run) & set(control))
    exams = sorted({k[1] for k in keys})
    print(f"{len(keys)} paired problem answers from {len(exams)} exams "
          f"(missing: {len(set(run) ^ set(control))})")
    work = OUT_ROOT / "compare" / args.name
    if work.exists():
        raise FileExistsError(work)
    work.mkdir(parents=True)
    problems = {(p["exam"], p["idx"]): p for p in load_problems(exams, work)}
    margs = SimpleNamespace(name=args.name, solver=SOLVER, solver_images=False, top_k=8, per_query=2,
                            miner=args.judge, miner_effort=args.judge_effort)
    judge = Miner(margs, make_client(), work)
    os.chdir(HERE)

    def one(key):
        problem = problems[(key[1], key[2])]
        try:
            net, s_ctrl, s_run, verdicts = judge.judge(problem, judge.context(problem), control[key], run[key],
                                                       f"cmp_{key[0]}_{problem['key'].replace('/', '_')}")
            return {"repeat": key[0], "problem": problem["key"], "net": net, "score_control": s_ctrl,
                    "score_run": s_run, "verdicts": verdicts}
        except Exception:
            return {"repeat": key[0], "problem": problem["key"], "error": traceback.format_exc()[-1500:]}

    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(one, keys))
    ok = [r for r in rows if "error" not in r]
    summary = {"run": str(args.run), "control": str(args.control), "pairs": len(ok), "errors": len(rows) - len(ok),
               "run_better": sum(r["net"] > 0 for r in ok), "tie": sum(r["net"] == 0 for r in ok),
               "control_better": sum(r["net"] < 0 for r in ok),
               "mean_net": round(sum(r["net"] for r in ok) / max(len(ok), 1), 3),
               "mean_score_run": round(sum(r["score_run"] for r in ok) / max(len(ok), 1), 2),
               "mean_score_control": round(sum(r["score_control"] for r in ok) / max(len(ok), 1), 2)}
    (work / "pairs.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    (work / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    m = sub.add_parser("mine", help="iteratively build a cheat sheet on training exams")
    m.add_argument("--name", required=True, help="folder under out/cheatsheet_mining/")
    m.add_argument("--exam", action="append", help=f"training exams (default: {TRAIN[0]} .. {TRAIN[-1]})")
    m.add_argument("--rounds", type=int, default=3)
    m.add_argument("--resume", action="store_true", help="continue an existing mining run with more rounds")
    m.add_argument("--init-sheet", help="start from an existing sheet instead of an empty one")
    m.add_argument("--solver", default=SOLVER)
    m.add_argument("--miner", default=MINER, help="model that proposes edits and judges answers")
    m.add_argument("--miner-effort", default="high")
    m.add_argument("--solver-images", action="store_true", help="send page images to the solver too")
    m.add_argument("--top-k", type=int, default=8, help="entries retrieved per problem in total")
    m.add_argument("--per-query", type=int, default=2, help="entries retrieved per subpart")
    m.add_argument("--accept-net", type=int, default=3,
                   help=f"keep edits when wins - losses over the {N_UNITS}x{len(SEEDS)} subpart comparisons is at least this")
    m.add_argument("--min-pairs", type=int, default=6, help="minimum number of judged subpart comparisons")
    m.add_argument("--null-tests", type=int, default=N_NULL, help="null calibration proposals per round")
    m.add_argument("--workers", type=int, default=6, help="problems processed in parallel")
    m.add_argument("--max-problems", type=int, help="only the first N problems (smoke tests)")
    m.add_argument("--dry-run", action="store_true")
    m.set_defaults(func=cmd_mine)
    r = sub.add_parser("run", help="normal solver runs on exams with a frozen sheet (score afterwards as usual)")
    r.add_argument("--sheet", required=True)
    r.add_argument("--exam", action="append", required=True)
    r.add_argument("--name", required=True, help="new output folder under out/")
    r.add_argument("--model", default=SOLVER)
    r.add_argument("--top-k", type=int, default=8)
    r.add_argument("--per-query", type=int, default=2)
    r.add_argument("--repeats", type=int, default=1)
    r.add_argument("--use-images", action="store_true")
    r.add_argument("--no-sheet", action="store_true", help="same settings without the sheet (control run)")
    r.add_argument("--sheet-retriever", choices=("bm25", "qwen"), default="bm25")
    r.add_argument("--sheet-threshold", type=float, default=0.5, help="reranker gate for --sheet-retriever qwen")
    r.add_argument("--per-subpart", action="store_true", help="solve every subpart in its own call (RunConfig.solve_per_subpart)")
    r.add_argument("--allow-train-exams", action="store_true")
    r.add_argument("--dry-run", action="store_true")
    r.set_defaults(func=cmd_run)
    c = sub.add_parser("compare", help="blind pairwise judgment of a sheet run vs a control run")
    c.add_argument("--run", required=True, type=Path, help="output folder of `run` with the sheet")
    c.add_argument("--control", required=True, type=Path, help="output folder of `run --no-sheet`")
    c.add_argument("--name", required=True, help="folder under out/cheatsheet_mining/compare/")
    c.add_argument("--judge", default=MINER)
    c.add_argument("--judge-effort", default="high")
    c.add_argument("--workers", type=int, default=8)
    c.set_defaults(func=cmd_compare)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
