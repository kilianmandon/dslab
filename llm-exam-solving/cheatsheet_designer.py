"""Design a cheat sheet offline (no solver in the loop) and check its retrieval.

  design   GLM writes entries per training exam (questions + master solutions + notes on what
           Apertus got wrong there), the leakage filter drops problem-specific entries, near-
           duplicates (embedding cosine >= --merge-cos) are merged by GLM.
  label    GLM labels, for sampled subparts, which of the top embedding candidates would help
           (silver relevance labels; train and validation exams).
  evaluate Precision / recall / coverage of gated retrieval (embedding + reranker + threshold)
           against the labels, for a range of thresholds. No model calls beyond cached scores.
  effect   Does it help the solver? On validation subparts where gated retrieval returns an entry,
           the solver answers each subpart (3 seeds) with no entry, with the sheet's gated entries,
           and with an "oracle" note written by GLM for exactly this subpart (method, no answer).
           Each arm is judged blind against the no-entry answer of the same seed.

Usage (from llm-exam-solving/):
  .venv/bin/python -B cheatsheet_designer.py design --name design-v1
  .venv/bin/python -B cheatsheet_designer.py label --name design-v1
  .venv/bin/python -B cheatsheet_designer.py evaluate --name design-v1
"""
import argparse
import json
import random
import re
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pymupdf

import cheatsheet
from cheatsheet_miner import (COURSE, HERE, MINER, OUT_ROOT, RUBRICS, TRAIN, _numbers, leak_reason, load_problems,
                              make_client, parse_json)
from gated_retrieval import Retriever
from utils import RunConfig, RunLog

VALIDATION = tuple(f"ac_praktikum_{y}_{s}" for y in (2014, 2015) for s in "SW")
NOTES_FILE = OUT_ROOT / "apertus_failure_notes.json"

DESIGN_SYSTEM = """You write a cheat sheet for a weaker model (the "solver") that takes written exams of a German \
university lab course in inorganic and analytical chemistry ("AC Praktikum"). Before each exam subpart, the solver \
automatically receives the one or two entries most relevant to that subpart. The sheet must help on FUTURE exams \
of the same course, which reuse topics, methods and question types but not the exact questions."""

DESIGN_TASK = """Above: all problems of one past exam with the official master solutions, and notes on what the \
solver got wrong when it tried these problems.

Write cheat-sheet entries for the knowledge and methods this exam requires, so that a future exam on the same \
topics becomes easier. Focus on what the solver got wrong or is likely to get wrong (methods, formulas, \
reaction types, standard reactions of the course, typical pitfalls), not on trivia it already knows.

Rules:
- One entry = one topic or method that could appear in a different exam question. Write the general rule, \
formula, procedure or the standard reactions, with a short generic worked pattern if useful.
- Never copy this exam's wording, story, given numbers or results. No "in this exam", no restating a question.
- At most {max_chars} characters of content per entry; equations and formulas explicit.
- Language: German (as the exams), technical terms may be given in English in parentheses.
- title: a specific topic name (e.g. "pH schwacher Säuren und Basen", "Komplexometrie mit EDTA").
- Write {min_entries} to {max_entries} entries.

Answer with JSON only:
{{"entries": [{{"title": "...", "keywords": ["..."], "content": "..."}}]}}"""

MERGE_TASK = """Above: cheat-sheet entries on overlapping topics, written from different past exams.

Merge them into as few entries as needed (usually one; two if the topics are really distinct), keeping all \
generally useful rules, formulas, reactions and pitfalls, at most {max_chars} characters of content each. \
Keep them general: no exam-specific numbers or stories.

Answer with JSON only:
{{"entries": [{{"title": "...", "keywords": ["..."], "content": "..."}}]}}"""

LABEL_SYSTEM = """You judge which reference notes would help a student answer an exam question."""

LABEL_TASK = """Above: one subpart of a chemistry exam (with its master answer, for your judgment only) and \
numbered reference notes.

For each note decide: would reading it actually help to answer THIS subpart correctly (it contains a needed \
rule, formula, reaction or method)? Merely sharing the general topic area is not enough.

Answer with JSON only:
{"helpful": [<numbers of the helpful notes>], "reason": "<one sentence>"}"""


class Glm:
    def __init__(self, work, effort="high"):
        from exam_solving import NATIVE_REASONING_MODELS, NATIVE_TOOL_MODELS
        self.client = make_client()
        self.log = RunLog(work / "designer_log.jsonl", work.name)
        self.cfg = RunConfig(model=MINER, reasoning_effort=effort, native_tool_calls=MINER in NATIVE_TOOL_MODELS,
                             history_reasoning="native" if MINER in NATIVE_REASONING_MODELS else "content")

    def ask(self, system, text, stage):
        from code_execution import stream_with_recovery
        messages = [{"role": "system", "content": system}, {"role": "user", "content": text}]
        for attempt in range(2):
            resp = stream_with_recovery(self.client, self.cfg, messages, stage + (f"_retry{attempt}" if attempt else ""),
                                        self.log, timeout=1800)
            try:
                return parse_json(resp.response)
            except ValueError:
                if attempt:
                    raise


def clean_entries(raw):
    out = []
    for e in raw or []:
        if not isinstance(e, dict):
            continue
        title, content = str(e.get("title", "")).strip(), str(e.get("content", "")).strip()
        if title and content:
            out.append({"title": title, "content": content[:cheatsheet.MAX_CONTENT_CHARS],
                        "keywords": [str(k).strip() for k in e.get("keywords", []) if str(k).strip()][:20]})
    return out


def entry_doc(entry):
    """Text that is embedded and reranked for an entry."""
    return f"{entry['title']}\n{entry['content']}"


# ------------------------------------------------------------------ design


def exam_material(exam, problems, notes):
    parts = []
    for p in (p for p in problems if p["exam"] == exam):
        parts.append(f"########## {p['task']['task_name']}\n"
                     f"===== QUESTION =====\n{p['question_text']}\n"
                     f"===== MASTER SOLUTION =====\n{p['solution_text']}")
        for n in notes.get(p["key"], []):
            parts.append(f"===== NOTE: what the solver got wrong =====\n{n}")
    return "\n\n".join(parts)


def cmd_design(args):
    work = OUT_ROOT / "design" / args.name
    work.mkdir(parents=True, exist_ok=bool(args.resume))
    problems = load_problems(TRAIN, work)
    notes = json.loads(NOTES_FILE.read_text(encoding="utf-8")) if NOTES_FILE.exists() else {}
    glm = Glm(work)
    raw_path = work / "raw_entries.json"
    raw = json.loads(raw_path.read_text()) if raw_path.exists() else {}
    # numbers in >= 2 training exams are constants / molar masses, not results
    seen = {}
    for p in problems:
        for n in _numbers(p["question_text"] + p["solution_text"]):
            seen.setdefault(n, set()).add(p["exam"])
    common = frozenset(n for n, exams in seen.items() if len(exams) >= 2)
    still_leaked = []
    if args.resume and (work / "leaked_entries.json").exists():   # re-check with the current filter
        for e in json.loads((work / "leaked_entries.json").read_text()):
            whole = {"question_text": "\n".join(p["question_text"] for p in problems if p["exam"] == e["source"]),
                     "solution_text": "\n".join(p["solution_text"] for p in problems if p["exam"] == e["source"])}
            reason = leak_reason({"op": "add", **e}, whole, common)
            if reason:
                still_leaked.append({**e, "leak": reason})
            else:
                raw.setdefault(e["source"], []).append({k: v for k, v in e.items() if k != "leak"})

    def per_exam(exam):
        if exam in raw:
            return exam, raw[exam], []
        text = exam_material(exam, problems, notes) + "\n\n" + DESIGN_TASK.format(
            max_chars=cheatsheet.MAX_CONTENT_CHARS, min_entries=args.min_entries, max_entries=args.max_entries)
        entries = clean_entries(glm.ask(DESIGN_SYSTEM, text, f"design_{exam}").get("entries"))
        whole = {"question_text": "\n".join(p["question_text"] for p in problems if p["exam"] == exam),
                 "solution_text": "\n".join(p["solution_text"] for p in problems if p["exam"] == exam)}
        kept, leaks = [], []
        for e in entries:
            reason = leak_reason({"op": "add", **e}, whole, common)
            (leaks if reason else kept).append({**e, "source": exam, **({"leak": reason} if reason else {})})
        return exam, kept, leaks

    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(per_exam, TRAIN))
    leaked = list(still_leaked)
    for exam, kept, leaks in results:
        raw[exam] = kept
        leaked += leaks
    raw_path.write_text(json.dumps(raw, ensure_ascii=False, indent=1))
    (work / "leaked_entries.json").write_text(json.dumps(leaked, ensure_ascii=False, indent=1))
    entries = [e for exam in TRAIN for e in raw[exam]]
    print(f"{len(entries)} entries from {len(TRAIN)} exams ({len(leaked)} dropped by the leakage filter)")

    # near-duplicate clusters by embedding similarity (single linkage)
    retriever = Retriever()
    m = retriever.embed([entry_doc(e) for e in entries])
    sims = m @ m.T
    def cluster(idx, threshold):
        """Single-linkage clusters of idx at threshold; oversized ones re-clustered at a higher one."""
        parent = {i: i for i in idx}

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for a, i in enumerate(idx):
            for j in idx[a + 1:]:
                if sims[i, j] >= threshold:
                    parent[find(i)] = find(j)
        groups = {}
        for i in idx:
            groups.setdefault(find(i), []).append(i)
        out = []
        for g in groups.values():
            out += cluster(g, threshold + 0.02) if len(g) > args.max_cluster else [g]
        return out

    clusters = {k: g for k, g in enumerate(cluster(list(range(len(entries))), args.merge_cos))}
    groups = sorted(clusters.values(), key=len, reverse=True)
    print(f"clusters at cos >= {args.merge_cos}: sizes {[len(g) for g in groups if len(g) > 1]}, singletons {sum(len(g) == 1 for g in groups)}")

    def merge(group):
        if len(group) == 1:
            return [entries[group[0]]]
        text = "\n\n".join(f"===== ENTRY (from {entries[i]['source']}) =====\n{entries[i]['title']}\n{entries[i]['content']}"
                           for i in group) + "\n\n" + MERGE_TASK.format(max_chars=cheatsheet.MAX_CONTENT_CHARS)
        try:
            merged = clean_entries(glm.ask(DESIGN_SYSTEM, text, f"merge_{group[0]}").get("entries"))
        except Exception:
            traceback.print_exc()
            merged = []
        sources = sorted({entries[i]["source"] for i in group})
        return [{**e, "source": "+".join(sources)} for e in merged] or [entries[i] for i in group]

    with ThreadPoolExecutor(args.workers) as pool:
        final = [e for out in pool.map(merge, groups) for e in out]
    sheet = cheatsheet.empty_sheet()
    for n, e in enumerate(final, 1):
        sheet["entries"].append({"id": f"e{n:04d}", "title": e["title"], "keywords": e["keywords"],
                                 "content": e["content"], "origin": {"designed_from": e["source"]}})
    cheatsheet.save_sheet(sheet, work / "sheet.json")
    print(f"sheet: {len(sheet['entries'])} entries -> {work / 'sheet.json'}")
    return 0


# ------------------------------------------------------------------ label + evaluate


def sample_units(exams, n, seed, work):
    units = [u for p in load_problems(exams, work) for u in p["units"]]
    return random.Random(seed).sample(units, min(n, len(units)))


def cmd_label(args):
    work = OUT_ROOT / "design" / args.name
    sheet = cheatsheet.load_sheet(work / "sheet.json")
    docs = [entry_doc(e) for e in sheet["entries"]]
    retriever, glm = Retriever(), Glm(work)
    units = [("train", u) for u in sample_units(TRAIN, args.n_train, 1, work)] + \
            [("validation", u) for u in sample_units(VALIDATION, args.n_val, 2, work)]
    out_path = work / "labels.jsonl"
    done = {json.loads(l)["unit"] for l in out_path.open()} if out_path.exists() else set()

    def one(item):
        split, u = item
        if u["key"] in done:
            return None
        cand = retriever.candidates(u["query"], docs, args.n_candidates)
        notes = "\n\n".join(f"[{k + 1}] {docs[i]}" for k, (_, i) in enumerate(cand))
        text = (f"===== EXAM SUBPART =====\n{u['question']}\n\n===== MASTER ANSWER =====\n{u['answer']}\n\n"
                f"===== REFERENCE NOTES =====\n{notes}\n\n{LABEL_TASK}")
        try:
            v = glm.ask(LABEL_SYSTEM, text, f"label_{u['key'].replace('/', '_')}")
            helpful = {int(x) for x in v.get("helpful", []) if str(x).isdigit()}
        except Exception as exc:
            return {"unit": u["key"], "split": split, "error": str(exc)[:300]}
        return {"unit": u["key"], "split": split, "query": u["query"],
                "candidates": [{"id": sheet["entries"][i]["id"], "cos": c, "helpful": k + 1 in helpful}
                               for k, (c, i) in enumerate(cand)], "reason": v.get("reason")}

    with ThreadPoolExecutor(args.workers) as pool:
        for row in pool.map(one, units):
            if row:
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"labels -> {out_path}")
    return 0


def cmd_evaluate(args):
    work = OUT_ROOT / "design" / args.name
    sheet = cheatsheet.load_sheet(work / "sheet.json")
    by_id = {e["id"]: entry_doc(e) for e in sheet["entries"]}
    rows = [json.loads(l) for l in (work / "labels.jsonl").open() if "error" not in json.loads(l)]
    retriever = Retriever()
    for row in rows:
        scores = retriever.rerank(row["query"], [by_id[c["id"]] for c in row["candidates"]])
        for c, s in zip(row["candidates"], scores):
            c["rerank"] = s
    print(f"{len(rows)} labelled subparts, {retriever.calls['rerank']} new reranker calls")
    for split in ("train", "validation"):
        rs = [r for r in rows if r["split"] == split]
        if not rs:
            continue
        any_helpful = sum(any(c["helpful"] for c in r["candidates"]) for r in rs)
        print(f"\n== {split}: {len(rs)} subparts; {any_helpful} have >= 1 helpful entry among the "
              f"top {len(rs[0]['candidates'])} embedding candidates")
        print("  method               given/subpart  precision  subparts helped  subparts w/ wrong entry")
        methods = [("embedding top-2", lambda r: r["candidates"][:2])]
        for t in args.thresholds:
            methods.append((f"rerank >= {t:.2f}", lambda r, t=t: sorted([c for c in r["candidates"] if c["rerank"] >= t],
                                                                        key=lambda c: -c["rerank"])[:2]))
        for name, pick in methods:
            given = [pick(r) for r in rs]
            n = sum(len(g) for g in given)
            prec = sum(c["helpful"] for g in given for c in g) / n if n else float("nan")
            helped = sum(any(c["helpful"] for c in g) for g in given)
            wrong = sum(any(not c["helpful"] for c in g) for g in given)
            print(f"  {name:20} {n / len(rs):13.2f} {prec:10.0%} {helped:9d}/{len(rs):<5d} {wrong:12d}")
    return 0


ORACLE_TASK = """Above: one subpart of a chemistry exam and its master answer (for you only).

Write a short hint (at most 600 characters, German) for a student who must solve this subpart: the rule, \
formula, reaction type or procedure needed, and the pitfall to avoid. Do NOT give the answer: no result, no \
numbers computed for this question, no final equation of this specific reaction.

Answer with JSON only:
{"hint": "..."}"""


def cmd_effect(args):
    from types import SimpleNamespace
    from cheatsheet_miner import SOLVER, Miner
    work = OUT_ROOT / "design" / args.name
    sheet = cheatsheet.load_sheet(work / "sheet.json")
    entries = sheet["entries"]
    docs = [entry_doc(e) for e in entries]
    out_dir = work / f"effect_{args.tag}"
    out_dir.mkdir(exist_ok=True)
    retriever = Retriever()
    units = [u for p in load_problems(args.exam or list(VALIDATION), out_dir) for u in p["units"]]
    gated = []
    for u in units:
        hits = retriever.retrieve(u["query"], docs, args.n_candidates, args.threshold, args.per_query)
        if hits:
            gated.append((u, [entries[i] for _, i in hits], [s for s, _ in hits]))
    print(f"{len(gated)}/{len(units)} validation subparts get >= 1 entry at threshold {args.threshold}")
    gated = random.Random(0).sample(gated, min(args.max_units, len(gated)))
    margs = SimpleNamespace(name=args.name, solver=SOLVER, solver_images=False, top_k=8, per_query=args.per_query,
                            miner=MINER, miner_effort="high")
    m = Miner(margs, make_client(), out_dir, judge_client=make_client())
    seeds = args.seeds

    def oracle(u):
        text = f"===== EXAM SUBPART =====\n{u['question']}\n\n===== MASTER ANSWER =====\n{u['answer']}\n\n{ORACLE_TASK}"
        for attempt in range(2):
            hint = str(m.ask(LABEL_SYSTEM, [{"type": "text", "text": text}],
                             f"oracle_{u['key'].replace('/', '_')}_{attempt}").get("hint", "")).strip()
            if hint and not leak_reason({"op": "add", "content": hint},
                                        {"question_text": u["question"], "solution_text": u["answer"]}):
                return hint
        return None

    def one(item):
        u, ents, scores = item
        tag = u["key"].replace("/", "_")
        row = {"unit": u["key"], "entries": [e["id"] for e in ents], "rerank": scores, "pairs": []}
        try:
            hint = oracle(u) if args.oracle else None
            row["oracle_hint"] = hint
            arms = {"sheet": ents}
            if hint:
                arms["oracle"] = [{"id": "oracle", "title": "Hinweis zu dieser Teilaufgabe", "content": hint}]
            for k, seed in enumerate(seeds):
                base = m.cached((u["key"], "none", seed), lambda: m.solve_unit(u, [], seed, f"{tag}_none_s{seed}"))
                for arm, arm_entries in arms.items():
                    try:
                        new = m.solve_unit(u, arm_entries, seed, f"{tag}_{arm}_s{seed}")
                        net, v = m.judge_unit(u, base, new, flip=bool(k % 2), stage=f"{tag}_{arm}_s{seed}_judge")
                        row["pairs"].append({"arm": arm, "seed": seed, "net": net, "reason": v.get("reason")})
                    except Exception as exc:
                        row["pairs"].append({"arm": arm, "seed": seed, "error": str(exc)[:300]})
        except Exception:
            row["error"] = traceback.format_exc()[-1500:]
        return row

    rows = []
    with ThreadPoolExecutor(args.workers) as pool:
        for row in pool.map(one, gated):
            rows.append(row)
            with (out_dir / "pairs.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {}
    for arm in ("sheet", "oracle"):
        ps = [p for r in rows for p in r["pairs"] if p["arm"] == arm and "error" not in p]
        if ps:
            per_unit = [sum(p["net"] for p in r["pairs"] if p["arm"] == arm and "error" not in p) for r in rows]
            summary[arm] = {"judged": len(ps), "better": sum(p["net"] > 0 for p in ps), "tie": sum(p["net"] == 0 for p in ps),
                            "worse": sum(p["net"] < 0 for p in ps), "mean_net": round(sum(p["net"] for p in ps) / len(ps), 3),
                            "units_net_positive": sum(x > 0 for x in per_unit), "units_net_negative": sum(x < 0 for x in per_unit)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    d = sub.add_parser("design")
    d.add_argument("--name", required=True)
    d.add_argument("--min-entries", type=int, default=8)
    d.add_argument("--max-entries", type=int, default=15)
    d.add_argument("--merge-cos", type=float, default=0.79)
    d.add_argument("--max-cluster", type=int, default=5, help="larger clusters are split (complete linkage within)")
    d.add_argument("--workers", type=int, default=4)
    d.add_argument("--resume", action="store_true", help="reuse raw_entries.json of an earlier run")
    d.set_defaults(func=cmd_design)
    lab = sub.add_parser("label")
    lab.add_argument("--name", required=True)
    lab.add_argument("--n-train", type=int, default=30)
    lab.add_argument("--n-val", type=int, default=40)
    lab.add_argument("--n-candidates", type=int, default=6)
    lab.add_argument("--workers", type=int, default=4)
    lab.set_defaults(func=cmd_label)
    ev = sub.add_parser("evaluate")
    ev.add_argument("--name", required=True)
    ev.add_argument("--thresholds", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    ev.set_defaults(func=cmd_evaluate)
    ef = sub.add_parser("effect")
    ef.add_argument("--name", required=True)
    ef.add_argument("--tag", default="v1", help="output folder effect_<tag>")
    ef.add_argument("--exam", action="append", help="default: validation exams 2014-2015")
    ef.add_argument("--threshold", type=float, default=0.3)
    ef.add_argument("--n-candidates", type=int, default=6)
    ef.add_argument("--per-query", type=int, default=2)
    ef.add_argument("--max-units", type=int, default=30)
    ef.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    ef.add_argument("--no-oracle", dest="oracle", action="store_false")
    ef.add_argument("--workers", type=int, default=4)
    ef.set_defaults(func=cmd_effect)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
