"""Subpart-level retrieval queries, shared by the past-exam RAG and the cheat sheet.

Instead of one query made of the whole problem text, a problem is split into its subparts
(subtask_splitter.py) and every subpart gets its own BM25 query. A substantial problem intro
(story, given data) gets one extra query. Results are merged round-robin: the best hit of
every query first, then the second-best of every query, ... up to a total cap, so all subparts
are covered before any one subpart gets a second item.
"""
import re

from subtask_splitter import split_problem

MIN_INTRO_CHARS = 150


def problem_number(task_name):
    m = re.search(r"Aufgabe\s+(\d+)", task_name or "")
    return int(m.group(1)) if m else None


def split_task(task_name, page_texts, expected=None):
    """split_problem() for a TOC task, or None when its number or subparts cannot be found.
    expected: subpart letters known from the rubric (TOC "subparts"), see split_problem()."""
    n = problem_number(task_name)
    if n is None:
        return None
    res = split_problem(page_texts, n, n + 1, expected=expected)
    return res if res["parts"] else None


def subpart_queries(task_name, page_texts, expected=None):
    """[(label, query text), ...] for one problem.

    page_texts: [(page number, text)] of the problem's pages. Falls back to one query of the
    whole problem text when the problem number or its subparts cannot be found."""
    res = split_task(task_name, page_texts, expected)
    if res is not None:
        head = f"{task_name}\n{res['intro']}".strip()
        queries = [(p["label"], p["text"]) for p in res["parts"]]
        if len(res["intro"]) >= MIN_INTRO_CHARS:
            queries.insert(0, ("intro", head))
        else:   # short intro ("2) Fragen aus Ihren Moodle-Übungen"): context for the first subpart
            queries[0] = (queries[0][0], head + "\n" + queries[0][1])
        return queries
    return [("all", task_name + "\n" + "\n".join(t for _, t in page_texts))]


def round_robin(rankings, cap, per_query=None):
    """rankings: [(label, [key, ...best first]), ...] -> [(key, label)] unique, at most cap items.

    Round r gives every query its next not-yet-taken key (so a subpart whose best hit was
    already taken by another subpart gets its next-best one); each query adds at most
    per_query keys."""
    out, seen = [], set()
    pos = [0] * len(rankings)
    taken = [0] * len(rankings)
    while len(out) < cap:
        progress = False
        for q, (label, keys) in enumerate(rankings):
            if per_query is not None and taken[q] >= per_query:
                continue
            while pos[q] < len(keys) and keys[pos[q]] in seen:
                pos[q] += 1
            if pos[q] < len(keys):
                seen.add(keys[pos[q]])
                out.append((keys[pos[q]], label))
                taken[q] += 1
                progress = True
                if len(out) >= cap:
                    break
        if not progress:
            break
    return out
