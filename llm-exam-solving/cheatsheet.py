"""Cheat-sheet store and BM25 retrieval.

A cheat sheet is a JSON file:
    {"version": 3, "entries": [{"id": "e0007", "title": ..., "keywords": [...], "content": ...,
                                "origin": {...}}, ...]}

Entries are short, general notes (facts, formulas, standard procedures) written by the miner
(cheatsheet_miner.py). For a problem, the solver receives the top-k entries ranked by BM25
between the problem text (name + page text, like the past-exam RAG query) and each entry's
title, keywords and content, one query per subpart (subpart_retrieval.py), merged round-robin.
Keywords count twice, so the miner can steer retrieval by listing the German and English terms
an exam would use.
"""
import hashlib
import json
import threading
from pathlib import Path

from past_exams_rag import BM25Index
from subpart_retrieval import round_robin

MAX_CONTENT_CHARS = 1200

HEADER = ("Reference notes (a cheat sheet of general chemistry knowledge selected for this problem). "
          "They may or may not apply; use them where they help and solve the problem with its own data.")


def empty_sheet():
    return {"version": 0, "entries": []}


def load_sheet(path):
    sheet = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_sheet(sheet)
    return sheet


def save_sheet(sheet, path):
    validate_sheet(sheet)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(sheet, indent=2, ensure_ascii=False) + "\n"
    Path(path).write_text(data, encoding="utf-8")
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def validate_sheet(sheet):
    if not isinstance(sheet, dict) or not isinstance(sheet.get("entries"), list):
        raise ValueError("cheat sheet must be {'version': int, 'entries': [...]}")
    ids = set()
    for e in sheet["entries"]:
        for field in ("id", "title", "content"):
            if not isinstance(e.get(field), str) or not e[field].strip():
                raise ValueError(f"cheat-sheet entry without {field}: {e}")
        if not isinstance(e.get("keywords", []), list):
            raise ValueError(f"{e['id']}: keywords must be a list")
        if e["id"] in ids:
            raise ValueError(f"duplicate cheat-sheet entry id {e['id']}")
        ids.add(e["id"])


def entry_search_text(entry):
    keywords = " ".join(entry.get("keywords", []))
    return "\n".join([entry["title"], keywords, keywords, entry["content"]])


def retrieve(sheet, query, top_k=4):
    """Top-k entries for one query: [(score, entry)], best first."""
    entries = sheet["entries"]
    ranked = BM25Index([entry_search_text(e) for e in entries]).rank(query) if entries else []
    return [(score, entries[i]) for score, i in ranked[:top_k]]


def retrieve_subparts(sheet, queries, per_query=2, cap=8):
    """Subpart-level retrieval: queries = [(label, text)] from subpart_retrieval.subpart_queries.
    Returns [(score, entry, label)] merged round-robin over the queries."""
    entries = sheet["entries"]
    if not entries:
        return []
    index = BM25Index([entry_search_text(e) for e in entries])
    rankings, best = [], {}
    for label, text in queries:
        ranked = index.rank(text)[:per_query + 10]   # extra depth: fall through to unseen hits
        rankings.append((label, [i for _, i in ranked]))
        for score, i in ranked:
            best[(i, label)] = score
    return [(best[(i, label)], entries[i], label) for i, label in round_robin(rankings, cap, per_query)]


def entry_doc(entry):
    """Text that is embedded and reranked for an entry (as in cheatsheet_designer.py)."""
    return f"{entry['title']}\n{entry['content']}"


_QWEN = None
_QWEN_LOCK = threading.Lock()


def retrieve_subparts_qwen(sheet, queries, per_query=2, cap=8, threshold=0.5, n_candidates=6):
    """Like retrieve_subparts(), ranked by Qwen embedding candidates + reranker; only entries with a
    reranker score >= threshold (the gate of cheatsheet_designer.py effect). [(score, entry, label)]"""
    global _QWEN
    entries = sheet["entries"]
    if not entries:
        return []
    with _QWEN_LOCK:      # one Retriever per process, see past_exams_rag._qwen()
        if _QWEN is None:
            from gated_retrieval import Retriever
            _QWEN = Retriever()
    docs = [entry_doc(e) for e in entries]
    rankings, best = [], {}
    for label, text in queries:
        hits = _QWEN.retrieve(text, docs, n_candidates, threshold, n_candidates)
        rankings.append((label, [i for _, i in hits]))
        for score, i in hits:
            best[(i, label)] = score
    return [(best[(i, label)], entries[i], label) for i, label in round_robin(rankings, cap, per_query)]


def render(selected):
    parts = [HEADER, "<cheat_sheet>"]
    for _, e in selected:
        parts.append(f"### {e['title']}\n{e['content'].strip()}")
    parts.append("</cheat_sheet>")
    return "\n\n".join(parts)


def problem_cheatsheet_content(path, queries, cap=8, per_query=2, retriever="bm25", threshold=0.5):
    """For pipeline.solve(): (content item or None, metadata for the run log).
    queries: [(label, text)] per subpart (see subpart_retrieval.subpart_queries)."""
    sheet = load_sheet(path)
    if retriever == "qwen":
        selected = retrieve_subparts_qwen(sheet, queries, per_query, cap, threshold)
    elif retriever == "bm25":
        selected = retrieve_subparts(sheet, queries, per_query, cap)
    else:
        raise ValueError(f"unknown cheat-sheet retriever {retriever!r}")
    meta = {"sheet_file": str(path), "sheet_version": sheet.get("version"), "cap": cap, "per_query": per_query,
            "retriever": retriever, "threshold": threshold if retriever == "qwen" else None,
            "queries": [label for label, _ in queries],
            "selected": [{"id": e["id"], "title": e["title"], "subpart": label, "score": round(s, 3)}
                         for s, e, label in selected]}
    if not selected:
        return None, meta
    return {"type": "text", "text": render([(s, e) for s, e, _ in selected])}, meta
