# This file is part of the past-exams feature.
"""Prepare past-exam RAG packs, retrieve examples and run the original solver.

English question/title metadata is indexed twice alongside original German PDF
text; emitted context contains only original source-page text. This is lexical,
not semantic, retrieval. BM25 uses k1=1.2, b=0.75 and Lucene's positive IDF:
https://lucene.apache.org/core/9_12_1/core/org/apache/lucene/search/similarities/BM25Similarity.html
"""
import argparse
from collections import Counter
from dataclasses import asdict, replace
import hashlib
import json
import math
import os
from pathlib import Path
import re
import unicodedata

import pymupdf

from utils import RunConfig

REFERENCE_EXAMS = tuple(f"ac_praktikum_{year}_{season}"
                        for year in range(2010, 2016) for season in ("S", "W"))
TARGET_EXAMS = tuple(f"ac_praktikum_{year}_{season}"
                     for year in range(2016, 2020) for season in ("S", "W")) + (
                         "ac_praktikum_2021_S", "ac_praktikum_2022_S", "ac_praktikum_2023_W")

_BM25_K1 = 1.2
_BM25_B = 0.75

_STOPWORDS = set("""a an and are as at be by for from has have in into is it its of on or that the their
these this to using was were what which with you your answer answers exam exams question questions
solution solutions task tasks points page pages start end calculate determine find given show use der die das den dem des
ein eine einer einem einen und oder mit von zu zur zum im in ist sind wird werden wie was welche
welcher welches sie ihr ihre ihren einer auf aus bei als auch sich es durch nach vor nicht nur fuer
fur für über über sowie aufgabe aufgaben antwort antworten loesung lösung loesungen lösungen punkte
berechnen bestimmen geben zeigen folgende folgenden gegeben verwenden schriftliche kontrolle praktikum
""".split())
_INSTRUCTIONS = (
    "Historical exam questions and supplied master solutions below are selected reference examples. "
    "Solve only the current requested task using its own data; do not copy historical numerical answers. "
    "These are original PDF page texts, not grading criteria. Diagrams and layout are not preserved. "
    "Shared source pages appear once; source-page labels identify all context for each selected problem."
)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _is_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _natural(value):
    return tuple((0, int(part)) if part.isdigit() else (1, part)
                 for part in re.split(r"(\d+)", value))


def _tokens(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return [word for word in re.findall(r"[^\W_]+", normalized)
            if len(word) > 1 and not word.isdecimal() and word not in _STOPWORDS]


def _problem_text(document, seen=None):
    seen = set() if seen is None else seen
    exam, problem, pages = document["exam_id"], document["problem_id"], document["pages"]
    lines = [f"=== Historical exam: {exam}; problem: {problem}; source pages: {', '.join(map(str, pages))} ==="]
    for page, text in zip(pages, document["page_texts"]):
        if (exam, page) not in seen:
            lines.append(f"--- {exam}: page {page} ---\n{text}")
            seen.add((exam, page))
    return "\n\n".join(lines)


def _render(documents):
    seen = set()
    return (_INSTRUCTIONS + "\n\n<historical_exam_references>\n" +
            "\n\n".join(_problem_text(document, seen) for document in documents) +
            "\n</historical_exam_references>")


def validate_rag_pack(pack):
    """Validate a portable index; the caller separately verifies its file hash."""
    if not isinstance(pack, dict) or type(pack.get("schema_version")) is not int or pack["schema_version"] != 1 or pack.get("mode") != "rag_bm25":
        raise ValueError("Expected a version 1 rag_bm25 reference pack")
    ids = pack.get("exam_ids")
    if not isinstance(ids, list) or not ids or ids != [exam for exam in REFERENCE_EXAMS if exam in ids]:
        raise ValueError("RAG exams must be unique, ordered and from the 12 older exams")
    sources = pack.get("sources")
    if not isinstance(sources, list) or len(sources) != len(ids):
        raise ValueError("Expected one RAG source per exam")
    by_exam = {}
    for exam, source in zip(ids, sources):
        if (not isinstance(source, dict) or source.get("exam_id") != exam or
                source.get("filename") != f"{exam}_solution.pdf" or
                not _is_digest(source.get("sha256")) or not _is_digest(source.get("draft_sha256")) or
                type(source.get("pages")) is not int or source["pages"] < 1):
            raise ValueError(f"Invalid RAG source identity, hashes or page count: {exam}")
        by_exam[exam] = source
    documents = pack.get("documents")
    if not isinstance(documents, list) or not documents:
        raise ValueError("RAG documents must be a nonempty list")
    keys, page_catalog = [], {}
    for document in documents:
        if not isinstance(document, dict) or document.get("exam_id") not in by_exam:
            raise ValueError("RAG document uses an unknown or forbidden exam")
        exam, problem = document["exam_id"], document.get("problem_id")
        if not isinstance(problem, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", problem):
            raise ValueError("Invalid RAG problem identifier")
        if document.get("document_id") != f"{exam}/{problem}":
            raise ValueError("RAG document identity does not match its exam/problem")
        source = by_exam[exam]
        if document.get("source_sha256") != source["sha256"] or document.get("draft_sha256") != source["draft_sha256"]:
            raise ValueError("RAG document/source hashes differ")
        pages, texts = document.get("pages"), document.get("page_texts")
        if (not isinstance(pages, list) or not pages or
                any(type(page) is not int or not 1 <= page <= source["pages"] for page in pages) or
                pages != sorted(set(pages)) or not isinstance(texts, list) or len(texts) != len(pages) or
                any(not isinstance(text, str) or not text.strip() for text in texts)):
            raise ValueError("Invalid RAG source pages or page text")
        shared = document.get("shared_pages")
        if not isinstance(shared, list) or any(type(page) is not int or page not in pages for page in shared) or shared != sorted(set(shared)):
            raise ValueError("Invalid shared appendix pages")
        if not isinstance(document.get("search_text"), str) or not document["search_text"].strip():
            raise ValueError("Empty RAG search text")
        for page, text in zip(pages, texts):
            if page_catalog.setdefault((exam, page), text) != text:
                raise ValueError("Conflicting text for the same RAG source page")
        keys.append((ids.index(exam), _natural(problem)))
    if keys != sorted(set(keys)) or {document["exam_id"] for document in documents} != set(ids):
        raise ValueError("RAG documents must be unique, ordered and cover each source exam")
    chars = sum(len(_problem_text(document)) for document in documents)
    if type(pack.get("chars")) is not int or pack["chars"] != chars:
        raise ValueError("RAG character count does not match its problem documents")
    return pack


def build_rag_pack(rubrics_root: Path, count: int = 12):
    """Use only validated older source PDFs and hash-verified grouping metadata."""
    if type(count) is not int or not 1 <= count <= len(REFERENCE_EXAMS):
        raise ValueError("Reference count must be an integer from 1 to 12")
    selected = REFERENCE_EXAMS[-count:]
    documents, sources = [], []
    for exam in selected:
        bundle = Path(rubrics_root) / "ac_praktikum" / f"{exam}_solution" / "bundle"
        provenance = json.loads((bundle / "provenance.json").read_text(encoding="utf-8"))
        generation = provenance.get("generation", {})
        if generation.get("exam_has_solutions") is not True or generation.get("allow_generated_solutions") is not False:
            raise ValueError(f"{exam}: expected supplied combined exam and master solutions")
        recorded = provenance.get("sources", {}).get("solutions", {})
        if recorded.get("original_filename") != f"{exam}_solution.pdf" or recorded.get("copy_path") != "Sources/solutions.pdf":
            raise ValueError(f"{exam}: solution source identity does not match the allowed exam")
        pdf_bytes = (bundle / "Sources" / "solutions.pdf").read_bytes()
        pdf_sha = _sha(pdf_bytes)
        if recorded.get("sha256") != pdf_sha:
            raise ValueError(f"{exam}: source PDF SHA256 mismatch")
        expected_id = f"{exam}_solution_{pdf_sha[:8]}"
        if provenance.get("exam_id") != expected_id:
            raise ValueError(f"{exam}: provenance exam identity does not match its source")
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf:
            if len(pdf) < 1 or recorded.get("page_count") != len(pdf):
                raise ValueError(f"{exam}: source page count mismatch")
            page_texts = [page.get_text("text", sort=True).strip() for page in pdf]
        if not any(page_texts):
            raise ValueError(f"{exam}: no extractable text; text-only references cannot include this exam")
        source = {"exam_id": exam, "filename": recorded["original_filename"],
                  "sha256": pdf_sha, "pages": len(page_texts),
                  "empty_text_pages": [i for i, text in enumerate(page_texts, 1) if not text]}
        draft_bytes = (bundle / "draft.json").read_bytes()
        draft_sha = _sha(draft_bytes)
        if provenance.get("artifacts", {}).get("draft.json") != draft_sha:
            raise ValueError(f"{exam}: draft SHA256 mismatch")
        draft = json.loads(draft_bytes)
        if not isinstance(draft, dict) or draft.get("exam_id") != expected_id:
            raise ValueError(f"{exam}: draft/provenance exam identity mismatch")
        groups = {}
        tasks = draft.get("tasks")
        if not isinstance(tasks, list) or not tasks:
            raise ValueError(f"{exam}: no task grouping metadata")
        for task in tasks:
            if not isinstance(task, dict):
                raise ValueError(f"{exam}: invalid task grouping metadata")
            problem = task.get("problem_id")
            if not isinstance(problem, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", problem):
                raise ValueError(f"{exam}: invalid problem grouping")
            group = groups.setdefault(problem, {"pages": set(), "metadata": []})
            for field in ("question_pages", "solution_pages"):
                pages = task.get(field)
                if not isinstance(pages, list) or any(type(page) is not int or not 1 <= page <= len(page_texts) for page in pages):
                    raise ValueError(f"{exam}: invalid {field}")
                group["pages"].update(pages)
            for field in ("title", "question"):
                value = task.get(field, "")
                if not isinstance(value, str):
                    raise ValueError(f"{exam}: invalid question/title metadata")
                group["metadata"].append(value)
        assigned = set().union(*(group["pages"] for group in groups.values()))
        shared = [page for page, text in enumerate(page_texts, 1) if page not in assigned and
                  re.search(r"\b(?:konstanten|constants)\b", text, re.IGNORECASE)]
        for problem in sorted(groups, key=_natural):
            group = groups[problem]
            if not group["pages"]:
                raise ValueError(f"{exam}/{problem}: no original source pages")
            pages = sorted(group["pages"] | set(shared))
            metadata = "\n".join(group["metadata"])
            search = "\n".join([metadata, metadata] + [page_texts[page - 1] for page in sorted(group["pages"])])
            documents.append({"document_id": f"{exam}/{problem}", "exam_id": exam, "problem_id": problem,
                              "pages": pages, "shared_pages": shared,
                              "page_texts": [page_texts[page - 1] or "[No extractable text on this source page; visual content is unavailable.]" for page in pages],
                              "search_text": search, "source_sha256": source["sha256"], "draft_sha256": draft_sha})
        sources.append({**source, "draft_sha256": draft_sha})
    pack = {"schema_version": 1, "mode": "rag_bm25", "exam_ids": list(selected),
            "sources": sources, "documents": documents,
            "chars": sum(len(_problem_text(document)) for document in documents)}
    return validate_rag_pack(pack)


def load_rag_pack(path: Path, expected_sha256: str):
    """Load a RAG pack only when its exact bytes match the recorded SHA256."""
    if not _is_digest(expected_sha256):
        raise ValueError("Expected a lowercase SHA256 for the RAG pack")
    data = Path(path).read_bytes()
    if _sha(data) != expected_sha256:
        raise ValueError("RAG pack SHA256 mismatch")
    return validate_rag_pack(json.loads(data.decode("utf-8")))


def write_rag_pack(pack, path: Path):
    """Write a new RAG pack and return its file SHA256; never replace a file."""
    validate_rag_pack(pack)
    data = (json.dumps(pack, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as output:
        output.write(data)
    return _sha(data)


def retrieve_reference_content(pack, query: str, top_k: int = 3):
    """Return the highest-scoring complete problem groups, without a size cap."""
    validate_rag_pack(pack)
    if not isinstance(query, str) or type(top_k) is not int or top_k < 1:
        raise ValueError("RAG query must be text and top_k must be a positive integer")
    query_terms = sorted(set(_tokens(query)))
    documents = pack["documents"]
    metadata = {"mode": "rag_bm25", "retrieval_version": "bm25_v2", "k1": _BM25_K1, "b": _BM25_B,
                "query_sha256": _sha(query.encode("utf-8")),
                "top_k": top_k, "matching_documents": 0,
                "selected": [], "characters": 0, "reason": "empty_query"}
    if not query_terms:
        return None, metadata
    counts = [Counter(_tokens(document["search_text"])) for document in documents]
    lengths = [sum(count.values()) for count in counts]
    average_length = sum(lengths) / len(lengths)
    frequency = {term: sum(term in count for count in counts) for term in query_terms}
    ranked = []
    for index, count in enumerate(counts):
        score = 0.0
        for term in query_terms:
            tf = count.get(term, 0)
            if tf:
                idf = math.log(1 + (len(documents) - frequency[term] + 0.5) / (frequency[term] + 0.5))
                score += idf * tf * (_BM25_K1 + 1) / (tf + _BM25_K1 * (1 - _BM25_B + _BM25_B * lengths[index] / average_length))
        if score > 0 and math.isfinite(score):
            ranked.append((score, index))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    metadata["matching_documents"] = len(ranked)
    selected = []
    for score, index in ranked[:top_k]:
        document = documents[index]
        selected.append(document)
        metadata["selected"].append({key: document[key] for key in
                                     ("document_id", "exam_id", "problem_id", "pages", "shared_pages", "source_sha256", "draft_sha256")} | {"score": score})
    text = _render(selected) if selected else ""
    metadata["reason"] = "selected" if selected else "no_matching_documents"
    metadata["characters"] = len(text)
    return ({"type": "text", "text": text} if selected else None), metadata


def problem_reference_content(path, expected_sha256, query, top_k=3):
    """Load the verified corpus and return context plus source/retrieval metadata."""
    pack = load_rag_pack(path, expected_sha256)
    content, metadata = retrieve_reference_content(pack, query, top_k=top_k)
    return content, {"exam_ids": pack["exam_ids"], "sha256": expected_sha256, **metadata}


SOLVER_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SOLVER_DIR / "out"
RAG_DIR = RESULTS_DIR / "ac_praktikum"


def positive_integer(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Build a RAG pack without model calls.")
    prepare.add_argument("--count", type=int, choices=range(1, 13), default=12)
    prepare.add_argument("--rubrics", type=Path, default=SOLVER_DIR.parent / "rubric-generation/out/rubrics")
    prepare.add_argument("--output", type=Path)
    run = commands.add_parser("run", help="Run the original solver with past-exam RAG.")
    run.add_argument("--model", required=True, help="Exact SwissAI model ID.")
    run.add_argument("--exam", action="append", choices=TARGET_EXAMS, required=True)
    run.add_argument("--name", required=True, help="New output folder name under llm-exam-solving/out.")
    run.add_argument("--pack", type=Path, default=RAG_DIR / "rag-12.json", help="RAG pack; default: out/ac_praktikum/rag-12.json.")
    run.add_argument("--repeats", type=positive_integer, default=1)
    run.add_argument("--top-k", type=positive_integer, default=3)
    run.add_argument("--use-images", action="store_true")
    run.add_argument("--use-coding", action="store_true")
    run.add_argument("--image-generation", action="store_true")
    run.add_argument("--dry-run", action="store_true", help="Print settings/destinations without credentials or API calls.")
    args = parser.parse_args(argv)

    if args.command == "prepare":
        output = (args.output or RAG_DIR / f"rag-{args.count}.json").resolve()
        if not output.is_relative_to(RESULTS_DIR.resolve()):
            raise ValueError("Keep generated RAG packs under llm-exam-solving/out.")
        pack = build_rag_pack(args.rubrics, args.count)
        digest = write_rag_pack(pack, output)
        print(json.dumps({"path": str(output), "mode": pack["mode"], "sha256": digest,
                          "exam_ids": pack["exam_ids"], "characters": pack["chars"]}, indent=2))
        return 0

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.name):
        raise ValueError("Use only letters, numbers, '_' or '-' in the run name.")
    if len(args.exam) != len(set(args.exam)):
        raise ValueError("Choose distinct target exams.")
    destination = RESULTS_DIR / args.name
    if destination.exists():
        raise FileExistsError(f"Choose a new run name; output already exists: {destination}")
    pack_path = args.pack.resolve()
    digest = hashlib.sha256(pack_path.read_bytes()).hexdigest()
    mode = load_rag_pack(pack_path, digest)["mode"]
    pdfs, names = [], []
    for repeat in range(1, args.repeats + 1):
        for exam in args.exam:
            pdf = SOLVER_DIR / "exams/ac_praktikum" / f"{exam}.pdf"
            if not pdf.is_file():
                raise FileNotFoundError(pdf)
            pdfs.append(str(pdf.resolve()))
            prefix = f"{args.name}/repeat-{repeat:02d}" if args.repeats > 1 else args.name
            names.append(f"{prefix}/{exam}")

    previous_directory = Path.cwd()
    os.chdir(SOLVER_DIR)  # The original renderer resolves MathJax from this directory.
    try:
        from exam_solving import NATIVE_REASONING_MODELS, NATIVE_TOOL_MODELS, solve_all
        config = RunConfig(model=args.model, use_images=args.use_images, use_coding=args.use_coding,
                           image_generation=args.image_generation,
                           native_tool_calls=args.model in NATIVE_TOOL_MODELS,
                           history_reasoning="native" if args.model in NATIVE_REASONING_MODELS else "content",
                           past_exam_reference_file=str(pack_path),
                           past_exam_reference_sha256=digest, past_exam_top_k=args.top_k)
        if args.dry_run:
            print(json.dumps({"mode": mode, "config": asdict(config),
                              "outputs": [str(RESULTS_DIR / name) for name in names]}, indent=2))
            return 0
        from dotenv import load_dotenv
        import openai
        from streaming_client import StreamingClient
        load_dotenv(SOLVER_DIR / ".env")
        load_dotenv(SOLVER_DIR.parent / "rubric-generation/.env")
        if not os.environ.get("SWISSAI_RESEARCH_API_KEY"):
            raise ValueError("Set SWISSAI_RESEARCH_API_KEY in the environment or an existing .env file.")
        with openai.Client(api_key=os.environ["SWISSAI_RESEARCH_API_KEY"],
                           base_url="https://api.swissai.svc.cscs.ch/v1", max_retries=0) as api:
            solve_all(StreamingClient(api), [args.model] * len(names), pdfs, names,
                      [replace(config) for _ in names])
        return 0
    finally:
        os.chdir(previous_directory)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
