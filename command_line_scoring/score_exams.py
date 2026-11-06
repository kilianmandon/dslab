#!/usr/bin/env python3
"""Score whole exams with two PDF inputs and the shared configurable manifest.

Default layout: Rubrics/rubric.pdf, Prompts/prompt.txt, RawExams, evals.
Paths are relative to exam_config.json, not to this script or the shell cwd.
No OCR or normalization is performed. Swiss AI renders every PDF page locally.

Run --check first. Live scoring requires approved_for_scoring=true. Existing
scores are skipped ONLY when valid and matched to a provenance sidecar. Use a
fresh --output-dir for changed inputs/settings; old source JSON is never edited.
The contract remains grades + exam-level human_review_recommended/reason.

Concurrency: all model requests in this process go through one shared RateLimiter
(RATE_LIMITER; default 14 concurrent, 12 per minute; override with
SCORING_MAX_CONCURRENT / SCORING_MAX_CALLS_PER_MINUTE). HTTP 429 responses pause
every thread via the limiter and the request is retried. --workers grades several
submissions of one exam in parallel threads; score_all.py runs several exams in
threads of the same process, so they all share the limiter. Local PDF work runs
under a global lock (see pdf_inputs.install_pymupdf_lock).
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
import contextvars
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import hashlib
import importlib.metadata
from pathlib import Path
import os
import re
import sys
import threading
import time
from typing import Any, Callable
from urllib.parse import urlsplit

from exam_common import (VERSION, Config, ExamError, discover, generated_prompt,
                         json_bytes, load_config, load_json, output_schema,
                         sha256, strict_loads, validate_result, write_new)
from pdf_inputs import PDFInput, check_pair, install_pymupdf_lock, read_pdf, validate_rubric
from rate_limiter import RateLimiter


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


# One limiter per process, shared by every thread (and by score_all.py, which imports
# this module once and calls run() for each exam).
RATE_LIMITER = RateLimiter(max_calls=_env_int("SCORING_MAX_CALLS_PER_MINUTE", 12), period=60.0,
                           max_concurrent=_env_int("SCORING_MAX_CONCURRENT", 14))
MAX_RATE_LIMIT_ATTEMPTS = _env_int("SCORING_RATE_LIMIT_ATTEMPTS", 8)
DEFAULT_RATE_LIMIT_WAIT = 15.0


@dataclass(frozen=True)
class Settings:
    provider: str
    endpoint: str
    deployment: str
    effort: str
    max_tokens: int
    timeout: float
    retries: int
    pdf_detail: str
    api_key: str = field(repr=False)
    pdf_dpi: int = 120

    def public_record(self) -> dict[str, Any]:
        # No API key, key hash, or raw .env text is recorded. Endpoint is hashed
        # because resource names may themselves be internal information.
        record = {"provider": self.provider, "endpoint_sha256": sha256(self.endpoint.encode()),
                "deployment": self.deployment, "reasoning_effort": self.effort,
                "max_output_tokens": self.max_tokens, "timeout_seconds": self.timeout,
                "sdk_max_retries": self.retries, "pdf_detail": self.pdf_detail}
        if self.provider == "swissai":
            from swiss_ai import rendering_record
            record.update(rendering_record(self.pdf_dpi))
            adapter = Path(__file__).resolve().with_name("swiss_ai.py")
            record["adapter_sha256"] = sha256(adapter.read_bytes())
            try:
                record["pymupdf_version"] = importlib.metadata.version("pymupdf")
            except importlib.metadata.PackageNotFoundError:
                record["pymupdf_version"] = "not-installed"
        return record


def required_env(key: str) -> str:
    value = os.getenv(key, "").strip()
    if not value or "REPLACE_ME" in value or "YOUR-" in value or "YOUR_" in value:
        raise ExamError(f"Configure {key}; placeholder or empty values cannot be used")
    return value


def azure_base_url(value: str) -> str:
    parsed = urlsplit(value.strip())
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ExamError("Azure endpoint must be an HTTPS resource URL without credentials/query/fragment")
    if parsed.path.rstrip("/") not in ("", "/openai/v1"):
        raise ExamError("Azure endpoint must be a resource root or end in /openai/v1/")
    return f"https://{parsed.netloc}/openai/v1/"


_SETTINGS_LOCK = threading.Lock()


def settings(root: Path) -> Settings:
    try:
        from dotenv import dotenv_values, load_dotenv
    except ImportError as exc:
        raise ExamError("Install requirements.txt in your venv") from exc
    with _SETTINGS_LOCK:  # os.environ is process-wide; avoid interleaved .env loading
        load_dotenv(root / ".env", override=False)
        provider = os.getenv("SCORING_PROVIDER", "azure").strip().lower()
        if provider not in ("azure", "openai", "swissai"):
            raise ExamError("SCORING_PROVIDER must be azure, openai or swissai")
        swiss = provider == "swissai"
        if swiss:
            # Reuse the existing generator credentials when this checkout has them.
            # Only Swiss settings are fallback values; shell and exam values win.
            fallback = Path(__file__).resolve().parents[1] / "rubric-generation" / ".env"
            for name, value in dotenv_values(fallback).items():
                if name.startswith("SWISSAI_") and value is not None:
                    os.environ.setdefault(name, value)
    prefix = "SWISSAI" if swiss else "AZURE_OPENAI" if provider == "azure" else "OPENAI"
    key = required_env("SWISSAI_RESEARCH_API_KEY" if swiss else prefix + "_API_KEY")
    print(f'API Key: {key}')
    if swiss:
        endpoint = "https://api.swissai.svc.cscs.ch/v1"
        deployment = os.getenv("SWISSAI_MODEL", "RCP-AIaaS/zai-org/GLM-5.3-Flash").strip()
        if not deployment:
            raise ExamError("Configure SWISSAI_MODEL; an empty model cannot be used")
    else:
        endpoint = azure_base_url(required_env("AZURE_OPENAI_ENDPOINT")) if provider == "azure" else "https://api.openai.com/v1/"
        deployment = required_env("AZURE_OPENAI_DEPLOYMENT" if provider == "azure" else "OPENAI_MODEL")
    effort = os.getenv(prefix + "_REASONING_EFFORT", "low" if swiss else "high").strip()
    try:
        max_tokens = int(os.getenv(prefix + "_MAX_OUTPUT_TOKENS", "48000" if swiss else "30000"))
        timeout = float(os.getenv(prefix + "_TIMEOUT_SECONDS", "600" if swiss else "900"))
        retries = int(os.getenv("SCORING_MAX_RETRIES", "2"))
        dpi = int(os.getenv("SWISSAI_PDF_DPI", "120")) if swiss else 120
    except ValueError as exc:
        raise ExamError("Invalid numeric token/timeout/retry setting") from exc
    if not max_tokens > 0 or not 0 < timeout <= 86400 or not 0 <= retries <= 10:
        raise ExamError("Positive token cap and finite timeout <=86400 required; retries must be in 0..10")
    if swiss and not 60 <= dpi <= 180:
        raise ExamError("SWISSAI_PDF_DPI must be in 60..180")
    detail = os.getenv("SCORING_PDF_DETAIL", "").strip().lower()
    if detail not in ("", "auto", "low", "high"):
        raise ExamError("SCORING_PDF_DETAIL must be blank, auto, low or high")
    return Settings(provider, endpoint, deployment, effort, max_tokens, timeout, retries, detail, key, dpi)


def code_fingerprint() -> dict[str, str]:
    root = Path(__file__).resolve().parent
    return {name: sha256((root / name).read_bytes()) for name in
            ("score_exams.py", "exam_common.py", "pdf_inputs.py", "normalize_exam_pdfs.py")}


def library_versions() -> dict[str, str]:
    result = {"python": ".".join(str(x) for x in sys.version_info[:3])}
    for name in ("openai", "python-dotenv", "pypdf"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = "not-installed"
    return result


def fingerprint(config: Config, rubric: PDFInput, prompt: str, exam: PDFInput,
                request: dict[str, Any] | None, runtime: dict[str, Any] | None = None) -> dict[str, Any]:
    result = {"toolkit_version": VERSION, "exam_id": config.raw["exam_id"],
              "config_sha256": config.config_sha256, "manifest_sha256": config.manifest_sha256,
              "rubric_sha256": rubric.sha256, "prompt_sha256": sha256(prompt.encode("utf-8")),
              "exam_sha256": exam.sha256, "exam_filename": exam.path.name,
              "source_code_sha256": code_fingerprint(), "library_versions": library_versions()}
    if request is not None:
        result["request"] = request
    if runtime is not None:
        result["runtime"] = runtime
    return result


def provenance_path(output: Path) -> Path:
    return output.parent / ".provenance" / output.name


def existing_status(output: Path, config: Config, expected: dict[str, Any]) -> str:
    """Return pending or complete; ambiguity/mismatch is a hard stop, not a regrade."""
    sidecar = provenance_path(output)
    for path in (output, sidecar):
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ExamError(f"Not an ordinary output/provenance file: {path}")
    if not output.exists():
        if sidecar.exists():
            raise ExamError(f"Orphan provenance record: {sidecar}; use a fresh output directory")
        return "pending"
    raw = output.read_bytes()
    validate_result(strict_loads(raw.decode("utf-8-sig")), config)
    if not sidecar.exists():
        raise ExamError(f"{output.name}: no provenance record; not silently reused. Use a fresh --output-dir")
    record = load_json(sidecar)
    if not isinstance(record, dict) or record.get("schema_version") != 1:
        raise ExamError(f"{sidecar}: unsupported provenance record")
    if record.get("result_sha256") != sha256(raw):
        raise ExamError(f"{output.name}: result hash differs from provenance; preserve edits separately")
    actual = record.get("fingerprint")
    if not isinstance(actual, dict):
        raise ExamError(f"{sidecar}: missing input fingerprint")
    if actual.get("runtime") != expected.get("runtime"):
        raise ExamError(f"{output.name}: changed runtime; use a fresh --output-dir")
    for key, value in expected.items():
        if actual.get(key) != value:
            raise ExamError(f"{output.name}: changed {key}; use a fresh --output-dir")
    return "complete"


# --------------------------------------------------------------------------- rate limiting

def _exception_chain(exc: BaseException):
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        yield exc
        exc = exc.__cause__ or exc.__context__


def is_rate_limited(exc: BaseException) -> bool:
    """True for HTTP 429 from either the OpenAI SDK or the Swiss AI adapter (also when the
    adapter wraps the original error in an ExamError)."""
    for e in _exception_chain(exc):
        if type(e).__name__ == "RateLimitError" or getattr(e, "status_code", None) == 429:
            return True
        text = str(e).lower()
        if re.search(r"\b429\b", text) or "rate limit" in text or "too many requests" in text:
            return True
    return False


def retry_after_seconds(exc: BaseException) -> float | None:
    for e in _exception_chain(exc):
        try:
            value = e.response.headers.get("retry-after")
            if value:
                return float(value)
        except Exception:
            pass
        m = re.search(r"retry[- ]after[^0-9]{0,10}(\d+(?:\.\d+)?)", str(e), re.I)
        if m:
            return float(m.group(1))
    return None


def with_rate_limit(func: Callable[[], Any], label: str) -> Any:
    """Run one request under the shared limiter; on 429 pause all threads and retry."""
    for attempt in range(1, MAX_RATE_LIMIT_ATTEMPTS + 1):
        try:
            with RATE_LIMITER:
                return func()
        except Exception as exc:
            if not is_rate_limited(exc):
                raise
            wait = retry_after_seconds(exc) or DEFAULT_RATE_LIMIT_WAIT
            print(f"  {label}: rate limited (attempt {attempt}/{MAX_RATE_LIMIT_ATTEMPTS}); "
                  f"pausing all requests for {wait + 2:g} s", flush=True)
            RATE_LIMITER.block_for(wait + 2)
    raise ExamError(f"{label}: still rate limited after {MAX_RATE_LIMIT_ATTEMPTS} attempts")


# --------------------------------------------------------------------------- model calls

def upload_pdf(client: Any, pdf: PDFInput, config: Settings) -> str:
    purpose = "assistants" if config.provider == "azure" else "user_data"
    # Send the same inspected bytes, not an unchecked second read of the file.
    result = client.files.create(file=(pdf.path.name, pdf.data, "application/pdf"), purpose=purpose)
    if not isinstance(getattr(result, "id", None), str) or not result.id:
        raise ExamError("Files API returned no usable file ID")
    return result.id


def delete_file(client: Any, identifier: str | None) -> None:
    if identifier:
        try:
            client.files.delete(identifier)
        except Exception as exc:
            print(f"WARNING: uploaded file cleanup failed for {identifier}: {type(exc).__name__}. "
                  "Inspect provider storage and remove it manually.", file=sys.stderr)


def call_model(client: Any, config: Config, options: Settings, prompt: str,
               rubric_id: str, exam_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    def file_part(identifier):
        part = {"type": "input_file", "file_id": identifier}
        if options.pdf_detail:
            part["detail"] = options.pdf_detail
        return part
    request = dict(model=options.deployment, store=False, truncation="disabled",
                   max_output_tokens=options.max_tokens, instructions=prompt,
                   input=[{"role": "user", "content": [file_part(rubric_id), file_part(exam_id),
                           {"type": "input_text", "text": "File 1 is the approved rubric. File 2 is one complete student exam. "
                            "Read every page and grade exactly the manifest items. Return only the required JSON."}]}],
                   text={"format": {"type": "json_schema", "name": "exam_grade", "strict": True,
                                    "schema": output_schema(config)}})
    if options.effort:
        request["reasoning"] = {"effort": options.effort}
    print("  Upload finished; waiting for the scoring response (non-streaming)...", flush=True)
    start = time.monotonic()
    response = client.responses.create(**request)
    status = getattr(response, "status", None)
    if status != "completed":
        raise ExamError(f"Model response status {status!r}; no partial grade saved. "
                        f"Details: {getattr(response, 'incomplete_details', None)}")
    for block in getattr(response, "output", []) or []:
        for content in getattr(block, "content", []) or []:
            if getattr(content, "type", None) == "refusal":
                raise ExamError("Model refused; no grade saved")
    raw = getattr(response, "output_text", None)
    if not isinstance(raw, str) or not raw.strip():
        raise ExamError("Model returned no grade JSON")
    result = validate_result(strict_loads(raw), config)
    usage = getattr(response, "usage", None)
    meta = {"response_id": getattr(response, "id", None), "reported_model": getattr(response, "model", None),
            "elapsed_seconds": round(time.monotonic() - start, 3),
            "input_tokens": getattr(usage, "input_tokens", None), "output_tokens": getattr(usage, "output_tokens", None)}
    print(f"  Response received after {meta['elapsed_seconds']} s; {meta['response_id']}", flush=True)
    return result, meta


def save_result(output: Path, result: dict[str, Any], expected: dict[str, Any], meta: dict[str, Any]) -> None:
    raw = json_bytes(result)
    record = {"schema_version": 1, "completed_at_utc": datetime.now(timezone.utc).isoformat(),
              "fingerprint": expected, "result_sha256": sha256(raw), "response": meta}
    # Two individually atomic files, not a transactional database. Sidecar is
    # the commit marker. Interruption between files is detected on the next run.
    write_new(output, raw)
    write_new(provenance_path(output), json_bytes(record))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("exam_config.json"))
    p.add_argument("--check", action="store_true", help="No API calls, credentials or writes; model settings are not compared")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--exam", help="Exact PDF filename, including extension")
    group.add_argument("--student", help="Exact id group, preserving leading zeros")
    p.add_argument("--input-dir", type=Path, help="Override submissions directory; relative to shell cwd")
    p.add_argument("--output-dir", type=Path, help="Override evals directory; relative to shell cwd")
    p.add_argument("--id-from-filename", action="store_true", help="Use each full filename stem as a text identifier")
    p.add_argument("--workers", type=int, default=1,
                   help="Submissions of this exam graded in parallel threads (default 1). All threads share "
                        "the process-wide rate limiter, so this never exceeds its concurrency/minute limits.")
    p.add_argument("--version", action="version", version=VERSION)
    args = p.parse_args(argv)
    if args.exam is not None and (Path(args.exam).name != args.exam or not args.exam.lower().endswith(".pdf")):
        p.error("--exam must be one PDF filename, not a path")
    if args.workers < 1:
        p.error("--workers must be at least 1")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    install_pymupdf_lock()
    config = load_config(args.config)
    # The generator writes this exact rule when no reference answer is available.
    missing_rules = [item.label for item in config.items if item.notes.strip() ==
                     "UNSCORABLE - human reference answer and grading rule required."]
    if missing_rules:
        raise ExamError("Rubric has UNSCORABLE missing-reference placeholders: " +
                        ", ".join(missing_rules) +
                        ". Supply reference answers and regenerate the rubric before scoring.")
    rubric = validate_rubric(config)
    prompt = config.file("prompt").read_text(encoding="utf-8-sig")
    if prompt != generated_prompt(config):
        raise ExamError("Prompt is stale or edited. Update the template/manifest/notes, then run prepare_exam.py --overwrite")
    source = args.input_dir.resolve() if args.input_dir else config.file("exams")
    # Only discovery/selection use this override; the bundle and its hash stay unchanged.
    identities = (replace(config, raw={**config.raw, "identity_mode": "text",
                                      "filename_pattern": r"^(?P<id>.+)$"})
                  if args.id_from_filename else config)
    exams = discover(identities, source, ".pdf")
    if args.exam:
        exams = [p for p in exams if p.name == args.exam]
    elif args.student:
        exams = [p for p in exams if identities.identity(p.stem)[0] == args.student]
    if not exams:
        raise ExamError("No matching unambiguous exam PDFs")
    destination = args.output_dir.resolve() if args.output_dir else config.file("evals")
    runtime = ({"input_dir": str(source), "output_dir": str(destination),
                "id_from_filename": args.id_from_filename}
               if args.input_dir or args.output_dir or args.id_from_filename else None)
    if destination.is_symlink() or (destination.exists() and not destination.is_dir()):
        raise ExamError("Output directory is not an ordinary directory")
    if not args.check and not config.raw["approved_for_scoring"]:
        raise ExamError("Live scoring blocked: approved_for_scoring is false. Complete the human approval checklist first")
    options = None if args.check else settings(config.root)
    request_record = options.public_record() if options else None
    print(f"{VERSION}: {config.raw['exam_id']}, {len(config.items)} criteria, {config.total} points")
    print(f"Input: {source}; output: {destination}")
    snapshots, pending, errors = {}, [], []
    for path in exams:
        try:
            exam = read_pdf(path, byte_limit=config.raw["max_combined_pdf_bytes"])
            check_pair(exam, rubric, config)
            expected = fingerprint(config, rubric, prompt, exam, request_record, runtime)
            snapshots[path.name] = expected
            status = existing_status(destination / (path.stem + ".json"), config, expected)
            print(f"  {path.name}: {status}; {exam.page_count} pages; simple-scan bounds checked on {exam.simple_scan_pages}")
            if status == "pending":
                pending.append(path)
        except (ExamError, OSError) as exc:
            errors.append(str(exc))
    if errors:
        raise ExamError("Preflight failed before any API calls:\n  - " + "\n  - ".join(errors))
    if args.check:
        print("Local check passed. No credentials read or API calls made; current provider/model settings were not compared.")
        print("Passing does not establish scan legibility, identity or grading correctness.")
        return 0
    if not pending:
        print("All selected results are valid with matching recorded provenance. Review-flagged results are still complete.")
        return 0
    try:
        from openai import OpenAI
        import fcntl
    except ImportError as exc:
        raise ExamError("Live scoring needs openai and macOS/Linux fcntl; install requirements.txt") from exc
    destination.mkdir(parents=True, exist_ok=True)
    (destination / ".locks").mkdir(exist_ok=True)
    print(f"Provider: {options.provider}; deployment: {options.deployment}; reasoning: {options.effort or 'omitted'}; "
          f"output cap: {options.max_tokens}; workers: {args.workers}; "
          f"limiter: {RATE_LIMITER.max_concurrent} concurrent, {RATE_LIMITER.max_calls}/min")
    client = (nullcontext() if options.provider == "swissai" else
              OpenAI(api_key=options.api_key, base_url=options.endpoint, timeout=options.timeout, max_retries=options.retries))

    failures = 0
    counter_lock = threading.Lock()
    rubric_lock = threading.Lock()
    rubric_id: list[str | None] = [None]   # uploaded once, shared by all threads (Azure/OpenAI only)

    def ensure_rubric_uploaded() -> str:
        with rubric_lock:
            if rubric_id[0] is None:
                print(f"  Uploading rubric ({rubric.page_count} pages)", flush=True)
                rubric_id[0] = with_rate_limit(lambda: upload_pdf(client, rubric, options), "rubric upload")
            return rubric_id[0]

    def grade(exam: PDFInput) -> tuple[dict[str, Any], dict[str, Any]]:
        """One complete grading attempt (counts as one request for the limiter)."""
        if options.provider == "swissai":
            from swiss_ai import call_model as call_swiss_ai
            return call_swiss_ai(config, options, prompt, rubric, exam)
        exam_file_id = None
        try:
            print(f"  Uploading student PDF ({exam.page_count} pages)", flush=True)
            exam_file_id = upload_pdf(client, exam, options)
            return call_model(client, config, options, prompt, rubric_id[0], exam_file_id)
        finally:
            delete_file(client, exam_file_id)

    def grade_one(n: int, path: Path) -> None:
        nonlocal failures
        output = destination / (path.stem + ".json")
        lock_path = destination / ".locks" / (path.stem + ".lock")
        if lock_path.is_symlink():
            raise ExamError("Refusing symlink lock file")
        with lock_path.open("a+") as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print(f"Skip {path.name}: another worker holds the lock")
                return
            try:
                exam = read_pdf(path, byte_limit=config.raw["max_combined_pdf_bytes"])
                if exam.sha256 != snapshots[path.name]["exam_sha256"]:
                    raise ExamError(f"{path.name} changed after preflight; do not edit inputs during a run")
                expected = snapshots[path.name]
                if existing_status(output, config, expected) == "complete":
                    print(f"Skip {path.name}: another worker completed it")
                    return
                if options.provider != "swissai":
                    ensure_rubric_uploaded()
                print(f"[{n}/{len(pending)}] Grade {path.name}", flush=True)
                result, meta = with_rate_limit(lambda: grade(exam), path.name)
                save_result(output, result, expected, meta)
                print(f"  {path.name}: wrote {output}", flush=True)
                if result["human_review_recommended"]:
                    print(f"  {path.name}: HUMAN REVIEW: " + result["human_review_reason"], flush=True)
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                with counter_lock:
                    failures += 1
                # Do not log raw HTTP requests/headers or credentials.
                print(f"FAILED {path.name}: {type(exc).__name__}: {str(exc).replace(options.api_key, '[REDACTED]')}",
                      file=sys.stderr, flush=True)
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    with client:
        try:
            if args.workers == 1 or len(pending) == 1:
                for n, path in enumerate(pending, 1):
                    grade_one(n, path)
            else:
                with ThreadPoolExecutor(max_workers=min(args.workers, len(pending))) as pool:
                    # copy_context: worker threads inherit context variables of the caller
                    # (score_all.py uses one to route each exam's output to its log file).
                    futures = [pool.submit(contextvars.copy_context().run, grade_one, n, path)
                               for n, path in enumerate(pending, 1)]
                    try:
                        for fut in as_completed(futures):
                            fut.result()
                    except KeyboardInterrupt:
                        pool.shutdown(wait=False, cancel_futures=True)
                        raise
        finally:
            delete_file(client, rubric_id[0])
    print(f"Finished. Failures: {failures}. Original PDFs and previous scores unchanged.")
    return 1 if failures else 0


def run(argv=None) -> int:
    """main() with the CLI's error handling, for callers in the same process (score_all.py)."""
    try:
        return main(argv)
    except (ExamError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ExamError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
    except KeyboardInterrupt:
        print("Interrupted. Completed results remain; inspect any interrupted result/provenance pair.", file=sys.stderr)
        raise SystemExit(130)