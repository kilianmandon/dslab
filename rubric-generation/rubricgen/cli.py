"""Command-line interface for generation, rendering and validation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from .pdf_lock import PDF_LOCK


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOOLKIT = PACKAGE_ROOT.parent / "command_line_scoring"



def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate rubrics and task tags using Swiss AI, then validate locally.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("models", help="List exact model IDs available through the Swiss AI API (requires a key)")

    def sources(command):
        command.add_argument("--exam", required=True, type=Path, help="Original exam PDF")
        solution = command.add_mutually_exclusive_group()
        solution.add_argument("--solutions", type=Path, help="Separate PDF with supplied solutions")
        solution.add_argument("--exam-has-solutions", action="store_true", help="The exam PDF itself includes supplied solutions")

    def toolkit(command):
        command.add_argument("--toolkit", type=Path, default=DEFAULT_TOOLKIT, help="Scoring toolkit folder (default: sibling command_line_scoring)")

    generate = commands.add_parser("generate", help="Generate rubrics and tags from PDF text and page images using Swiss AI")
    sources(generate)
    toolkit(generate)
    generate.add_argument("--output", required=True, type=Path, help="New generation run directory; the validated workspace will be output/bundle/")
    generate.add_argument("--model", help="Exact model ID, or set SWISSAI_MODEL in this project's .env")
    generate.add_argument("--allow-generated-solutions", action="store_true", help="Explicitly allow model-proposed answers when supplied answers are missing")
    generate.add_argument("--dpi", type=int, default=120, help="Resolution of PDF page images sent to the model (default: 120)")
    generate.add_argument("--timeout", type=float, default=600, help="Timeout in seconds per request (default: 600)")
    generate.add_argument("--max-output-tokens", type=int, default=48000,
                          help="Maximum generated tokens per request, including reasoning where applicable (default: 48000)")
    generate.add_argument("--reasoning-effort", choices=("low", "medium", "high", "max", "xhigh", "default"), default="low",
                          help="Model reasoning effort (default: low); 'default' leaves it to the provider. Supported levels depend on the model.")
    generate.add_argument("--resume", action="store_true", help="Reuse validated checkpoints only when inputs, settings and implementation match")

    render = commands.add_parser("render", help="Render editable rubric JSON into a fresh scoring workspace without model calls")
    sources(render)
    toolkit(render)
    render.add_argument("--draft", required=True, type=Path, help="Editable rubric JSON (draft.json)")
    render.add_argument("--output", required=True, type=Path, help="New bundle directory; it must not already exist")

    validate = commands.add_parser("validate", help="Run the scoring toolkit's prepare_exam.py --check (read-only; no API calls)")
    toolkit(validate)
    validate.add_argument("--config", required=True, type=Path, help="Generated exam_config.json")
    return parser


def _redact(message: str) -> str:
    for name, value in os.environ.items():
        if value and len(value) >= 6 and any(part in name.upper() for part in ("KEY", "TOKEN", "SECRET", "PASSWORD")):
            message = message.replace(value, "[REDACTED]")
    return message


def _error_message(error: Exception) -> str:
    # Pydantic's default string representation includes complete input values.
    # Retain locations and explanations, but omit raw model/source content.
    from pydantic import ValidationError
    if isinstance(error, ValidationError):
        details = error.errors(include_input=False, include_url=False)
        message = "Rubric validation failed: " + "; ".join(".".join(map(str, row["loc"])) + ": " + row["msg"] for row in details[:12])
    elif isinstance(error, (ValueError, OSError, RuntimeError, subprocess.SubprocessError)):
        message = str(error)
    else:
        message = f"{type(error).__name__}: the operation failed. Check the selected files, project environment and model settings."
    return _redact(message)[:6000]


def _source_count(path: Path) -> int:
    import pymupdf
    with PDF_LOCK:
        with pymupdf.open(path) as source:
            if source.needs_pass or source.page_count < 1:
                raise ValueError(f"Source PDF must be readable, unencrypted and nonempty: {path.name}")
            return source.page_count


def _render(args) -> dict:
    from .bundle import write_bundle
    from .schema import Draft, strict_json, validate_draft_sources

    draft_bytes = args.draft.read_bytes()
    # Reject duplicate object keys before Pydantic consumes the JSON document.
    data = strict_json(draft_bytes.decode("utf-8-sig"))
    draft = Draft.model_validate_json(json.dumps(data, allow_nan=False))
    exam = args.exam.resolve()
    solutions = exam if args.exam_has_solutions else args.solutions.resolve() if args.solutions else None
    validate_draft_sources(draft, _source_count(exam), _source_count(solutions) if solutions else 0)
    sources = {"exam": exam}
    if solutions:
        sources["solutions"] = solutions
    return write_bundle(draft.model_dump(mode="json"), args.output, sources, args.toolkit,
                        {"mode": "offline_render", "call_count": 0, "exam_has_solutions": bool(args.exam_has_solutions),
                         "draft_filename": args.draft.name, "draft_sha256": hashlib.sha256(draft_bytes).hexdigest()})


def _validate(args) -> str:
    from .bundle import toolkit_validation_output
    script = args.toolkit.resolve() / "prepare_exam.py"
    if not script.is_file():
        raise ValueError(f"Scoring toolkit prepare_exam.py not found: {script}")
    config = args.config.resolve()
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run([sys.executable, "-B", str(script), "--config", str(config), "--check"],
                            cwd=config.parent, env=env, capture_output=True, text=True, timeout=90, check=False)
    message = result.stdout + result.stderr
    if result.returncode:
        raise ValueError("Toolkit compatibility check failed:\n" + message)
    return toolkit_validation_output(message)


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "models":
            from .provider import list_models
            models = list_models()
            if not models:
                print("No models were returned for this account.")
            else:
                print("\n".join(models))
            return 0
        if args.command == "generate":
            from dotenv import load_dotenv
            load_dotenv(PACKAGE_ROOT / ".env", override=False)
            model = args.model or os.environ.get("SWISSAI_MODEL")
            if not model or not model.strip():
                raise ValueError("Choose an exact model ID with --model or SWISSAI_MODEL. Run 'python generate_rubric.py models' to list available IDs.")
            if args.timeout <= 0:
                raise ValueError("--timeout must be positive")
            if args.max_output_tokens <= 0:
                raise ValueError("--max-output-tokens must be positive")
            if not 60 <= args.dpi <= 180:
                raise ValueError("--dpi must be between 60 and 180")
            from .pipeline import run_generation
            report = run_generation(exam=args.exam, solutions=args.solutions, output=args.output,
                                    model=model.strip(), toolkit_root=args.toolkit,
                                    allow_generated=args.allow_generated_solutions,
                                    dpi=args.dpi, timeout=args.timeout, resume=args.resume,
                                    max_output_tokens=args.max_output_tokens,
                                    exam_has_solutions=args.exam_has_solutions,
                                    reasoning_effort=None if args.reasoning_effort == "default" else args.reasoning_effort)
        elif args.command == "render":
            report = _render(args)
        else:
            print(_redact(_validate(args)), end="")
            return 0
        print(_redact(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)))
        return 0
    except KeyboardInterrupt:
        print("Interrupted. Existing outputs remain unchanged; use --resume for an interrupted generation run.", file=sys.stderr)
        return 130
    except Exception as error:
        print("ERROR: " + _error_message(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
