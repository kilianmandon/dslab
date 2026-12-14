"""Render an offline-validated scoring workspace from rubric data.

Only this module's fresh output directory is written. The scoring toolkit and
the original exam/solution PDFs are read-only references.
"""
from __future__ import annotations

import csv
import ctypes
from decimal import Decimal
import hashlib
import html
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Any

import pymupdf as fitz
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Flowable, KeepTogether, Paragraph, SimpleDocTemplate, Spacer,
)

from .taxonomy import summarize_tasks
from .pdf_lock import PDF_LOCK




_ARTIFACT_PATHS = (
    "draft.json", "Rubrics/rubric.pdf", "rubric_manifest.json", "task_tags_and_topics.json",
    "tag_and_topic_summary.json", "tag_summary.csv", "topic_summary.csv", "exam_config.json",
    "Prompts/prompt.template.txt", "Prompts/prompt.txt",
)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def toolkit_validation_output(output: str) -> str:
    """Keep structural diagnostics without repeating the toolkit's status note.

    Call this only after checking the subprocess return code. The configuration
    field itself is retained unchanged for compatibility with the scorer.
    """
    status_note = "Not approved for live scoring. Human review is required before changing approved_for_scoring to true."
    return "".join(line for line in output.splitlines(keepends=True) if line.strip() != status_note)


def _manifest(draft: dict) -> dict:
    items = []
    for task in draft["tasks"]:
        for criterion in task["criteria"]:
            item = {
                "rubric_item": criterion["criterion_id"],
                "rubric_name": criterion["name"],
                "max_points": criterion["max_points"],
                "part_id": task["task_id"],
                "problem_id": task["problem_id"],
                "score_mode": criterion["score_mode"],
                "notes": criterion["rule"],
                "dependencies": criterion["dependencies"],
            }
            if item["score_mode"] == "allowed":
                item["allowed_points"] = criterion["allowed_points"]
            elif item["score_mode"] == "step":
                item["score_step"] = criterion["score_step"]
            items.append(item)
    return {"exam_id": draft["exam_id"], "expected_total_max_points": draft["expected_total_max_points"], "items": items}


def _register_fonts() -> dict[int, Any]:
    font_dir = Path("/usr/share/fonts/truetype/dejavu")
    for name, filename in (("RubricSans", "DejaVuSans.ttf"), ("RubricSansBold", "DejaVuSans-Bold.ttf")):
        path = font_dir / filename
        if not path.is_file():
            raise ValueError(f"Required Unicode PDF font is missing: {path}. Install fonts-dejavu-core in WSL.")
        if name not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont(name, str(path)))
    pdfmetrics.registerFontFamily("RubricSans", normal="RubricSans", bold="RubricSansBold", italic="RubricSans", boldItalic="RubricSansBold")
    return pdfmetrics.getFont("RubricSans").face.charToGlyph


def check_runtime(toolkit_root: Path) -> None:
    """Check local rendering and toolkit requirements before model requests."""
    toolkit_root = Path(toolkit_root).resolve()
    prepare = toolkit_root / "prepare_exam.py"
    template = toolkit_root / "examples" / "minimal_exam" / "Prompts" / "prompt.template.txt"
    if not prepare.is_file():
        raise ValueError(f"Scoring toolkit entry point is missing: {prepare}. Set --toolkit to the scoring toolkit directory.")
    try:
        template.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise ValueError(f"Scoring toolkit prompt template is missing or unreadable: {template}. Restore the minimal exam template.") from error
    try:
        _register_fonts()
    except Exception as error:
        raise ValueError(f"PDF font setup failed: {error}") from error
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        result = subprocess.run([sys.executable, "-B", str(prepare), "--help"],
                                cwd=toolkit_root, env=env, capture_output=True, text=True,
                                timeout=30, check=False)
    except subprocess.TimeoutExpired as error:
        raise ValueError(f"Scoring toolkit startup timed out after 30 seconds: {prepare}. Check its local runtime before generation.") from error
    except OSError as error:
        raise ValueError(f"Cannot start the scoring toolkit with {sys.executable}: {error}") from error
    if result.returncode:
        details = (result.stdout + result.stderr).strip()[-6000:]
        raise ValueError(f"Scoring toolkit startup failed with {sys.executable}. Check its dependencies and platform support.\n{details}")


class _Heading(Flowable):
    """A single PDF text operation: never wrap a toolkit criterion heading."""
    def __init__(self, text: str, width: float):
        super().__init__()
        self.text = text
        self.font_size = min(10.0, 10.0 * width / max(pdfmetrics.stringWidth(text, "RubricSans", 10), 1))
        if self.font_size < 7.0:
            raise ValueError(f"Criterion heading cannot fit on one line at 7pt; shorten its name: {text}")
        self.width, self.height = width, 16
        self.keepWithNext = True

    def draw(self):
        self.canv.setFont("RubricSans", self.font_size)
        self.canv.setFillColor(colors.HexColor("#17334d"))
        self.canv.drawString(0, 5, self.text)


def _render_pdf(draft: dict, source_records: dict[str, dict], root: Path, manifest: dict) -> int:
    glyphs = _register_fonts()
    styles = getSampleStyleSheet()
    for style in styles.byName.values():
        style.fontName = "RubricSans"
    styles.add(ParagraphStyle("RubricTitle", fontName="RubricSansBold", fontSize=15, leading=19, spaceAfter=6))
    styles.add(ParagraphStyle("TaskTitle", fontName="RubricSansBold", fontSize=10, leading=13, spaceBefore=8, spaceAfter=3, keepWithNext=True))
    styles.add(ParagraphStyle("SmallText", fontName="RubricSans", fontSize=8, leading=10, spaceAfter=2))
    styles["BodyText"].fontSize = 9
    styles["BodyText"].leading = 11
    styles["BodyText"].spaceAfter = 3

    def escaped(value: Any) -> str:
        value = str(value).replace("\r\n", "\n").replace("\r", "\n").replace("\t", "    ")
        missing = sorted({ch for ch in value if ch != "\n" and ord(ch) not in glyphs})
        if missing:
            raise ValueError("The PDF font cannot render these characters; replace them with plain notation in draft.json: " + repr("".join(missing)))
        return html.escape(value, quote=True).replace("\n", "<br/>")

    def para(value: Any, style: str = "BodyText") -> Paragraph:
        return Paragraph(escaped(value), styles[style])

    width, _ = A4
    content_width = width - 92
    document = SimpleDocTemplate(str(root / "Rubrics" / "rubric.pdf"), pagesize=A4,
                                 leftMargin=46, rightMargin=46, topMargin=49, bottomMargin=46,
                                 title=draft["title"] + " - Rubric", author="Rubric generation",
                                 pageCompression=1, invariant=1)
    story = [para(draft["title"], "RubricTitle"),
             para(f"Scoring rubric | {len(draft['tasks'])} tasks | {len(manifest['items'])} criteria | {draft['expected_total_max_points']:g} points", "SmallText")]
    for task in draft["tasks"]:
        story.append(KeepTogether([para(f"{task['task_id']} — {task['title']}", "TaskTitle"),
                      para(f"{task['max_points']:g} points | Reference answer origin: {task['solution_status']}", "SmallText"),
                      para(task["question"])]))
        references = []
        for role, key in (("exam", "question_pages"), ("solutions", "solution_pages")):
            if role not in source_records:
                if task[key]:
                    raise ValueError(f"Task {task['task_id']} references {role} pages, but no {role} source was supplied")
                continue
            for page in task[key]:
                if not 1 <= page <= source_records[role]["page_count"]:
                    raise ValueError(f"Task {task['task_id']} references nonexistent {role} PDF page {page}")
                references.append(f"{role} PDF p. {page}")
        if references:
            story.append(para("Source: " + "; ".join(references), "SmallText"))
        for criterion in task["criteria"]:
            name = " ".join(criterion["name"].split())
            points = format(Decimal(str(criterion["max_points"])), "f")
            heading = f"{criterion['criterion_id']} - {name} - {points} points:"
            escaped(heading)  # Reject missing glyphs before constructing raw PDF text.
            block = [Spacer(1, 2), _Heading(heading, content_width), para(criterion["rule"])]
            reference = criterion["reference_answer"]
            if reference:
                block.append(para("Answer: " + reference))
            mode = criterion["score_mode"]
            if mode == "allowed":
                policy = "Scores: " + ", ".join(f"{value:g}" for value in criterion["allowed_points"])
            elif mode == "step":
                policy = f"Scores: 0–{criterion['max_points']:g} in steps of {criterion['score_step']:g}"
            else:
                policy = f"Scores: any value from 0 to {criterion['max_points']:g}"
            if criterion["dependencies"]:
                policy += "; evidence dependencies: " + ", ".join(criterion["dependencies"])
            block.append(para(policy, "SmallText"))
            # Keep a criterion's rule, answer and permitted scores together when
            # they fit on a page; oversized blocks can still split normally.
            story.append(KeepTogether(block))

    page_count = 0

    def page_decoration(canvas, doc):
        nonlocal page_count
        page_count = max(page_count, doc.page)
        canvas.saveState()
        canvas.setFont("RubricSans", 8)
        canvas.setFillColor(colors.HexColor("#555555"))
        canvas.drawRightString(width - 46, 26, f"Rubric PDF page {doc.page}")
        canvas.restoreState()

    document.build(story, onFirstPage=page_decoration, onLaterPages=page_decoration)
    return page_count


def _summary_csv(root: Path, summary: dict) -> None:
    columns = ["tag", "total_tasks", "total_points", "true_count", "false_count", "unknown_count", "known_count",
               "true_fraction_all_tasks", "true_fraction_known_tasks", "true_points", "false_points", "unknown_points", "known_points",
               "true_points_fraction_all_points", "true_points_fraction_known_points"]
    with (root / "tag_summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for tag, statistics in summary["tags"].items():
            writer.writerow({"tag": tag, "total_tasks": summary["total_tasks"], "total_points": summary["total_points"], **statistics})
    with (root / "topic_summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["topic", "task_count", "task_fraction_all_tasks", "points", "points_fraction_all_points"])
        writer.writeheader()
        for topic, statistics in summary["topics"].items():
            writer.writerow({"topic": topic, **statistics})


def _publish_new(staging: Path, destination: Path) -> None:
    """On WSL/Linux, rename atomically without replacing a competing output."""
    if sys.platform.startswith("linux"):
        libc = ctypes.CDLL(None, use_errno=True)
        renameat2 = getattr(libc, "renameat2", None)
        if renameat2 is not None:
            renameat2.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
            renameat2.restype = ctypes.c_int
            if renameat2(-100, os.fsencode(staging), -100, os.fsencode(destination), 1) != 0:
                error = ctypes.get_errno()
                raise OSError(error, os.strerror(error), str(destination))
            return
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Output already exists: {destination}")
    staging.rename(destination)


def read_bundle_report(bundle: Path, fingerprint_sha256: str | None = None) -> dict:
    """Verify a published bundle before returning its compact validation report."""
    bundle = Path(bundle)
    provenance = json.loads((bundle / "provenance.json").read_text(encoding="utf-8"))
    if not isinstance(provenance, dict) or provenance.get("schema_version") != 1:
        raise ValueError("Unsupported bundle provenance")
    if fingerprint_sha256 is not None and provenance.get("fingerprint_sha256") != fingerprint_sha256:
        raise ValueError("Bundle provenance does not match the generation fingerprint")
    artifacts = provenance.get("artifacts")
    sources = provenance.get("sources")
    report = provenance.get("validation")
    if (not isinstance(artifacts, dict) or set(artifacts) != set(_ARTIFACT_PATHS)
            or not isinstance(sources, dict) or "exam" not in sources or not isinstance(report, dict)):
        raise ValueError("Incomplete bundle provenance")

    def verify(relative, digest):
        if not isinstance(relative, str) or Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise ValueError("Bundle provenance contains an invalid artifact path")
        path = bundle / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Bundle artifact is missing or changed: {relative}")

    for relative, digest in artifacts.items():
        verify(relative, digest)
    for source in sources.values():
        if not isinstance(source, dict):
            raise ValueError("Invalid source record in bundle provenance")
        verify(source.get("copy_path"), source.get("sha256"))
    return report


def write_bundle(draft: dict, destination: Path, sources: dict[str, Path], toolkit_root: Path, run_metadata: dict) -> dict:
    """Write a rubric bundle; publish only after toolkit validation.

    ``draft`` is validated by the caller. ``run_metadata`` contains a generation
    summary and optionally its internal fingerprint. Only summary settings and
    a fingerprint digest enter provenance; request histories remain internal.
    Input bytes are copied once into the staging bundle and all subsequent
    rendering and recorded hashes use those same snapshots.
    """
    destination = Path(destination).absolute()
    toolkit_root = Path(toolkit_root).resolve()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Refusing to overwrite an existing output: {destination}")
    if "exam" not in sources or set(sources) - {"exam", "solutions"}:
        raise ValueError("sources must contain exam, and optionally solutions")
    prepare = toolkit_root / "prepare_exam.py"
    template = toolkit_root / "examples" / "minimal_exam" / "Prompts" / "prompt.template.txt"
    if not prepare.is_file() or not template.is_file():
        raise ValueError(f"Scoring toolkit or minimal prompt template missing: {toolkit_root}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.draft-", dir=destination.parent))
    try:
        for folder in ("Rubrics", "Prompts", "Sources", "RawExams", "evals"):
            (staging / folder).mkdir()
        records = {}
        for role, input_path in sources.items():
            input_path = Path(input_path)
            data = input_path.read_bytes()
            if not data or b"%PDF-" not in data[:1024]:
                raise ValueError(f"Not a PDF source: {input_path.name}")
            copy_path = f"Sources/{role}.pdf"
            (staging / copy_path).write_bytes(data)
            snapshot_sha256 = hashlib.sha256(data).hexdigest()
            expected_sha256 = run_metadata.get("fingerprint", {}).get("sources", {}).get(role, {}).get("sha256")
            if expected_sha256 is not None and snapshot_sha256 != expected_sha256:
                raise ValueError(f"The {role} source changed since generation; its copied bytes differ from the model-input fingerprint. No bundle was published. Use the original source or start a new run.")
            with PDF_LOCK:
                with fitz.open(stream=data, filetype="pdf") as pdf:
                    if pdf.needs_pass or not len(pdf):
                        raise ValueError(f"Source is encrypted or contains no pages: {input_path.name}")
                    page_count = len(pdf)
            records[role] = {"original_filename": input_path.name, "copy_path": copy_path,
                             "sha256": snapshot_sha256, "bytes": len(data), "page_count": page_count}
        manifest = _manifest(draft)
        _write_json(staging / "draft.json", draft)
        _write_json(staging / "rubric_manifest.json", manifest)
        _write_json(staging / "task_tags_and_topics.json", {
            "schema_version": 1, "exam_id": draft["exam_id"], "unit_of_analysis": "exam_subpart",
            "tasks": [{key: task[key] for key in ("task_id", "problem_id", "title", "max_points", "question_pages", "solution_pages", "solution_status", "tags", "tag_rationale", "topics", "review_notes")} |
                      {"criterion_ids": [criterion["criterion_id"] for criterion in task["criteria"]]} for task in draft["tasks"]],
        })
        summary = summarize_tasks(draft["tasks"])
        summary.update(exam_id=draft["exam_id"])
        _write_json(staging / "tag_and_topic_summary.json", summary)
        _summary_csv(staging, summary)
        # Enable the direct scoring handoff; this is not scientific certification.
        config = {
            "schema_version": 1, "exam_id": draft["exam_id"], "exam_title": draft["title"], "approved_for_scoring": True,
            "paths": {"manifest": "rubric_manifest.json", "rubric": "Rubrics/rubric.pdf", "prompt_template": "Prompts/prompt.template.txt", "prompt": "Prompts/prompt.txt", "exams": "RawExams", "evals": "evals"},
            "filename_pattern": r"^(?:(?:exam|student)_?)?(?P<id>[0-9]+)$", "identity_mode": "numeric",
            "max_combined_pdf_bytes": 50_000_000, "rubric_validation": {"mode": "headings", "approved_sha256": ""},
            "notes": "Generated rubric. Answer provenance is recorded in draft.json and the rubric PDF.",
        }
        _write_json(staging / "exam_config.json", config)
        shutil.copyfile(template, staging / "Prompts" / "prompt.template.txt")
        pages = _render_pdf(draft, records, staging, manifest)
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        checks = []
        for options in ([], ["--check"]):
            result = subprocess.run([sys.executable, "-B", str(prepare), "--config", str(staging / "exam_config.json"), *options],
                                    cwd=staging, env=env, capture_output=True, text=True, timeout=90, check=False)
            output = (result.stdout + result.stderr).replace(str(staging), "OUTPUT")
            if result.returncode:
                raise ValueError("Toolkit compatibility validation failed:\n" + output)
            checks.append({"operation": "prepare --check" if options else "prepare", "returncode": result.returncode})
        rubric_data = (staging / "Rubrics" / "rubric.pdf").read_bytes()
        report = {"exam_id": draft["exam_id"],
                  "task_count": len(draft["tasks"]), "criterion_count": len(manifest["items"]),
                  "total_max_points": draft["expected_total_max_points"], "rubric_pages": pages,
                  "rubric_sha256": hashlib.sha256(rubric_data).hexdigest(), "toolkit_checks": checks}
        fingerprint = run_metadata.get("fingerprint")
        generation = {key: run_metadata[key] for key in (
            "mode", "generation_method", "generated_at_utc", "model", "reasoning_effort",
            "response_format", "request_timeout_seconds", "request_max_output_tokens", "generation_unit", "tagging_unit", "tagging_method",
            "call_count", "correction_count", "draft_filename", "draft_sha256", "exam_has_solutions",
        ) if key in run_metadata}
        if fingerprint:
            generation.update({key: fingerprint[key] for key in (
                "dpi", "allow_generated_solutions", "exam_has_solutions", "output_language",
            ) if key in fingerprint})
        provenance = {
            "schema_version": 1, "exam_id": draft["exam_id"], "sources": records,
            "generation": generation,
            "artifacts": {relative: hashlib.sha256((staging / relative).read_bytes()).hexdigest()
                          for relative in _ARTIFACT_PATHS},
            "validation": report,
        }
        if fingerprint:
            canonical = json.dumps(fingerprint, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
            provenance["fingerprint_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        else:
            provenance["renderer_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        _write_json(staging / "provenance.json", provenance)
        _publish_new(staging, destination)
        return report
    finally:
        if staging.exists():
            shutil.rmtree(staging)
