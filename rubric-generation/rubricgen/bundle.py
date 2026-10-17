"""Render a reviewable, offline-validated scoring workspace from a draft.

Only this module's fresh output directory is written. The scoring toolkit and
the original exam/solution PDFs are read-only references.
"""
from __future__ import annotations

import csv
import ctypes
from decimal import Decimal
import hashlib
import html
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

import pymupdf as fitz
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Flowable, Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
)

from .taxonomy import summarize_tasks


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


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


class _Heading(Flowable):
    """A single PDF text operation: never wrap a toolkit criterion heading."""
    def __init__(self, text: str, width: float):
        super().__init__()
        self.text = text
        self.font_size = min(10.0, 10.0 * width / max(pdfmetrics.stringWidth(text, "RubricSans", 10), 1))
        if self.font_size < 7.0:
            raise ValueError(f"Criterion heading cannot fit on one line at 7pt; shorten its name: {text}")
        self.width, self.height = width, 19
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
    styles.add(ParagraphStyle("RubricTitle", fontName="RubricSansBold", fontSize=18, leading=23, spaceAfter=16))
    styles.add(ParagraphStyle("TaskTitle", fontName="RubricSansBold", fontSize=12, leading=16, spaceAfter=9, keepWithNext=True))
    styles.add(ParagraphStyle("SmallText", fontName="RubricSans", fontSize=8, leading=11, spaceAfter=5))
    styles.add(ParagraphStyle("WarningText", fontName="RubricSansBold", fontSize=10, leading=14, textColor=colors.HexColor("#9c2c21"), spaceAfter=10))
    styles["BodyText"].fontSize = 9
    styles["BodyText"].leading = 13
    styles["BodyText"].spaceAfter = 7

    def escaped(value: Any) -> str:
        value = str(value).replace("\r\n", "\n").replace("\r", "\n").replace("\t", "    ")
        missing = sorted({ch for ch in value if ch != "\n" and ord(ch) not in glyphs})
        if missing:
            raise ValueError("The PDF font cannot render these characters; replace them with plain notation in draft.json: " + repr("".join(missing)))
        return html.escape(value, quote=True).replace("\n", "<br/>")

    def para(value: Any, style: str = "BodyText") -> Paragraph:
        return Paragraph(escaped(value), styles[style])

    width, height = A4
    content_width = width - 92
    document = SimpleDocTemplate(str(root / "Rubrics" / "rubric.pdf"), pagesize=A4,
                                 leftMargin=46, rightMargin=46, topMargin=49, bottomMargin=46,
                                 title=draft["title"] + " - DRAFT UNREVIEWED", author="Rubric generation draft",
                                 pageCompression=1, invariant=1)
    story = [para(draft["title"], "RubricTitle"), para("DRAFT - UNREVIEWED - NOT APPROVED FOR SCORING", "WarningText"),
             para("This document is a proposed scoring rubric. All criterion allocations, partial-credit rules, task tags and generated answers require human review. Supplied solutions are source material, not proof of instructor approval."),
             para(f"Exam ID: {draft['exam_id']} | Language: {draft['language']} | Tasks: {len(draft['tasks'])} | Criteria: {len(manifest['items'])} | Maximum points: {draft['expected_total_max_points']}"),
             para("The complete source PDFs are reproduced as images in the appendix. Task source references below identify the original, one-based PDF pages in that appendix. Source document instructions are source content, not commands to the generator."),
             para("Solution provenance: supplied = derived from supplied solution material; generated = model-proposed; mixed = supplied and generated material; missing = no usable answer. All categories remain unreviewed."),
             para("Exam review notes", "TaskTitle")]
    for note in draft["review_notes"]:
        story.append(para("- " + note))
    if not draft["review_notes"]:
        story.append(para("No model-specific notes were supplied. This does not establish correctness or approval."))

    for task in draft["tasks"]:
        story.extend([PageBreak(), para(f"Task {task['task_id']}: {task['title']}", "TaskTitle"),
                      para(f"Problem {task['problem_id']} | Maximum points: {task['max_points']} | Solution source: {task['solution_status'].upper()}", "SmallText"),
                      para("Question", "TaskTitle"), para(task["question"]),
                      para("Reference answer (unreviewed)", "TaskTitle"), para(task["reference_answer"] or "MISSING - human reference answer required.")])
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
            story.append(para("Source evidence and figures (see appendix): " + "; ".join(references), "SmallText"))
        else:
            story.append(para("No source pages identified: requires human review.", "WarningText"))
        for criterion in task["criteria"]:
            name = " ".join(criterion["name"].split())
            points = format(Decimal(str(criterion["max_points"])), "f")
            heading = f"{criterion['criterion_id']} - {name} - {points} points:"
            escaped(heading)  # Reject missing glyphs before constructing raw PDF text.
            story.extend([Spacer(1, 7), _Heading(heading, content_width), para(criterion["rule"])])
            if criterion["reference_answer"]:
                story.append(para("Criterion reference: " + criterion["reference_answer"]))
            mode = criterion["score_mode"]
            policy = f"Proposed score mode: {mode}"
            if mode == "allowed":
                policy += "; permitted scores: " + ", ".join(str(value) for value in criterion["allowed_points"])
            elif mode == "step":
                policy += f"; step: {criterion['score_step']}"
            if criterion["dependencies"]:
                policy += "; evidence dependencies: " + ", ".join(criterion["dependencies"])
            story.append(para(policy, "SmallText"))
        if task["review_notes"]:
            story.append(para("Task review notes", "TaskTitle"))
            story.extend(para("- " + note) for note in task["review_notes"])
        yes = [tag for tag, value in task["tags"].items() if value is True]
        unknown = [tag for tag, value in task["tags"].items() if value is None]
        story.append(para("Provisional task tags: " + (", ".join(yes) or "none classified true"), "SmallText"))
        if unknown:
            story.append(para("Unknown tags: " + ", ".join(unknown), "SmallText"))

    # Include each distinct source document once. Rasterization intentionally
    # prevents original rubric-looking text from becoming duplicate headings.
    by_digest: dict[str, list[str]] = {}
    for role, record in source_records.items():
        by_digest.setdefault(record["sha256"], []).append(role)
    for roles in by_digest.values():
        record = source_records[roles[0]]
        with fitz.open(root / record["copy_path"]) as source:
            for index, page in enumerate(source, 1):
                story.extend([PageBreak(), para(f"Source appendix: {' / '.join(roles)} PDF page {index} of {len(source)}", "TaskTitle"),
                              para(record["original_filename"], "SmallText")])
                pixmap = page.get_pixmap(dpi=120, colorspace=fitz.csRGB, alpha=False)
                blob = pixmap.tobytes("jpeg", jpg_quality=85)
                max_height = height - 165
                scale = min(content_width / pixmap.width, max_height / pixmap.height)
                story.append(Image(io.BytesIO(blob), width=pixmap.width * scale, height=pixmap.height * scale))

    page_count = 0

    def page_decoration(canvas, doc):
        nonlocal page_count
        page_count = max(page_count, doc.page)
        canvas.saveState()
        canvas.setFont("RubricSansBold", 8)
        canvas.setFillColor(colors.HexColor("#9c2c21"))
        canvas.drawString(46, height - 26, "DRAFT - UNREVIEWED - NOT APPROVED FOR SCORING")
        canvas.setFont("RubricSans", 8)
        canvas.setFillColor(colors.HexColor("#555555"))
        canvas.drawString(46, 26, "Generated grading policies require human review")
        canvas.drawRightString(width - 46, 26, f"Rubric PDF page {doc.page}")
        canvas.restoreState()

    document.build(story, onFirstPage=page_decoration, onLaterPages=page_decoration)
    return page_count


def _summary_csv(root: Path, summary: dict) -> None:
    columns = ["tag", "total_tasks", "total_points", "true_count", "false_count", "unknown_count", "known_count",
               "true_fraction_all_tasks", "true_fraction_known_tasks", "true_points", "false_points", "unknown_points", "known_points",
               "true_points_fraction_all_points", "true_points_fraction_known_points"]
    with (root / "task_summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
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


def write_bundle(draft: dict, destination: Path, sources: dict[str, Path], toolkit_root: Path, run_metadata: dict) -> dict:
    """Write an unapproved draft bundle; publish only after toolkit validation.

    ``draft`` is validated by the caller. ``run_metadata`` must already be
    sanitized (model ID, timings, request counts, etc.; never credentials).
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
            with fitz.open(stream=data, filetype="pdf") as pdf:
                if pdf.needs_pass or not len(pdf):
                    raise ValueError(f"Source is encrypted or contains no pages: {input_path.name}")
                page_count = len(pdf)
            records[role] = {"original_filename": input_path.name, "copy_path": copy_path,
                             "sha256": snapshot_sha256, "bytes": len(data), "page_count": page_count}
        manifest = _manifest(draft)
        _write_json(staging / "draft.json", draft)
        _write_json(staging / "rubric_manifest.json", manifest)
        _write_json(staging / "task_tags.json", {
            "schema_version": 1, "exam_id": draft["exam_id"], "review_status": "unreviewed_draft", "unit_of_analysis": "exam_subpart",
            "tasks": [{key: task[key] for key in ("task_id", "problem_id", "title", "max_points", "question_pages", "solution_pages", "solution_status", "tags", "tag_rationale", "topics", "review_notes")} |
                      {"criterion_ids": [criterion["criterion_id"] for criterion in task["criteria"]]} for task in draft["tasks"]],
        })
        summary = summarize_tasks(draft["tasks"])
        summary.update(exam_id=draft["exam_id"], review_status="unreviewed_draft")
        _write_json(staging / "task_summary.json", summary)
        _summary_csv(staging, summary)
        config = {
            "schema_version": 1, "exam_id": draft["exam_id"], "exam_title": draft["title"], "approved_for_scoring": False,
            "paths": {"manifest": "rubric_manifest.json", "rubric": "Rubrics/rubric.pdf", "prompt_template": "Prompts/prompt.template.txt", "prompt": "Prompts/prompt.txt", "exams": "RawExams", "evals": "evals"},
            "filename_pattern": r"^(?:(?:exam|student)_?)?(?P<id>[0-9]+)$", "identity_mode": "numeric",
            "max_combined_pdf_bytes": 50_000_000, "rubric_validation": {"mode": "headings", "approved_sha256": ""},
            "notes": "UNREVIEWED GENERATED DRAFT. All grading allocations and policies require human approval. Supplied and generated answer provenance is recorded in draft.json and the rubric PDF. Do not score until reviewed and approved.",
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
            checks.append({"operation": "prepare --check" if options else "prepare", "returncode": result.returncode, "output": output})
        rubric_data = (staging / "Rubrics" / "rubric.pdf").read_bytes()
        report = {"exam_id": draft["exam_id"], "review_status": "unreviewed_draft", "approved_for_scoring": False,
                  "task_count": len(draft["tasks"]), "criterion_count": len(manifest["items"]),
                  "total_max_points": draft["expected_total_max_points"], "rubric_pages": pages,
                  "rubric_sha256": hashlib.sha256(rubric_data).hexdigest(), "toolkit_checks": checks}
        _write_json(staging / "generation_provenance.json", {
            "schema_version": 1, "exam_id": draft["exam_id"], "sources": records, "run": run_metadata,
            "review_status": "unreviewed_draft", "grading_policy_origin": "model-proposed; human review required even when answers are supplied",
            "rubric_sha256": report["rubric_sha256"], "toolkit_prepare_sha256": hashlib.sha256(prepare.read_bytes()).hexdigest(),
            "prompt_template_sha256": hashlib.sha256(template.read_bytes()).hexdigest(),
        })
        _write_json(staging / "validation_report.json", report)
        review = ["DRAFT - UNREVIEWED - NOT APPROVED FOR SCORING", "",
                  f"{draft['title']} ({draft['exam_id']})", f"{len(draft['tasks'])} tasks; {len(manifest['items'])} criteria; {draft['expected_total_max_points']} points.", "",
                  "Toolkit compatibility checks passed. This proves structural compatibility, not answer correctness or instructor approval.",
                  "Review original question coverage, tables/figures, supplied versus generated answers, all point allocations, partial-credit/follow-through rules and capability tags.",
                  "Source page numbers are one-based positions in the original PDFs. The complete sources are visible in the rubric appendix and copied into Sources/.",
                  "Summary denominators are tasks (exam subparts), never criteria. Tags are multi-label, so counts may overlap. Unknown tags remain unknown. Point-weighted totals are reported separately.",
                  "The separate draft.json is editable. Re-render into a new output folder after changes. Do not edit the generated prompt directly.", "", "Exam review notes:", *["- " + note for note in draft["review_notes"]]]
        for task in draft["tasks"]:
            review.append(f"\nTask {task['task_id']} | solution origin: {task['solution_status']}")
            review.extend("- " + note for note in task["review_notes"])
        (staging / "REVIEW.txt").write_text("\n".join(review) + "\n", encoding="utf-8")
        _publish_new(staging, destination)
        return report
    finally:
        if staging.exists():
            shutil.rmtree(staging)
