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
    Flowable, Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer,
)

from .schema import SourceFigure
from .taxonomy import summarize_tasks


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


def _figure_specs(task: dict, source_records: dict[str, dict]) -> list[dict]:
    """Use explicit figures; keep cited pages if a visual need is unresolved."""
    figures = task.get("visual_references", [])
    if not figures and any(task["tags"].get(tag) is not False for tag in (
        "requires_image_input", "requires_image_output", "requires_table_interpretation",
    )):
        figures = [
            {"source": role, "page": page, "bbox": None,
             "caption": f"Source {role} page {page} for task {task['task_id']}."}
            for role, key in (("exam", "question_pages"), ("solutions", "solution_pages"))
            for page in task[key]
        ]
    result = []
    for value in figures:
        figure = SourceFigure.model_validate(value)
        record = source_records.get(figure.source)
        if record is None or figure.page > record["page_count"]:
            raise ValueError(f"Task {task['task_id']} references nonexistent {figure.source} figure page {figure.page}")
        result.append(figure.model_dump(mode="json"))
    return result


def _render_pdf(draft: dict, source_records: dict[str, dict], root: Path, manifest: dict) -> tuple[int, list[dict]]:
    glyphs = _register_fonts()
    styles = getSampleStyleSheet()
    for style in styles.byName.values():
        style.fontName = "RubricSans"
    styles.add(ParagraphStyle("RubricTitle", fontName="RubricSansBold", fontSize=15, leading=19, spaceAfter=6))
    styles.add(ParagraphStyle("TaskTitle", fontName="RubricSansBold", fontSize=10, leading=13, spaceBefore=9, spaceAfter=4, keepWithNext=True))
    styles.add(ParagraphStyle("SmallText", fontName="RubricSans", fontSize=8, leading=10, spaceAfter=3))
    styles.add(ParagraphStyle("FigureCaption", fontName="RubricSans", fontSize=8, leading=10, spaceAfter=3))
    styles["BodyText"].fontSize = 9
    styles["BodyText"].leading = 12
    styles["BodyText"].spaceAfter = 4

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
                                 title=draft["title"] + " - Rubric", author="Rubric generation",
                                 pageCompression=1, invariant=1)
    story = [para(draft["title"], "RubricTitle"),
             para(f"Scoring rubric | {len(draft['tasks'])} tasks | {len(manifest['items'])} criteria | {draft['expected_total_max_points']:g} points", "SmallText")]
    # A source crop used by several tasks is included once and referenced by number.
    figure_ids = {}
    figure_records = []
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
        for figure in _figure_specs(task, source_records):
            record = source_records[figure["source"]]
            bbox = figure["bbox"]
            identity = (record["sha256"], figure["page"], tuple(bbox) if bbox is not None else (0.0, 0.0, 1.0, 1.0))
            if identity in figure_ids:
                story.append(para(f"See Figure {figure_ids[identity]}.", "SmallText"))
                continue
            number = len(figure_ids) + 1
            figure_ids[identity] = number
            figure_records.append({"figure": number, "task_id": task["task_id"], **figure})
            with fitz.open(root / record["copy_path"]) as source:
                page = source[figure["page"] - 1]
                rect = page.rect
                if bbox is not None:
                    rect = fitz.Rect(rect.x0 + bbox[0] * rect.width, rect.y0 + bbox[1] * rect.height,
                                     rect.x0 + bbox[2] * rect.width, rect.y0 + bbox[3] * rect.height)
                scale = min(150 / 72, (4_000_000 / max(page.rect.width * page.rect.height, 1)) ** 0.5)
                pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=rect, colorspace=fitz.csRGB, alpha=False)
                # PNG keeps thin structure bonds and labels crisp. Rasterization
                # also keeps source headings out of the toolkit's heading parser.
                blob = pixmap.tobytes("png")
                fit = min(1.0, content_width / rect.width, (height - 160) / rect.height)
                picture = Image(io.BytesIO(blob), width=rect.width * fit, height=rect.height * fit, hAlign="LEFT")
                caption = f"Figure {number} ({figure['source']} p. {figure['page']}): {figure['caption']}"
                story.append(KeepTogether([para(caption, "FigureCaption"), picture, Spacer(1, 4)]))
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
    return page_count, figure_records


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
    """Write a rubric bundle; publish only after toolkit validation.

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
            "schema_version": 1, "exam_id": draft["exam_id"], "unit_of_analysis": "exam_subpart",
            "tasks": [{key: task[key] for key in ("task_id", "problem_id", "title", "max_points", "question_pages", "solution_pages", "solution_status", "tags", "tag_rationale", "topics", "review_notes")} |
                      {"criterion_ids": [criterion["criterion_id"] for criterion in task["criteria"]]} for task in draft["tasks"]],
        })
        summary = summarize_tasks(draft["tasks"])
        summary.update(exam_id=draft["exam_id"])
        _write_json(staging / "task_summary.json", summary)
        _summary_csv(staging, summary)
        config = {
            "schema_version": 1, "exam_id": draft["exam_id"], "exam_title": draft["title"], "approved_for_scoring": False,
            "paths": {"manifest": "rubric_manifest.json", "rubric": "Rubrics/rubric.pdf", "prompt_template": "Prompts/prompt.template.txt", "prompt": "Prompts/prompt.txt", "exams": "RawExams", "evals": "evals"},
            "filename_pattern": r"^(?:(?:exam|student)_?)?(?P<id>[0-9]+)$", "identity_mode": "numeric",
            "max_combined_pdf_bytes": 50_000_000, "rubric_validation": {"mode": "headings", "approved_sha256": ""},
            "notes": "Generated rubric. Answer provenance is recorded in draft.json and the rubric PDF.",
        }
        _write_json(staging / "exam_config.json", config)
        shutil.copyfile(template, staging / "Prompts" / "prompt.template.txt")
        pages, figures = _render_pdf(draft, records, staging, manifest)
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        checks = []
        for options in ([], ["--check"]):
            result = subprocess.run([sys.executable, "-B", str(prepare), "--config", str(staging / "exam_config.json"), *options],
                                    cwd=staging, env=env, capture_output=True, text=True, timeout=90, check=False)
            output = (result.stdout + result.stderr).replace(str(staging), "OUTPUT")
            if result.returncode:
                raise ValueError("Toolkit compatibility validation failed:\n" + output)
            output = toolkit_validation_output(output)
            checks.append({"operation": "prepare --check" if options else "prepare", "returncode": result.returncode, "output": output})
        rubric_data = (staging / "Rubrics" / "rubric.pdf").read_bytes()
        report = {"exam_id": draft["exam_id"],
                  "task_count": len(draft["tasks"]), "criterion_count": len(manifest["items"]),
                  "total_max_points": draft["expected_total_max_points"], "rubric_pages": pages,
                  "visual_reference_count": len(figures),
                  "rubric_sha256": hashlib.sha256(rubric_data).hexdigest(), "toolkit_checks": checks}
        _write_json(staging / "generation_provenance.json", {
            "schema_version": 1, "exam_id": draft["exam_id"], "sources": records, "run": run_metadata,
            "grading_policy_origin": "model-generated",
            "visual_references": figures,
            "rubric_sha256": report["rubric_sha256"], "toolkit_prepare_sha256": hashlib.sha256(prepare.read_bytes()).hexdigest(),
            "prompt_template_sha256": hashlib.sha256(template.read_bytes()).hexdigest(),
        })
        _write_json(staging / "validation_report.json", report)
        review = ["Rubric generation notes", "",
                  f"{draft['title']} ({draft['exam_id']})", f"{len(draft['tasks'])} tasks; {len(manifest['items'])} criteria; {draft['expected_total_max_points']} points.", "",
                  "Scoring-toolkit structural compatibility checks passed.",
                  "Source page numbers are one-based positions in the original PDFs. Complete sources are copied into Sources/. Only selected visual references are included in the scoring PDF.",
                  "Summary denominators are tasks (exam subparts), never criteria. Tags are multi-label, so counts may overlap. Unknown tags remain unknown. Point-weighted totals are reported separately.",
                  "The separate draft.json is editable. Re-render into a new output folder after changes. Do not edit the generated prompt directly.", "", "Exam notes:", *["- " + note for note in draft["review_notes"]]]
        for task in draft["tasks"]:
            review.append(f"\nTask {task['task_id']} | solution origin: {task['solution_status']}")
            review.extend("- " + note for note in task["review_notes"])
        (staging / "NOTES.txt").write_text("\n".join(review) + "\n", encoding="utf-8")
        _publish_new(staging, destination)
        return report
    finally:
        if staging.exists():
            shutil.rmtree(staging)
