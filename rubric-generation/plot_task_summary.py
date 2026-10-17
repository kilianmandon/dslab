"""Export a presentation-friendly, provisional task distribution as a PDF.

Usage: python plot_task_summary.py RUN/bundle/task_summary.json --output chart.pdf
This is an offline reader. It never changes the source bundle or calls a model.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen import canvas


LABELS = {
    "requires_image_input": "Interpret an image or diagram",
    "requires_image_output": "Produce a drawing or visual",
    "requires_calculations": "Perform numerical calculations",
    "requires_table_interpretation": "Interpret a table",
    "requires_equation_balancing": "Balance atoms or charge",
    "requires_chemical_equations": "Use chemical equations",
    "requires_explanation": "Explain or justify a conclusion",
    "requires_cross_task_context": "Use another task's result",
    "requires_unit_conversion": "Convert units or concentration",
    "requires_nomenclature": "Apply chemical naming rules",
    "requires_structure_from_name": "Draw a structure from its name",
    "requires_name_from_structure": "Name a supplied structure",
    "requires_reaction_mechanism": "Describe a reaction mechanism",
    "requires_stereochemistry": "Reason about stereochemistry",
}


def _load(path: Path) -> tuple[dict, str]:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    def nonfinite(value):
        raise ValueError(f"Invalid nonfinite JSON value: {value}")

    data = path.read_bytes()
    summary = json.loads(data.decode("utf-8-sig"), object_pairs_hook=unique, parse_constant=nonfinite)
    if not isinstance(summary, dict) or summary.get("schema_version") != 1:
        raise ValueError("Expected a version 1 task_summary.json object")
    count = summary.get("total_tasks")
    if type(count) is not int or count < 0:
        raise ValueError("total_tasks must be a nonnegative integer")
    points = summary.get("total_points")
    if type(points) not in (int, float) or not math.isfinite(points) or points < 0:
        raise ValueError("total_points must be finite and nonnegative")
    tags = summary.get("tags")
    if not isinstance(tags, dict) or set(tags) != set(LABELS):
        raise ValueError("The summary must contain exactly the 14 registered capability tags")
    for tag, row in tags.items():
        if not isinstance(row, dict):
            raise ValueError(f"{tag}: expected a summary object")
        counts = [row.get(f"{state}_count") for state in ("true", "false", "unknown")]
        if any(type(value) is not int or value < 0 for value in counts) or sum(counts) != count:
            raise ValueError(f"{tag}: true/false/unknown counts must be nonnegative integers summing to total_tasks")
    return summary, hashlib.sha256(data).hexdigest()


def render_summary(summary_path: Path, output: Path) -> dict:
    summary_path, output = Path(summary_path), Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    summary, digest = _load(summary_path)
    count = summary["total_tasks"]
    width, height = landscape(A4)
    page = io.BytesIO()
    pdf = canvas.Canvas(page, pagesize=(width, height), invariant=1)
    pdf.setTitle("Task requirements - provisional unreviewed draft")
    pdf.setAuthor("Rubric generation: offline task-summary export")
    dark = colors.HexColor("#163147")
    blue = colors.HexColor("#2474a6")
    amber = colors.HexColor("#c88a2e")
    grey = colors.HexColor("#667581")
    grid = colors.HexColor("#dfe6eb")

    pdf.setFillColor(dark)
    pdf.setFont("Helvetica-Bold", 20)
    pdf.drawString(38, height - 42, "What does this exam require?")
    pdf.setFillColor(colors.HexColor("#9c2c21"))
    pdf.setFont("Helvetica-Bold", 9)
    pdf.drawRightString(width - 38, height - 39, "DRAFT / PROVISIONAL / UNREVIEWED")
    pdf.setFillColor(grey)
    pdf.setFont("Helvetica", 10)
    pdf.drawString(38, height - 64, f"{count} task parts | {summary['total_points']:g} maximum points | Unweighted task counts")
    exam_id = str(summary.get("exam_id", "Exam identifier not recorded")).replace("\n", " ")
    # Identifiers are ASCII in the generator schema; reject rather than silently
    # replacing unsupported glyphs if another source changes the contract.
    if not exam_id.isascii():
        raise ValueError("exam_id must use the generator's ASCII identifier format")
    pdf.setFont("Helvetica", 8)
    pdf.drawString(38, height - 79, exam_id)

    plot_left, plot_width = 260, 420
    plot_top, row_height = height - 143, 25
    plot_bottom = plot_top - (len(LABELS) - 1) * row_height - 12
    scale_max = max(count, 1)
    pdf.setFont("Helvetica", 9)
    pdf.setFillColor(blue)
    pdf.rect(plot_left, height - 106, 12, 6, fill=1, stroke=0)
    pdf.drawString(plot_left + 18, height - 107, "Required (true)")
    pdf.setFillColor(amber)
    pdf.rect(plot_left + 140, height - 106, 12, 6, fill=1, stroke=0)
    pdf.drawString(plot_left + 158, height - 107, "Unknown / needs review")

    pdf.setFillColor(grey)
    pdf.setFont("Helvetica-Bold", 8)
    pdf.drawRightString(737, height - 123, "TRUE")
    pdf.drawRightString(width - 38, height - 123, "UNKNOWN")
    tick_step = max(1, math.ceil(scale_max / 6))
    ticks = sorted(set(range(0, scale_max + 1, tick_step)) | {scale_max})
    pdf.setLineWidth(0.5)
    for tick in ticks:
        x = plot_left + plot_width * tick / scale_max
        pdf.setStrokeColor(grid)
        pdf.line(x, plot_bottom, x, plot_top + 11)
        pdf.setFillColor(grey)
        pdf.setFont("Helvetica", 8)
        pdf.drawCentredString(x, plot_bottom - 14, str(tick))

    ordered = sorted(LABELS, key=lambda tag: (-summary["tags"][tag]["true_count"], LABELS[tag]))
    for index, tag in enumerate(ordered):
        y = plot_top - index * row_height
        row = summary["tags"][tag]
        true, unknown = row["true_count"], row["unknown_count"]
        pdf.setFillColor(dark)
        pdf.setFont("Helvetica", 9)
        pdf.drawString(38, y - 3, LABELS[tag])
        pdf.setFillColor(blue)
        pdf.rect(plot_left, y, plot_width * true / scale_max, 6, fill=1, stroke=0)
        pdf.setFillColor(amber)
        pdf.rect(plot_left, y - 8, plot_width * unknown / scale_max, 5, fill=1, stroke=0)
        pdf.setFillColor(blue)
        pdf.setFont("Helvetica-Bold", 10)
        pdf.drawRightString(737, y - 3, str(true))
        pdf.setFillColor(amber)
        pdf.drawRightString(width - 38, y - 3, str(unknown))

    pdf.showPage()
    pdf.save()

    # Generate fully in memory, then atomically publish without replacing an
    # existing file, even if another writer creates it after the initial check.
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".tmp", dir=output.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(page.getvalue())
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return {"output": str(output), "total_tasks": count, "tags": len(LABELS), "review_status": "unreviewed_draft", "summary_sha256": digest}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, help="Generated bundle/task_summary.json")
    parser.add_argument("--output", type=Path, required=True, help="New PDF file; existing files are never overwritten")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(render_summary(args.summary, args.output), indent=2))
        return 0
    except (ValueError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
