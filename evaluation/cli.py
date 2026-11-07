"""Command-line reporting; no inference, credentials, or PDF rendering."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import html
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

from command_line_scoring.exam_common import ExamError
from . import __version__
from .inputs import load_dataset, load_experiment
from .report import build_report
from .shared import strict_loads


SAMPLE_COLUMNS = ["sample_id", "exam_id", "solver_model", "solver_settings", "generation_status", "n_tasks_failed",
                  "solver_group", "grader_model", "reported_grader_model", "grading_conditions", "provenance_status"]
GROUP_COLUMNS = ["solver_model", "solver_settings", "solver_group",
                 "grader_model", "reported_grader_model", "grading_conditions"]
COUNT_COLUMNS = ["expected_samples", "completed_samples", "missing_samples",
                 "invalid_samples", "other_grader_samples"]
TABLES = {
    "task_scores.csv": ("task_scores", SAMPLE_COLUMNS + ["course_id", "task_id", "awarded_points", "max_points",
        "score_fraction", "human_review_recommended", "rubric_sha256", "manifest_sha256", "tags_sha256",
        "result_path", "provenance_path"]),
    "exam_scores.csv": ("exam_scores", GROUP_COLUMNS + ["exam_id", "course_id", "category_id", "task_count",
        "unknown_task_count", "max_points", *COUNT_COLUMNS, "mean_score_fraction", "sample_sd", "complete"]),
    "summary.csv": ("summary", GROUP_COLUMNS + ["category_id", "eligible_exams", "scored_exams",
        "eligible_exam_ids", "scored_exam_ids", *COUNT_COLUMNS, "mean_score_fraction", "complete",
        "comparison_set_id"]),
}


def _json(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _csv_value(value):
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def _csv(rows, columns):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: _csv_value(row.get(key)) for key in columns})
    return stream.getvalue().encode("utf-8")


def _md(value):
    return html.escape(str(value)).replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def _percent(value):
    return "N/A" if value is None else f"{100 * value:.2f}%"


def render_markdown(report):
    counts = Counter(row["status"] for row in report["coverage"])
    lines = [f"# Evaluation: {_md(report['experiment_id'])}", "",
             f"{len(report['tasks'])} tasks across {len(report['exams'])} exams. "
             f"Expected samples: {len(report['coverage'])}; graded: {counts['complete']}; "
             f"missing: {counts['missing']}; invalid: {counts['invalid']}.", "",
             "Scores summarize saved grader decisions; they do not independently establish answer quality.", "",
             "Within each exam/sample, category scores are awarded points divided by eligible maximum points. "
             "Samples are averaged within an exam; corpus scores average the available exam means equally. "
             "Missing results are never assigned zero. Empty categories are N/A. "
             "Capability and topic categories overlap and describe task requirements, not isolated capabilities.", ""]
    if "selection" in report:
        selection = report["selection"]
        lines += [f"Selected exams with a rubric and at least one saved score: "
                  f"{len(selection['selected_exams'])}/{selection['total_exams']}. "
                  f"Retained all {selection['selected_samples']} expected samples in those exams; "
                  f"{selection['skipped_samples']} samples belong to excluded exams. "
                  "This is a subset of the shared dataset, not a complete benchmark result.", "",
                  "Selected exams: " + ", ".join(_md(name) for name in selection["selected_exams"]) + ".", ""]
        if selection["skipped_exams"]:
            reasons = {"no_rubric": "No rubric bundle", "no_scores": "No saved scores"}
            lines += ["| Excluded exam | Reason | Expected samples |", "|---|---|---|"]
            for row in selection["skipped_exams"]:
                lines.append("| " + " | ".join(map(_md, [row["exam"], reasons[row["reason"]], row["samples"]])) + " |")
            lines.append("")
    if any(exam.get("course_id") for exam in report["exams"]):
        lines += ["Course categories average the available exam means within each course equally. "
                  "Overall scores still weight exams equally, so courses with more exams contribute more.", ""]
    if not report["coverage"]:
        lines += ["This is an index-only report. No solution samples were requested.", ""]
    else:
        generation = Counter(row.get("generation_status") or "unrecorded" for row in report["coverage"])
        lines += ["## Solver groups and generation outcomes", "",
                  f"Generation status: {generation['ok']} ok; {generation['partial']} partial; "
                  f"{generation['failed']} failed; {generation['unrecorded']} unrecorded.", "",
                  "Generation outcomes are supplied by the solver, independently of grading coverage. "
                  "A partial answer can have a complete grade. Missing grades are excluded from means; "
                  "partial answers with valid grades remain included. Complete below refers to grading coverage.", "",
                  "| Solver | Settings | Solver group | OK | Partial | Failed | Unrecorded |",
                  "|---|---|---|---|---|---|---|"]
        groups = defaultdict(list)
        for sample in report["coverage"]:
            groups[sample["solver_group"]].append(sample)
        for group, samples in sorted(groups.items()):
            outcomes = Counter(sample.get("generation_status") or "unrecorded" for sample in samples)
            values = [samples[0]["solver_model"], json.dumps(samples[0]["solver_settings"], sort_keys=True),
                      group[:8], *(outcomes[key] for key in ("ok", "partial", "failed", "unrecorded"))]
            lines.append("| " + " | ".join(map(_md, values)) + " |")
        lines.append("")
        unverified = sum(sample["status"] == "complete" and sample.get("provenance_status") == "missing"
                         for sample in report["coverage"])
        if unverified:
            lines += [f"Grading provenance: {unverified} valid grades have no companion provenance file. "
                      "Their historical grading inputs are unverified; grader settings, when declared, "
                      "are supplied information rather than independently verified metadata. "
                      "Unknown grader settings remain labelled unknown.", ""]
        lines += ["## Overall scores", "", "| Solver | Grader | Group | Exam coverage | Sample coverage | Mean | Complete |",
                  "|---|---|---|---|---|---|---|"]
        for row in report["summary"]:
            if row["category_id"] != "overall":
                continue
            group = f"{row['solver_group'][:8]}/{(row['grading_conditions'] or 'unknown')[:8]}"
            lines.append("| " + " | ".join(map(_md, [row["solver_model"],
                row["grader_model"] or "unknown", group,
                f"{row['scored_exams']}/{row['eligible_exams']}",
                f"{row['completed_samples']}/{row['expected_samples']}",
                _percent(row["mean_score_fraction"]), "yes" if row["complete"] else "no"])) + " |")
        lines += ["", "Incomplete means describe only available results. Compare complete rows with matching "
                  "comparison_set_id values and compatible grading conditions; the CSVs retain exact exam IDs, "
                  "settings and hashes. Samples with other grading conditions count separately toward coverage.", ""]
        names = {row["category_id"]: row["label"] for row in report["categories"]}
        lines += ["## Category scores", "",
                  "| Solver | Group | Category | Exams | Samples | Mean | Complete |",
                  "|---|---|---|---|---|---|---|"]
        for row in report["summary"]:
            if row["category_id"] == "overall":
                continue
            if not row["eligible_exams"] and row["category_id"] not in (
                    "tag:requires_image_input", "tag:requires_image_output"):
                continue
            group = f"{row['solver_group'][:8]}/{(row['grading_conditions'] or 'unknown')[:8]}"
            values = [row["solver_model"], group, names[row["category_id"]],
                      f"{row['scored_exams']}/{row['eligible_exams']}",
                      f"{row['completed_samples']}/{row['expected_samples']}",
                      _percent(row["mean_score_fraction"]),
                      "N/A" if not row["eligible_exams"] else "yes" if row["complete"] else "no"]
            lines.append("| " + " | ".join(map(_md, values)) + " |")
        lines.append("")
    if counts["missing"] or counts["invalid"]:
        lines += ["## Unavailable samples", "", "| Sample | Status | Reason |", "|---|---|---|"]
        for row in report["coverage"]:
            if row["status"] != "complete":
                lines.append("| " + " | ".join(_md(row[key]) for key in ("sample_id", "status", "error")) + " |")
        lines.append("")
    unknown = sum(len(c["unknown_members"]) for c in report["categories"])
    output_names = ["task_categories.json"]
    if report["coverage"]:
        output_names.extend(TABLES)
    output_names.append("provenance.json")
    lines += [f"Unknown task/tag assignments: {unknown}. Unknowns are excluded from positive tag selections "
              "and retained in task_categories.json and per-exam/category counts.", "",
              "The expected sample inventory, including generation outcomes, grading status and errors, is retained in "
              "provenance.json under samples.", "",
              "Artifacts: " + ", ".join(output_names) + ".", ""]
    return "\n".join(lines).encode("utf-8")


def write_report(report: dict, destination: Path) -> None:
    """Publish a new directory; never replace an existing report or input file."""
    destination = destination.absolute()
    if destination.exists() or destination.is_symlink():
        raise ExamError(f"Output already exists: {destination}; choose a new directory")
    artifacts = {
        "task_categories.json": _json({"schema_version": 1, "unit_of_analysis": "exam_subpart",
                                      "multilabel": True, "tasks": report["tasks"],
                                      "categories": report["categories"]}),
        "report.md": render_markdown(report),
    }
    if report["coverage"]:
        for filename, (key, columns) in TABLES.items():
            artifacts[filename] = _csv(report[key], columns)
    root = Path(__file__).resolve().parent
    code = list(root.glob("*.py")) + [root.parent / "command_line_scoring/exam_common.py",
                                      root.parent / "rubric-generation/rubricgen/taxonomy.py"]
    provenance = {
        "schema_version": 1, "evaluation_version": __version__, "experiment_id": report["experiment_id"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0], "config_path": report["config_path"], "inputs": report["inputs"],
        "exams": report["exams"], "samples": report["coverage"],
        "source_code_sha256": {str(p.relative_to(root.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted(code)},
        "aggregation": {"within_exam_sample": "sum_awarded_points / sum_eligible_max_points",
                        "within_exam": "equal_sample_mean", "across_exams": "equal_exam_mean",
                        "sample_sd": "sample standard deviation (n-1), null when n<2",
                        "missing_results": "excluded_from_means_and_reported_in_coverage",
                        "empty_categories": "null", "unknown_tags": "excluded_and_counted",
                        "different_grading_conditions": "separate_groups"},
        "artifacts": {name: hashlib.sha256(data).hexdigest() for name, data in artifacts.items()},
    }
    if "dataset_path" in report:
        provenance["dataset_path"] = report["dataset_path"]
    if "selection" in report:
        provenance["selection"] = report["selection"]
    artifacts["provenance.json"] = _json(provenance)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent))
    reserved = False
    try:
        for name, data in artifacts.items():
            (stage / name).write_bytes(data)
        # Exclusive reservation prevents another invocation from replacing a
        # report at the same destination. Rename publishes all files together.
        destination.mkdir()
        reserved = True
        os.replace(stage, destination)
        reserved = False
    finally:
        if stage.exists():
            shutil.rmtree(stage)
        if reserved:
            destination.rmdir()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Index rubric tasks and evaluate saved grades entirely offline.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, help="Evaluation configuration JSON; paths resolve relative to it")
    source.add_argument("--dataset", type=Path, help="Shared dataset containing samples.jsonl, scores and exported rubric bundles")
    parser.add_argument("--rubrics", type=Path, help="Original rubric output folder, searched recursively (requires --dataset)")
    parser.add_argument("--grader-settings", help="Declared shared grader request settings as JSON containing deployment; used only for dataset scores without provenance")
    parser.add_argument("--available-exams", action="store_true",
                        help="Use exams with a rubric and at least one saved score; retain all their expected samples (requires --dataset)")
    parser.add_argument("--output", required=True, type=Path, help="New output directory; existing paths are never replaced")
    args = parser.parse_args(argv)
    if (args.rubrics is not None or args.grader_settings is not None or args.available_exams) and args.dataset is None:
        parser.error("--rubrics, --grader-settings and --available-exams require --dataset")
    try:
        if args.output.exists() or args.output.is_symlink():
            raise ExamError(f"Output already exists: {args.output}; choose a new directory")
        grader_settings = strict_loads(args.grader_settings) if args.grader_settings is not None else None
        if args.grader_settings is not None and not isinstance(grader_settings, dict):
            raise ExamError("--grader-settings must be a JSON object containing deployment")
        report = build_report(load_dataset(args.dataset, rubrics=args.rubrics, grader_settings=grader_settings,
                                          available_exams=args.available_exams)
                              if args.dataset else load_experiment(args.config))
        write_report(report, args.output)
        counts = Counter(row["status"] for row in report["coverage"])
        if "selection" in report:
            selection = report["selection"]
            print(f"Selected {len(selection['selected_exams'])}/{selection['total_exams']} exams; "
                  f"excluded {len(selection['skipped_exams'])} exams ({selection['skipped_samples']} samples).")
        print(f"Indexed {len(report['tasks'])} tasks across {len(report['exams'])} exams.")
        print(f"Samples: {counts['complete']} complete, {counts['missing']} missing, {counts['invalid']} invalid.")
        print(f"Report: {args.output.absolute() / 'report.md'}")
        return 2 if counts["missing"] or counts["invalid"] else 0
    except (ExamError, OSError, UnicodeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
