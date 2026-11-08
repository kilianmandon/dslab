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
                  "solver_group", "grader_model", "grader_model_source", "grading_conditions", "provenance_status"]
GROUP_COLUMNS = ["solver_model", "solver_settings", "solver_group",
                 "grader_model", "grader_model_source", "grading_conditions"]
COUNT_COLUMNS = ["expected_samples", "usable_grades", "missing_grades", "invalid_grades"]
TABLES = {
    "task_scores.csv": ("task_scores", SAMPLE_COLUMNS + ["course_id", "task_id", "awarded_points", "max_points",
        "score_fraction", "human_review_recommended", "rubric_sha256", "manifest_sha256", "tags_sha256",
        "result_path", "provenance_path"]),
    "exam_scores.csv": ("exam_scores", GROUP_COLUMNS + ["exam_id", "course_id", "category_id", "task_count",
        "unknown_task_count", "max_points", *COUNT_COLUMNS, "mean_score_fraction", "sample_sd", "grading_complete"]),
    "summary.csv": ("summary", GROUP_COLUMNS + ["category_id", "exams_with_category_tasks", "exams_with_usable_grades",
        "exam_ids_with_category_tasks", "exam_ids_with_usable_grades", *COUNT_COLUMNS, "mean_score_fraction", "grading_complete",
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


def _table(headers, rows):
    return ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers),
            *("| " + " | ".join(map(_md, row)) + " |" for row in rows), ""]


def render_markdown(report):
    counts = Counter(row["status"] for row in report["coverage"])
    lines = [f"# Evaluation: {_md(report['experiment_id'])}", "",
             f"{len(report['exams'])} exams; {len(report['tasks'])} tasks; {len(report['coverage'])} expected samples. "
             f"Grades: {counts['complete']} usable, {counts['missing']} missing, {counts['invalid']} invalid.", ""]
    if "selection" in report:
        selection = report["selection"]
        lines += [f"Using {len(selection['selected_exams'])}/{selection['total_exams']} exams with rubrics and saved grades. "
                  "Selection details are below.", ""]
    if not report["coverage"]:
        lines += ["This is an index-only report. No solution samples were requested.", ""]
    else:
        unverified = sum(sample["status"] == "complete" and sample.get("provenance_status") == "missing"
                         for sample in report["coverage"])
        if unverified:
            lines += [f"{unverified} grades have unverified grading history; default or declared grader labels are assumptions.", ""]

        grading_conditions = {row["grading_conditions"] for row in report["summary"]
                              if row["grading_conditions"] is not None}
        multiple_graders = len(grading_conditions) > 1
        model_keys = ("solver_model", "grader_model") if multiple_graders else ("solver_model",)
        models = {row[key] for row in report["summary"] for key in model_keys if row.get(key)}
        short_names = Counter(model.rsplit("/", 1)[-1] for model in models)

        def model_name(model):
            if not model:
                return "—"
            short = model.rsplit("/", 1)[-1]
            return short if short_names[short] == 1 else model

        def grader_name(row):
            grader = model_name(row["grader_model"])
            if row.get("grader_model_source") in ("default", "declared"):
                grader += f" ({row['grader_model_source']})"
            return grader

        if len(grading_conditions) == 1:
            graded = next(row for row in report["summary"] if row["grading_conditions"] is not None)
            lines += [f"Grader: {_md(grader_name(graded))}.", ""]
        headers = ["Solver", "Solver settings"] + (["Grader", "Grading setup"] if multiple_graders else [])
        metrics = ["Exams with usable grades", "Usable grades", "Mean score", "Grading complete"]

        def score_row(row, category=None):
            values = [model_name(row["solver_model"]), json.dumps(row["solver_settings"], sort_keys=True)]
            if multiple_graders:
                values += [grader_name(row), (row["grading_conditions"] or "—")[:8]]
            if category is not None:
                values.append(category)
            values += [f"{row['exams_with_usable_grades']}/{row['exams_with_category_tasks']}",
                       f"{row['usable_grades']}/{row['expected_samples']}", _percent(row["mean_score_fraction"]),
                       "N/A" if not row["exams_with_category_tasks"] else "yes" if row["grading_complete"] else "no"]
            return values

        lines += ["## Generation outcomes", ""]
        generation = Counter(row.get("generation_status") or "unrecorded" for row in report["coverage"])
        lines += [f"Generation status: {generation['ok']} ok; {generation['partial']} partial; "
                  f"{generation['failed']} failed; {generation['unrecorded']} unrecorded.", "",
                  "- **No generation errors:** Answer PDF produced without recorded errors.",
                  "- **Partial generations:** Answer PDF produced despite recorded errors.",
                  "- **Failed generations:** No answer PDF produced.",
                  "- **Unrecorded:** Generation status was not recorded.", "",
                  "Generation success is separate from grading coverage. Partial answers can still have usable grades.", ""]
        groups = defaultdict(list)
        for sample in report["coverage"]:
            groups[sample["solver_group"]].append(sample)
        rows = []
        for _, samples in sorted(groups.items()):
            outcomes = Counter(sample.get("generation_status") or "unrecorded" for sample in samples)
            rows.append([model_name(samples[0]["solver_model"]), json.dumps(samples[0]["solver_settings"], sort_keys=True),
                         *(outcomes[key] for key in ("ok", "partial", "failed", "unrecorded"))])
        lines += _table(["Solver", "Solver settings", "No generation errors", "Partial generations", "Failed generations", "Unrecorded"], rows)

        lines += ["## Overall scores", "",
                  "Exam counts: exams with usable grades / exams with category tasks. "
                  "Grade counts: usable grades / expected samples. "
                  "Grading complete means every expected sample has a usable grade for that row.", ""]
        lines += _table(headers + metrics, [score_row(row) for row in report["summary"] if row["category_id"] == "overall"])
        if multiple_graders:
            lines += ["Grading setups are kept separate; each row uses only grades from its own setup.", ""]
        names = {row["category_id"]: row["label"] for row in report["categories"]}
        lines += ["## Category scores", ""]
        lines += _table(headers + ["Category"] + metrics,
                        [score_row(row, names[row["category_id"]]) for row in report["summary"]
                         if row["category_id"] != "overall" and (row["exams_with_category_tasks"] or row["category_id"] in
                             ("tag:requires_image_input", "tag:requires_image_output"))])
        lines += ["Scores average samples within each exam, then weight exams equally. "
                  "Missing or invalid grades are excluded; N/A means no usable score.", ""]
    if counts["missing"] or counts["invalid"]:
        lines += ["<details>", "<summary>Missing and invalid grades</summary>", ""]
        lines += _table(["Sample", "Grade status", "Reason"],
                        [[row[key] for key in ("sample_id", "status", "error")]
                         for row in report["coverage"] if row["status"] != "complete"])
        lines += ["</details>", ""]
    if "selection" in report:
        selection = report["selection"]
        lines += ["<details>", "<summary>Exam selection</summary>", "",
                  "Selected exams: " + ", ".join(_md(name) for name in selection["selected_exams"]) + ".", "",
                  f"Excluded {selection['skipped_samples']} samples from {len(selection['skipped_exams'])} exams.", ""]
        if selection["skipped_exams"]:
            reasons = {"no_rubric": "No rubric bundle", "no_scores": "No saved scores"}
            lines += _table(["Excluded exam", "Reason", "Expected samples"],
                            [[row["exam"], reasons[row["reason"]], row["samples"]] for row in selection["skipped_exams"]])
        lines += ["</details>", ""]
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
        print(f"Grades: {counts['complete']} usable, {counts['missing']} missing, {counts['invalid']} invalid.")
        print(f"Report: {args.output.absolute() / 'report.md'}")
        return 2 if counts["missing"] or counts["invalid"] else 0
    except (ExamError, OSError, UnicodeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
