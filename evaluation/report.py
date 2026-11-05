"""Deterministic task slices and sample-then-exam aggregation.

All scores are fractions in [0, 1]. Empty denominators remain None. We never
pool different solver settings or grading conditions into the same mean.
"""
from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
import hashlib
import json
from statistics import stdev

from command_line_scoring.exam_common import exact_sum, numeric
from .shared import TAGS, TOPICS


def _sum(values):
    return exact_sum(Decimal(str(value)) for value in values)


def _mean(values):
    return float(_sum(values) / len(values)) if values else None


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _definitions(tasks):
    definitions = [{"category_id": "overall", "label": "All tasks", "kind": "overall",
                    "key": None, "description": "Every indexed task."}]
    for course_id in sorted({task["course_id"] for task in tasks if task.get("course_id")}):
        definitions.append({"category_id": f"course:{course_id}", "label": f"Course: {course_id}",
                            "kind": "course", "key": course_id,
                            "description": f"All tasks in exams assigned to course {course_id}."})
    for kind, labels in (("tag", TAGS), ("topic", TOPICS)):
        for key, description in labels.items():
            label = key.removeprefix("requires_").replace("_", " ").capitalize()
            definitions.append({"category_id": f"{kind}:{key}", "label": label,
                                "kind": kind, "key": key, "description": description})
    for category in definitions:
        category["members"] = []
        category["unknown_members"] = []
        for task in tasks:
            member = {"exam_id": task["exam_id"], "task_id": task["task_id"]}
            kind, key = category["kind"], category["key"]
            if (kind == "overall" or
                    (kind == "course" and task.get("course_id") == key) or
                    (kind == "tag" and task["tags"].get(key) is True) or
                    (kind == "topic" and key in task["topics"])):
                category["members"].append(member)
            elif kind == "tag" and task["tags"].get(key) is None:
                category["unknown_members"].append(member)
    return definitions


def build_report(loaded: dict) -> dict:
    """Return the index, per-sample slices, per-exam means and corpus means.

    Missing samples have no known grader. For every observed grading condition,
    retain the whole expected solver/exam sample inventory and separately count
    completed samples with other graders. This makes incomplete comparisons visible.
    """
    tasks = loaded["tasks"]
    course_by_exam = {exam["exam_id"]: exam.get("course_id") for exam in loaded["exams"]}
    lookup = {(t["exam_id"], t["task_id"]): t for t in tasks}
    categories = _definitions(tasks)
    selections = {}
    for category in categories:
        members = defaultdict(list)
        unknown = defaultdict(int)
        for member in category["members"]:
            members[member["exam_id"]].append(lookup[(member["exam_id"], member["task_id"])])
        for member in category["unknown_members"]:
            unknown[member["exam_id"]] += 1
        for exam in loaded["exams"]:
            exam_id = exam["exam_id"]
            selected = members[exam_id]
            selections[(exam_id, category["category_id"])] = {
                "task_ids": [t["task_id"] for t in selected],
                "task_count": len(selected), "unknown_task_count": unknown[exam_id],
                "max_points": numeric(_sum(t["max_points"] for t in selected)),
            }

    scores_by_sample = defaultdict(dict)
    for score in loaded["task_scores"]:
        scores_by_sample[score["sample_id"]][score["task_id"]] = score
    category_scores = []
    fractions = {}
    metadata_keys = ("sample_id", "exam_id", "solver_model",
                     "solver_settings", "solver_group", "grader_model", "grading_conditions",
                     "generation_status", "n_tasks_failed",
                     "reported_grader_model", "result_path", "provenance_path", "human_review_recommended")
    for sample in loaded["coverage"]:
        if sample["status"] != "complete":
            continue
        for category in categories:
            category_id = category["category_id"]
            selection = selections[(sample["exam_id"], category_id)]
            awarded = _sum(scores_by_sample[sample["sample_id"]][task_id]["awarded_points"]
                           for task_id in selection["task_ids"])
            maximum = Decimal(str(selection["max_points"]))
            fraction = float(awarded / maximum) if maximum else None
            row = {key: sample.get(key) for key in metadata_keys}
            row.update(category_id=category_id, course_id=course_by_exam[sample["exam_id"]],
                       **{k: v for k, v in selection.items() if k != "task_ids"},
                       awarded_points=numeric(awarded), score_fraction=fraction)
            category_scores.append(row)
            fractions[(sample["sample_id"], category_id)] = fraction

    solver_samples = defaultdict(list)
    for sample in loaded["coverage"]:
        solver_samples[sample["solver_group"]].append(sample)
    exam_scores, summary = [], []
    for solver_group, samples in sorted(solver_samples.items()):
        conditions = sorted({r["grading_conditions"] for r in samples if r["status"] == "complete"})
        if not conditions:
            conditions = [None]
        planned_exam_ids = sorted({r["exam_id"] for r in samples})
        for condition in conditions:
            representative = next((r for r in samples if r["status"] == "complete" and
                                   r["grading_conditions"] == condition), samples[0])
            group = {key: representative.get(key) for key in
                     ("solver_model", "solver_settings", "solver_group")}
            group.update(grading_conditions=condition,
                         grader_model=representative.get("grader_model") if condition else None,
                         reported_grader_model=representative.get("reported_grader_model") if condition else None)
            prompts = {r["exam_id"]: r["prompt_sha256"] for r in samples
                       if r["status"] == "complete" and r["grading_conditions"] == condition}
            group_exam_rows = defaultdict(list)
            for exam_id in planned_exam_ids:
                expected = [r for r in samples if r["exam_id"] == exam_id]
                completed = [r for r in expected if r["status"] == "complete" and
                             r["grading_conditions"] == condition]
                counts = {
                    "expected_samples": len(expected), "completed_samples": len(completed),
                    "missing_samples": sum(r["status"] == "missing" for r in expected),
                    "invalid_samples": sum(r["status"] == "invalid" for r in expected),
                    "other_grader_samples": sum(r["status"] == "complete" and
                                                r["grading_conditions"] != condition for r in expected),
                }
                for category in categories:
                    category_id = category["category_id"]
                    selection = selections[(exam_id, category_id)]
                    values = [fractions[(r["sample_id"], category_id)] for r in completed]
                    values = [v for v in values if v is not None]
                    row = dict(group, exam_id=exam_id, course_id=course_by_exam[exam_id],
                               category_id=category_id, **counts,
                               **{k: v for k, v in selection.items() if k != "task_ids"},
                               mean_score_fraction=_mean(values),
                               sample_sd=stdev(values) if len(values) > 1 else None,
                               complete=len(completed) == len(expected))
                    exam_scores.append(row)
                    group_exam_rows[category_id].append(row)
            for category in categories:
                category_id = category["category_id"]
                eligible = [r for r in group_exam_rows[category_id] if r["max_points"] > 0]
                scored = [r for r in eligible if r["mean_score_fraction"] is not None]
                totals = {key: sum(r[key] for r in eligible) for key in counts}
                # Include the per-exam grading protocol: two separately loaded
                # reports may use the same rubric with different instructions.
                # Unknown prompts remain None for entirely unavailable exams.
                comparison_set = [
                    {"exam_id": t["exam_id"], "task_id": t["task_id"],
                     "rubric_sha256": t["rubric_sha256"], "manifest_sha256": t["manifest_sha256"],
                     "tags_sha256": t["tags_sha256"], "scoring_prompt_sha256": prompts.get(t["exam_id"])}
                    for t in tasks if t["exam_id"] in planned_exam_ids and
                    t["task_id"] in selections[(t["exam_id"], category_id)]["task_ids"]
                ]
                comparison_set.sort(key=lambda t: (t["exam_id"], t["task_id"]))
                summary.append(dict(
                    group, category_id=category_id, eligible_exams=len(eligible),
                    scored_exams=len(scored), eligible_exam_ids=[r["exam_id"] for r in eligible],
                    scored_exam_ids=[r["exam_id"] for r in scored],
                    mean_score_fraction=_mean([r["mean_score_fraction"] for r in scored]),
                    complete=bool(eligible) and all(r["complete"] for r in eligible),
                    comparison_set_id=_hash(comparison_set), **totals,
                ))
    return dict(loaded, categories=categories, category_scores=category_scores,
                exam_scores=exam_scores, summary=summary)
