"""Small authored fixtures: no model calls, scientific claims, or PDF rendering.

The PDF-shaped bytes are only hash inputs. The evaluation tool must not need to
parse PDFs to join already-produced rubric and grading artifacts.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ExperimentFixture:
    """Create portable experiment inputs in a caller-owned temporary directory."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "evaluation.config.json"
        self.exams: dict[str, dict] = {}
        self.samples: dict[str, dict] = {}
        self.experiment = {"schema_version": 1, "experiment_id": "synthetic-evaluation",
                           "exams": [], "samples": []}

    def add_exam(self, exam_id: str, *, maxima=(1.5, 0.5, 2.0)) -> dict:
        # Use the production registry so adding a capability does not silently
        # turn all test fixtures into examples with accidental unknown labels.
        from evaluation.shared import TAGS

        bundle = self.root / exam_id
        for name in ("Rubrics", "Prompts", "RawExams", "evals", "Sources"):
            (bundle / name).mkdir(parents=True, exist_ok=True)
        rubric = bundle / "Rubrics/rubric.pdf"
        rubric.write_bytes(f"%PDF-1.4\nSYNTHETIC HASH FIXTURE: rubric {exam_id}\n".encode())
        source = bundle / "Sources/exam.pdf"
        source.write_bytes(f"%PDF-1.4\nSYNTHETIC HASH FIXTURE: questions {exam_id}\n".encode())
        solutions = bundle / "Sources/solutions.pdf"
        solutions.write_bytes(f"%PDF-1.4\nSYNTHETIC HASH FIXTURE: solutions {exam_id}\n".encode())
        prompt = bundle / "Prompts/prompt.txt"
        prompt.write_text(f"Synthetic grading prompt for {exam_id}.\n", encoding="utf-8")
        (bundle / "Prompts/prompt.template.txt").write_text("Synthetic template.\n", encoding="utf-8")
        criterion_ids = ("1.a.1", "1.a.2", "1.b.1")
        items = [{"rubric_item": criterion_id, "rubric_name": f"Synthetic {criterion_id}",
                  "max_points": maximum, "part_id": "1.a" if i < 2 else "1.b",
                  "problem_id": "1", "score_mode": "continuous", "notes": "Authored test criterion.",
                  "dependencies": []}
                 for i, (criterion_id, maximum) in enumerate(zip(criterion_ids, maxima))]
        manifest = {"exam_id": exam_id, "expected_total_max_points": sum(maxima), "items": items}
        manifest_path = bundle / "rubric_manifest.json"
        write_json(manifest_path, manifest)
        config = {
            "schema_version": 1, "exam_id": exam_id, "exam_title": f"Synthetic {exam_id}",
            "approved_for_scoring": False,
            "paths": {"manifest": "rubric_manifest.json", "rubric": "Rubrics/rubric.pdf",
                      "prompt_template": "Prompts/prompt.template.txt", "prompt": "Prompts/prompt.txt",
                      "exams": "RawExams", "evals": "evals"},
            "filename_pattern": r"^(?:(?:exam|student)_?)?(?P<id>[0-9]+)$",
            "identity_mode": "numeric", "max_combined_pdf_bytes": 50_000_000,
            "rubric_validation": {"mode": "headings", "approved_sha256": ""},
            "notes": "Synthetic fixture, not a model performance measurement.",
        }
        config_path = bundle / "exam_config.json"
        write_json(config_path, config)
        tasks = []
        for task_id, selected, maximum in (("1.a", criterion_ids[:2], sum(maxima[:2])),
                                            ("1.b", criterion_ids[2:], maxima[2])):
            tags = {key: False for key in TAGS}
            tags.update(requires_calculations=True,
                        requires_image_input=True if task_id == "1.a" else None,
                        requires_explanation=task_id == "1.b")
            tasks.append({"task_id": task_id, "problem_id": "1", "title": f"Synthetic task {task_id}",
                          "max_points": maximum, "question_pages": [1], "solution_pages": [1],
                          "solution_status": "supplied", "criterion_ids": list(selected), "tags": tags,
                          "tag_rationale": {key: "Authored fixture label." for key in TAGS},
                          "topics": ["stoichiometry"] if task_id == "1.a" else ["data_analysis"],
                          "review_notes": []})
        tags_path = bundle / "task_tags_and_topics.json"
        write_json(tags_path, {"schema_version": 1, "exam_id": exam_id,
                               "unit_of_analysis": "exam_subpart", "tasks": tasks})
        bundle_provenance = bundle / "provenance.json"
        write_json(bundle_provenance, {
            "schema_version": 1, "exam_id": exam_id,
            "sources": {"exam": {"sha256": digest(source), "page_count": 1,
                                   "copy_path": "Sources/exam.pdf", "original_filename": "exam.pdf"},
                        "solutions": {"sha256": digest(solutions), "page_count": 1,
                                      "copy_path": "Sources/solutions.pdf", "original_filename": "solutions.pdf"}},
            "artifacts": {str(path.relative_to(bundle)): digest(path)
                          for path in (rubric, manifest_path, config_path, tags_path, prompt)},
            "generation": {"generation_method": "synthetic_fixture"},
        })
        self.experiment["exams"].append({"exam_id": exam_id, "bundle": exam_id,
                                         "scoring_config": f"{exam_id}/exam_config.json"})
        record = {"bundle": bundle, "config": config_path, "manifest": manifest_path,
                  "rubric": rubric, "tags": tags_path, "provenance": bundle_provenance,
                  "prompt": prompt, "source": source, "items": items}
        self.exams[exam_id] = record
        return record

    def add_sample(self, exam_id: str, sample_id: str, scores, *, solver_model="solver-a",
                   strategy="single-shot", grader_model="grader-a",
                   solver_settings=None) -> dict:
        exam = self.exams[exam_id]
        number = len(self.samples) + 1
        result_path = exam["bundle"] / "evals" / f"Exam{number:03d}.json"
        sidecar_path = result_path.parent / ".provenance" / result_path.name
        submission_path = exam["bundle"] / "RawExams" / result_path.with_suffix(".pdf").name
        submission_path.write_bytes(f"%PDF-1.4\nSYNTHETIC HASH FIXTURE: answers {sample_id}\n".encode())
        result = {"grades": [{"rubric_item": item["rubric_item"], "rubric_name": item["rubric_name"],
                               "max_points": item["max_points"], "awarded_points": score,
                               "explanation": "Authored synthetic score."}
                              for item, score in zip(exam["items"], scores)],
                  "human_review_recommended": False, "human_review_reason": ""}
        write_json(result_path, result)
        write_json(sidecar_path, {
            "schema_version": 1, "result_sha256": digest(result_path),
            "completed_at_utc": "2026-01-01T00:00:00Z",
            "fingerprint": {
                "exam_id": exam_id, "config_sha256": digest(exam["config"]),
                "manifest_sha256": digest(exam["manifest"]), "rubric_sha256": digest(exam["rubric"]),
                "prompt_sha256": digest(exam["prompt"]), "exam_sha256": digest(submission_path),
                "exam_filename": submission_path.name, "toolkit_version": "synthetic-1",
                "source_code_sha256": {"score_exams.py": hashlib.sha256(b"historical synthetic scorer").hexdigest()},
                "library_versions": {"python": "3.12.0", "openai": "synthetic"},
                "request": {"provider": "synthetic", "deployment": grader_model,
                            "reasoning_effort": "low", "max_output_tokens": 1000},
            },
            "response": {"reported_model": grader_model, "elapsed_seconds": 0},
        })
        sample = {"sample_id": sample_id, "exam_id": exam_id, "solver_model": solver_model,
                  "strategy": strategy, "result": str(result_path.relative_to(self.root))}
        if solver_settings is not None:
            sample["solver_settings"] = copy.deepcopy(solver_settings)
        self.experiment["samples"].append(sample)
        record = {"result": result_path, "provenance": sidecar_path,
                  "submission": submission_path, "metadata": sample}
        self.samples[sample_id] = record
        return record

    def refresh_bundle_hash(self, exam_id: str, artifact: str) -> None:
        exam = self.exams[exam_id]
        provenance = read_json(exam["provenance"])
        provenance["artifacts"][artifact] = digest(exam["bundle"] / artifact)
        write_json(exam["provenance"], provenance)

    def refresh_result_hash(self, sample_id: str) -> None:
        sample = self.samples[sample_id]
        provenance = read_json(sample["provenance"])
        provenance["result_sha256"] = digest(sample["result"])
        write_json(sample["provenance"], provenance)

    def write(self) -> Path:
        write_json(self.path, self.experiment)
        return self.path
