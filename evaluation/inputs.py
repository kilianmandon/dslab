"""Validate historical grading artifacts and join criterion scores to tasks.

No credentials, model clients, PDF rendering, or inference are involved. Missing
and invalid samples remain coverage records; malformed experiment definitions
and inconsistent rubric bundles fail before a report can be generated.
"""
from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from .shared import (
    TAGS, Config, ExamError, canonical_json, exact_sum, load_config, number,
    numeric, object_hash, sha256, strict_loads, summarize_tasks, text, validate_result,
)


# Matches the SwissAI scorer's default; this is an assumption when history is absent.
DEFAULT_GRADER_MODEL = "RCP-AIaaS/zai-org/GLM-5.3-Flash"


def _fields(value: Any, required: set[str], optional: set[str], label: str) -> dict:
    if not isinstance(value, dict) or not required <= value.keys() or value.keys() - required - optional:
        raise ExamError(f"{label}: required fields {sorted(required)}, optional fields {sorted(optional)}")
    return value


def _digest(value: Any, label: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ExamError(f"{label}: expected a SHA256 hex digest")
    return value


def _version(value: dict, label: str) -> None:
    if type(value.get("schema_version")) is not int or value["schema_version"] != 1:
        raise ExamError(f"{label}: unsupported schema_version")


def _path(base: Path, value: Any, label: str) -> Path:
    return (base / text(value, label)).resolve()


class _Snapshots:
    def __init__(self) -> None:
        self.records: dict[str, dict] = {}

    def read(self, path: Path) -> bytes:
        path = path.resolve()
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            self.records[str(path)] = {"path": str(path), "sha256": None, "status": "missing"}
            raise
        record = {"path": str(path), "sha256": sha256(data), "status": "present"}
        previous = self.records.get(str(path))
        if previous is not None and previous != record:
            raise ExamError(f"Input changed while loading experiment: {path}")
        self.records[str(path)] = record
        return data

    def json(self, path: Path) -> Any:
        value = strict_loads(self.read(path).decode("utf-8-sig"))
        # JSON exponents such as 1e999 can overflow to inf without using a
        # forbidden NaN/Infinity literal. Never carry those into report output.
        try:
            canonical_json(value)
        except ValueError as exc:
            raise ExamError(f"Nonfinite value in JSON input: {path}") from exc
        return value

    def checked(self, path: Path, expected: Any, label: str) -> bytes:
        data = self.read(path)
        if sha256(data) != _digest(expected, label):
            raise ExamError(f"{label}: SHA256 mismatch for {path}")
        return data


def _config(path: Path, snapshots: _Snapshots) -> Config:
    raw = snapshots.read(path)
    config = load_config(path)
    if sha256(raw) != config.config_sha256:
        raise ExamError(f"Scoring config changed while loading: {path}")
    snapshots.checked(config.file("manifest"), config.manifest_sha256, "scoring manifest")
    return config


def _source(provenance: dict, role: str, *, required: bool = False) -> dict | None:
    sources = provenance.get("sources")
    if not isinstance(sources, dict):
        raise ExamError("Bundle provenance needs sources")
    record = sources.get(role)
    if record is None and not required:
        return None
    if not isinstance(record, dict):
        raise ExamError(f"Bundle provenance needs sources.{role}")
    _digest(record.get("sha256"), f"sources.{role}.sha256")
    if type(record.get("page_count")) is not int or record["page_count"] <= 0:
        raise ExamError(f"sources.{role}.page_count must be a positive integer")
    return record


def _verify_source(bundle: Path, role: str, source: dict | None, snapshots: _Snapshots) -> str:
    if source is None:
        return "not_supplied"
    relative = Path(text(source.get("copy_path", f"Sources/{role}.pdf"), "source copy_path"))
    path = (bundle / relative).resolve()
    if relative.is_absolute() or ".." in relative.parts or not path.is_relative_to(bundle):
        raise ExamError(f"Source copy_path must remain inside its bundle: {relative}")
    try:
        snapshots.checked(path, source["sha256"], f"source {role}")
    except FileNotFoundError:
        return "unavailable"
    return "verified"


def _load_exam(entry: dict, base: Path, snapshots: _Snapshots) -> tuple[dict, Config, list[dict]]:
    _fields(entry, {"exam_id", "bundle", "scoring_config"}, {"course_id"}, "exam")
    exam_id = text(entry["exam_id"], "exam_id")
    course_id = text(entry["course_id"], "exam.course_id") if "course_id" in entry else None
    bundle = _path(base, entry["bundle"], "bundle")
    config = _config(_path(base, entry["scoring_config"], "scoring_config"), snapshots)
    provenance = snapshots.json(bundle / "provenance.json")
    if not isinstance(provenance, dict):
        raise ExamError("Bundle provenance must be an object")
    _version(provenance, "bundle provenance")
    if provenance.get("exam_id") != exam_id or config.raw["exam_id"] != exam_id:
        raise ExamError(f"{exam_id}: exam_id differs between experiment, bundle, and scoring config")
    artifacts = provenance.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ExamError(f"{exam_id}: bundle provenance needs artifacts")
    for name in ("rubric_manifest.json", "Rubrics/rubric.pdf", "task_tags_and_topics.json"):
        snapshots.checked(bundle / name, artifacts.get(name), f"bundle {name}")
    if config.manifest_sha256 != artifacts["rubric_manifest.json"]:
        raise ExamError(f"{exam_id}: scoring manifest differs from tagged bundle manifest")
    snapshots.checked(config.file("rubric"), artifacts["Rubrics/rubric.pdf"], "scoring rubric")
    tag_file = snapshots.json(bundle / "task_tags_and_topics.json")
    _fields(tag_file, {"schema_version", "exam_id", "unit_of_analysis", "tasks"}, set(), "task tags")
    _version(tag_file, "task tags")
    if tag_file["exam_id"] != exam_id or tag_file["unit_of_analysis"] != "exam_subpart":
        raise ExamError(f"{exam_id}: task-tag exam identity or unit differs")
    try:
        summarize_tasks(tag_file["tasks"])
    except (ValueError, TypeError) as exc:
        raise ExamError(f"{exam_id}: invalid task tags: {exc}") from exc
    source_exam = _source(provenance, "exam", required=True)
    source_solution = _source(provenance, "solutions")
    metadata = {
        "exam_id": exam_id, "exam_title": config.raw["exam_title"], "course_id": course_id,
        "bundle_path": str(bundle), "scoring_config_path": str(config.path),
        "rubric_sha256": artifacts["Rubrics/rubric.pdf"],
        "manifest_sha256": config.manifest_sha256,
        "tags_sha256": artifacts["task_tags_and_topics.json"],
        "source_exam_sha256": source_exam["sha256"],
        "source_solutions_sha256": source_solution["sha256"] if source_solution else None,
        "source_verification": {
            "exam": _verify_source(bundle, "exam", source_exam, snapshots),
            "solutions": _verify_source(bundle, "solutions", source_solution, snapshots),
        },
    }
    by_id = {item.label: item for item in config.items}
    seen: set[str] = set()
    tasks = []
    for task in tag_file["tasks"]:
        for key in ("task_id", "problem_id", "title"):
            text(task.get(key), f"task.{key}")
        ids = task.get("criterion_ids")
        if not isinstance(ids, list) or not ids or any(not isinstance(x, str) for x in ids):
            raise ExamError(f"{task['task_id']}: criterion_ids must be a nonempty list of strings")
        for criterion in ids:
            if criterion not in by_id or criterion in seen:
                raise ExamError(f"{task['task_id']}: unknown or duplicate criterion mapping: {criterion}")
            item = by_id[criterion]
            if item.part != task["task_id"] or item.problem != task["problem_id"]:
                raise ExamError(f"{criterion}: task/problem mapping differs from manifest")
            seen.add(criterion)
        if exact_sum(by_id[c].maximum for c in ids) != number(task["max_points"], "task.max_points"):
            raise ExamError(f"{task['task_id']}: criterion maxima differ from task maximum")
        for key, source in (("question_pages", source_exam), ("solution_pages", source_solution or source_exam)):
            pages = task.get(key, [])
            if not isinstance(pages, list) or any(type(p) is not int or p < 1 for p in pages):
                raise ExamError(f"{task['task_id']}: {key} must contain positive integer page numbers")
            if len(set(pages)) != len(pages) or (source and any(p > source["page_count"] for p in pages)):
                raise ExamError(f"{task['task_id']}: duplicate or out-of-bounds {key}")
        tasks.append({**task, **metadata, "tags": {key: task.get("tags", {}).get(key) for key in TAGS},
                      "topics": task.get("topics", []), "question_pages": task.get("question_pages", []),
                      "solution_pages": task.get("solution_pages", [])})
    if seen != by_id.keys():
        raise ExamError(f"{exam_id}: criterion mappings do not cover the complete manifest")
    return metadata, config, tasks


def _sample_metadata(entry: dict, base: Path, known_exams: set[str]) -> dict:
    required = {"sample_id", "exam_id", "solver_model", "result"}
    _fields(entry, required, {"solver_settings", "provenance", "generation_status", "n_tasks_failed",
                              "submission"}, "sample")
    for key in required - {"result"}:
        text(entry[key], f"sample.{key}")
    if entry["exam_id"] not in known_exams:
        raise ExamError(f"Unknown exam_id in sample {entry['sample_id']}: {entry['exam_id']}")
    generation_status = entry.get("generation_status")
    if "generation_status" in entry and generation_status not in ("ok", "partial", "failed"):
        raise ExamError("sample.generation_status must be ok, partial or failed")
    n_tasks_failed = entry.get("n_tasks_failed")
    if "n_tasks_failed" in entry and (type(n_tasks_failed) is not int or n_tasks_failed < 0):
        raise ExamError("sample.n_tasks_failed must be a nonnegative integer")
    settings = entry.get("solver_settings", {})
    if not isinstance(settings, dict):
        raise ExamError("solver_settings must be an object")
    # Also reject nonfinite numeric values accepted as overflow by JSON parsing.
    try:
        canonical_json(settings)
    except ValueError as exc:
        raise ExamError(f"Invalid solver_settings: {exc}") from exc
    result = _path(base, entry["result"], "result")
    provenance = (_path(base, entry["provenance"], "provenance") if "provenance" in entry
                  else result.parent / ".provenance" / result.name)
    grouping = {"solver_model": entry["solver_model"], "solver_settings": settings}
    metadata = {key: entry[key] for key in ("sample_id", "exam_id", "solver_model")} | {
        "solver_settings": settings, "solver_group": object_hash(grouping),
        "generation_status": generation_status, "n_tasks_failed": n_tasks_failed,
        "grader_model": None, "grader_model_source": None, "grading_conditions": None,
        "result_path": str(result), "provenance_path": str(provenance),
    }
    if "submission" in entry:
        metadata["submission_path"] = str(_path(base, entry["submission"], "submission"))
    return metadata


def _scored_tasks(sample: dict, coverage: dict, result: dict, tasks: list[dict]) -> tuple[dict, list[dict]]:
    awarded = {g["rubric_item"]: number(g["awarded_points"], "awarded_points") for g in result["grades"]}
    coverage.update(status="complete", human_review_recommended=result["human_review_recommended"])
    scores = []
    for task in tasks:
        points = exact_sum(awarded[c] for c in task["criterion_ids"])
        maximum = number(task["max_points"], "task.max_points")
        scores.append({**sample, "grader_model": coverage["grader_model"],
                       "grader_model_source": coverage["grader_model_source"],
                       "reported_grader_model": coverage["reported_grader_model"],
                       "grading_conditions": coverage["grading_conditions"],
                       "provenance_status": coverage["provenance_status"],
                       **{key: task[key] for key in ("rubric_sha256", "manifest_sha256", "tags_sha256")},
                       "task_id": task["task_id"], "course_id": task["course_id"],
                       "awarded_points": numeric(points),
                       "max_points": numeric(maximum), "score_fraction": float(points / maximum),
                       "human_review_recommended": result["human_review_recommended"]})
    return coverage, scores


def _score_sample(sample: dict, config: Config, tasks: list[dict], snapshots: _Snapshots, *,
                  allow_missing_provenance: bool = False,
                  grader_settings: dict | None = None) -> tuple[dict, list[dict]]:
    coverage = {**sample, "status": "invalid", "error": "", "result_sha256": None,
                "submission_sha256": None, "prompt_sha256": None, "human_review_recommended": None,
                "reported_grader_model": None, "provenance_status": "not_checked"}
    result_path = Path(sample["result_path"])
    try:
        raw = snapshots.read(result_path)
    except FileNotFoundError:
        coverage.update(status="missing", error=f"Result file is missing: {result_path}")
        return coverage, []
    except OSError as exc:
        coverage["error"] = str(exc)
        return coverage, []
    coverage["result_sha256"] = sha256(raw)
    try:
        result = validate_result(strict_loads(raw.decode("utf-8-sig")), config, ordered=False)
        coverage["provenance_status"] = "invalid"
        try:
            sidecar = snapshots.json(Path(sample["provenance_path"]))
        except FileNotFoundError:
            coverage["provenance_status"] = "missing"
            if not allow_missing_provenance:
                raise
            # Missing history does not invalidate marks, but it cannot be
            # reconstructed from the rubric generator's metadata.
            source = "declared" if grader_settings is not None else "default"
            request = grader_settings if grader_settings is not None else {"deployment": DEFAULT_GRADER_MODEL}
            conditions = {"metadata_source": source, "request": request}
            coverage["grader_model"] = request["deployment"]
            coverage["grader_model_source"] = source
            coverage["grading_settings"] = conditions
            coverage["grading_conditions"] = object_hash(conditions)
            return _scored_tasks(sample, coverage, result, tasks)
        if not isinstance(sidecar, dict):
            raise ExamError("Scoring provenance must be an object")
        _version(sidecar, "scoring provenance")
        if sidecar.get("result_sha256") != coverage["result_sha256"]:
            raise ExamError("Result SHA256 differs from scoring provenance")
        fingerprint = sidecar.get("fingerprint")
        if not isinstance(fingerprint, dict):
            raise ExamError("Scoring provenance needs fingerprint")
        expected = {"exam_id": sample["exam_id"], "config_sha256": config.config_sha256,
                    "manifest_sha256": config.manifest_sha256, "rubric_sha256": tasks[0]["rubric_sha256"]}
        for key, value in expected.items():
            if fingerprint.get(key) != value:
                raise ExamError(f"Scoring provenance {key} differs from supplied inputs")
        coverage["submission_sha256"] = _digest(fingerprint.get("exam_sha256"), "submission SHA256")
        if "submission_path" in sample:
            # Shared datasets move between machines; verify their local answer
            # copy as well as any still-available historical runtime path.
            snapshots.checked(Path(sample["submission_path"]), coverage["submission_sha256"], "dataset submission")
        coverage["prompt_sha256"] = _digest(fingerprint.get("prompt_sha256"), "prompt SHA256")
        request = fingerprint.get("request")
        if not isinstance(request, dict):
            raise ExamError("Scoring provenance needs request settings")
        coverage["grader_model"] = text(request.get("deployment"), "grader deployment")
        response = sidecar.get("response", {})
        if not isinstance(response, dict):
            raise ExamError("Scoring provenance response must be an object when present")
        reported = response.get("reported_model")
        if reported is not None:
            coverage["reported_grader_model"] = text(reported, "reported grader model")
        conditions = {"request": request, "reported_model": reported}
        for key in ("source_code_sha256", "library_versions"):
            value = fingerprint.get(key)
            if not isinstance(value, dict) or not value:
                raise ExamError(f"Scoring provenance needs nonempty {key}")
            for name, version in value.items():
                text(name, key)
                (_digest if key == "source_code_sha256" else text)(version, key)
            conditions[key] = value
        conditions["toolkit_version"] = text(fingerprint.get("toolkit_version"), "toolkit_version")
        coverage["grading_conditions"] = object_hash(conditions)
        coverage["grading_settings"] = conditions
        prompt = config.file("prompt")
        if prompt.exists():
            snapshots.checked(prompt, coverage["prompt_sha256"], "scoring prompt")
        filename = fingerprint.get("exam_filename")
        submission_dir = config.file("exams")
        if "runtime" in fingerprint:
            runtime = _fields(fingerprint["runtime"], {"input_dir", "output_dir", "id_from_filename"},
                              set(), "scoring runtime")
            for key in ("input_dir", "output_dir"):
                directory = Path(text(runtime[key], f"runtime.{key}"))
                if not directory.is_absolute() or ".." in directory.parts:
                    raise ExamError(f"runtime.{key} must be an absolute path without '..'")
            if type(runtime["id_from_filename"]) is not bool:
                raise ExamError("runtime.id_from_filename must be a boolean")
            if filename is None:
                raise ExamError("Scoring runtime needs a submission filename")
            submission_dir = Path(runtime["input_dir"])
        if filename is not None:
            if not isinstance(filename, str) or Path(filename).name != filename or filename in (".", ".."):
                raise ExamError("Invalid submission filename in scoring provenance")
            submission = submission_dir / filename
            if submission.exists():
                snapshots.checked(submission, coverage["submission_sha256"], "scored submission")
        coverage["provenance_status"] = "verified"
        coverage["grader_model_source"] = "recorded"
        return _scored_tasks(sample, coverage, result, tasks)
    except (ExamError, OSError, UnicodeError, ValueError, TypeError) as exc:
        coverage["error"] = str(exc)
        return coverage, []


def _load_definition(experiment: dict, base: Path, snapshots: _Snapshots, config_path: Path | None, *,
                     allow_missing_provenance: bool = False,
                     grader_settings: dict | None = None) -> dict:
    """Shared validation for explicit configurations and dataset manifests."""
    _fields(experiment, {"schema_version", "experiment_id", "exams", "samples"}, set(), "experiment")
    _version(experiment, "experiment")
    experiment_id = text(experiment["experiment_id"], "experiment_id")
    if not isinstance(experiment["exams"], list) or not experiment["exams"]:
        raise ExamError("exams must be a nonempty list")
    if not isinstance(experiment["samples"], list):
        raise ExamError("samples must be a list (empty is allowed for indexing)")
    exams, configs, all_tasks, tasks_by_exam = [], {}, [], {}
    for entry in experiment["exams"]:
        metadata, config, tasks = _load_exam(entry, base, snapshots)
        exam_id = metadata["exam_id"]
        if exam_id in configs:
            raise ExamError(f"Duplicate exam_id: {exam_id}")
        exams.append(metadata)
        configs[exam_id], tasks_by_exam[exam_id] = config, tasks
        all_tasks.extend(tasks)
    samples, seen_ids, seen_paths = [], set(), set()
    for entry in experiment["samples"]:
        sample = _sample_metadata(entry, base, set(configs))
        if sample["sample_id"] in seen_ids:
            raise ExamError(f"Duplicate sample_id: {sample['sample_id']}; IDs must be unique across the experiment")
        if sample["result_path"] in seen_paths:
            raise ExamError(f"Duplicate result path for sample {sample['sample_id']}: {sample['result_path']}")
        seen_ids.add(sample["sample_id"])
        seen_paths.add(sample["result_path"])
        samples.append(sample)
    coverage, task_scores, prompts = [], [], {}
    for sample in samples:
        record, scores = _score_sample(sample, configs[sample["exam_id"]], tasks_by_exam[sample["exam_id"]], snapshots,
                                       allow_missing_provenance=allow_missing_provenance,
                                       grader_settings=grader_settings)
        if record["status"] == "complete":
            group = (record["exam_id"], record["grading_conditions"])
            previous = prompts.setdefault(group, record["prompt_sha256"])
            if previous != record["prompt_sha256"]:
                raise ExamError("Different grading prompts would be compared within one exam and grading condition; "
                                "split prompt variants into separate experiments")
        coverage.append(record)
        task_scores.extend(scores)
    return {"experiment_id": experiment_id, "config_path": str(config_path) if config_path else None, "tasks": all_tasks,
            "task_scores": task_scores, "coverage": coverage, "exams": exams, "samples": samples,
            "inputs": [snapshots.records[key] for key in sorted(snapshots.records)]}


def load_experiment(path: Path) -> dict:
    """Load an experiment configuration; paths resolve relative to its JSON file."""
    path = Path(path).resolve()
    snapshots = _Snapshots()
    try:
        return _load_definition(snapshots.json(path), path.parent, snapshots, path)
    except (OSError, UnicodeError, ValueError, TypeError, KeyError) as exc:
        if isinstance(exc, ExamError):
            raise
        raise ExamError(f"Cannot load experiment {path}: {exc}") from exc


def load_dataset(path: Path, *, rubrics: Path | None = None, grader_settings: dict | None = None,
                 available_exams: bool = False) -> dict:
    """Use the solver's JSONL and portable grading artifacts without a second inventory."""
    path = Path(path).resolve()
    manifest = path / "samples.jsonl"
    rubric_root = Path(rubrics).resolve() if rubrics is not None else path / "rubrics"
    snapshots = _Snapshots()
    try:
        if grader_settings is not None:
            if not isinstance(grader_settings, dict):
                raise ExamError("grader settings must be a JSON object containing deployment")
            text(grader_settings.get("deployment"), "grader settings deployment")
            canonical_json(grader_settings)
        records = []
        for line_number, line in enumerate(snapshots.read(manifest).decode("utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            record = strict_loads(line)
            if not isinstance(record, dict):
                raise ExamError(f"samples.jsonl line {line_number}: expected an object")
            canonical_json(record)
            records.append(record)
        if not records:
            raise ExamError("samples.jsonl contains no samples")

        bundles, by_source = {}, {}
        for provenance_path in sorted(rubric_root.rglob("bundle/provenance.json")):
            provenance = snapshots.json(provenance_path)
            exam_id = text(provenance["exam_id"], "bundle exam_id")
            source_name = text(_source(provenance, "exam", required=True).get("original_filename"),
                               "source exam original_filename")
            if exam_id in bundles:
                raise ExamError(f"Duplicate exported rubric exam_id: {exam_id}")
            bundle = provenance_path.parent
            bundles[exam_id] = {"exam_id": exam_id, "bundle": str(bundle),
                                "scoring_config": str(bundle / "exam_config.json")}
            source_stem = Path(source_name).stem
            by_source.setdefault(source_stem, []).append(exam_id)
            generation = provenance.get("generation", {})
            if (isinstance(generation, dict) and generation.get("exam_has_solutions") is True
                    and source_stem.endswith("_solution")):
                # Native batch generation uses <exam>_solution.pdf as the
                # combined question/reference input, explicitly recorded here.
                by_source.setdefault(source_stem.removesuffix("_solution"), []).append(exam_id)

        identified, samples_by_exam, seen_ids = [], {}, set()
        for record in records:
            sample_id = text(record.get("sample_id"), "dataset sample_id")
            if Path(sample_id).name != sample_id or sample_id in (".", "..") or "\\" in sample_id:
                raise ExamError(f"sample_id must be a filename component: {sample_id}")
            if sample_id in seen_ids:
                raise ExamError(f"Duplicate sample_id: {sample_id}")
            seen_ids.add(sample_id)
            exam_name = text(record.get("exam"), f"{sample_id}: exam")
            exam_pdf = Path(text(record.get("exam_pdf"), f"{sample_id}: exam_pdf"))
            if exam_pdf.stem != exam_name:
                raise ExamError(f"{sample_id}: exam differs from exam_pdf filename")
            identified.append((record, sample_id, exam_name, exam_pdf))
            samples_by_exam.setdefault(exam_name, []).append(sample_id)

        selection = None
        selected_names = set(samples_by_exam)
        if available_exams:
            skipped = []
            for exam_name, sample_ids in sorted(samples_by_exam.items()):
                reason = ("no_rubric" if not by_source.get(exam_name) else
                          "no_scores" if not any((path / "scores" / f"{sid}.json").is_file()
                                                 for sid in sample_ids) else None)
                if reason:
                    selected_names.remove(exam_name)
                    skipped.append({"exam": exam_name, "reason": reason, "samples": len(sample_ids)})
            if not selected_names:
                raise ExamError("No exams have both a rubric bundle and a saved score file")
            skipped_samples = sum(row["samples"] for row in skipped)
            selection = {"mode": "available_exams", "total_exams": len(samples_by_exam),
                         "total_samples": len(records), "selected_exams": sorted(selected_names),
                         "selected_samples": len(records) - skipped_samples,
                         "skipped_exams": skipped, "skipped_samples": skipped_samples}

        samples, selected_exams, missing = [], {}, set()
        for record, sample_id, exam_name, exam_pdf in identified:
            if exam_name not in selected_names:
                continue
            candidates = by_source.get(exam_name, [])
            sidecar_path = path / "scores" / ".provenance" / f"{sample_id}.json"
            recorded_exam = None
            try:
                sidecar = snapshots.json(sidecar_path)
                recorded_exam = sidecar.get("fingerprint", {}).get("exam_id")
            except (OSError, UnicodeError, ValueError, TypeError, AttributeError):
                # Missing/broken grading sidecars are handled as sample coverage
                # errors by the shared loader, not as missing manifest records.
                pass
            if recorded_exam is not None:
                recorded_exam = text(recorded_exam, "scoring provenance exam_id")
                if recorded_exam not in bundles:
                    missing.add(f"{exam_name} (scored with {recorded_exam})")
                    continue
                if recorded_exam not in candidates:
                    raise ExamError(f"{sample_id}: scoring rubric source exam differs from dataset exam {exam_name}")
                exam_id = recorded_exam
            elif len(candidates) == 1:
                exam_id = candidates[0]
            elif not candidates:
                missing.add(exam_name)
                continue
            else:
                raise ExamError(f"{exam_name}: multiple rubric bundles match; a scoring sidecar is needed to identify the version")

            exam = dict(bundles[exam_id])
            course = record.get("course_id")
            if course is None and len(exam_pdf.parts) >= 3 and exam_pdf.parts[-3] == "exams":
                course = exam_pdf.parts[-2]
            if course is not None:
                exam["course_id"] = text(course, "dataset course_id")
            if selected_exams.setdefault(exam_id, exam) != exam:
                raise ExamError(f"{exam_name}: conflicting course metadata")
            model = text(record.get("model"), f"{sample_id}: model")
            settings = record.get("config")
            if not isinstance(settings, dict):
                raise ExamError(f"{sample_id}: config must be an object")
            if "model" in settings and settings["model"] != model:
                raise ExamError(f"{sample_id}: model differs from config.model")
            sample = {"sample_id": sample_id, "exam_id": exam_id, "solver_model": model,
                      "solver_settings": {key: value for key, value in settings.items() if key != "model"},
                      "result": f"scores/{sample_id}.json"}
            for source, target in (("status", "generation_status"), ("n_tasks_failed", "n_tasks_failed")):
                if source in record:
                    sample[target] = record[source]
            if record.get("solution_pdf") is not None:
                submission = _path(path, record["solution_pdf"], "solution_pdf")
                if not submission.is_relative_to(path):
                    raise ExamError(f"{sample_id}: solution_pdf must remain inside the dataset")
                sample["submission"] = str(submission)
            samples.append(sample)
        if missing:
            raise ExamError("Missing rubric bundles for dataset exams: " + ", ".join(sorted(missing))
                            + f". Supply their original bundles under {rubric_root}, or pass --rubrics PATH.")
        definition = {"schema_version": 1, "experiment_id": path.name,
                      "exams": list(selected_exams.values()), "samples": samples}
        loaded = _load_definition(definition, path, snapshots, None, allow_missing_provenance=True,
                                  grader_settings=grader_settings)
        loaded["dataset_path"] = str(path)
        if selection is not None:
            loaded["selection"] = selection
        return loaded
    except (OSError, UnicodeError, ValueError, TypeError, KeyError) as exc:
        if isinstance(exc, ExamError):
            raise
        raise ExamError(f"Cannot load dataset {path}: {exc}") from exc
