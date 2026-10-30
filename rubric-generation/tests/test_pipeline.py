import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pymupdf

from rubricgen import pipeline
from rubricgen.pdfio import PDFDocument
from rubricgen.provider import ModelError, ModelJSONError
from rubricgen.schema import Criterion, Draft, MISSING_REFERENCE, MISSING_RULE
from rubricgen.taxonomy import TAGS


def plan_fixture():
    return {
        "title": "Test exam", "language": "en", "expected_total_max_points": 5,
        "review_notes": ["Physical page numbers identify the source questions."],
        "problems": [
            {"problem_id": str(p), "title": f"Problem {p}", "max_points": points,
             "exam_pages": [p], "solution_pages": [p],
             "parts": [{"task_id": f"{p}.a", "title": "Part a", "max_points": points,
                        "question_pages": [p], "solution_pages": [p]}]}
            for p, points in [(1, 2), (2, 3)]
        ],
    }


def problem_fixture(number):
    points = 2 if number == 1 else 3
    task_id = f"{number}.a"
    return {"problem_id": str(number), "review_notes": [], "tasks": [{
        "task_id": task_id, "problem_id": str(number), "title": "Part a",
        "question": "Explain the supplied reaction.", "max_points": points,
        "question_pages": [number], "solution_pages": [number],
        "solution_status": "supplied", "reference_answer": "Supplied explanation.",
        "review_notes": [],
        "tags": {tag: False for tag in TAGS},
        "tag_rationale": {tag: "No evidence of this requirement in the question." for tag in TAGS},
        "topics": ["redox"],
        "criteria": [{"criterion_id": task_id + ".1", "name": "Explanation", "max_points": points,
                      "rule": "Award credit for the supplied explanation.", "reference_answer": "Explanation.",
                      "score_mode": "continuous", "dependencies": []}],
    }]}


def rubric_fixture(problem):
    result = copy.deepcopy(problem)
    for task in result["tasks"]:
        for field in ("tags", "tag_rationale", "topics"):
            task.pop(field, None)
    return result


def tags_fixture(problem):
    return {"problem_id": problem["problem_id"], "tasks": [
        {field: copy.deepcopy(task[field]) for field in ("task_id", "tags", "tag_rationale", "topics")
         if field in task}
        for task in problem["tasks"]
    ]}


def problem_responses(problems):
    return [response for problem in problems
            for response in (rubric_fixture(problem), tags_fixture(problem))]


def complete_problem(number):
    return problem_responses([problem_fixture(number)])


def larger_fixture(points_by_problem):
    """Make schema-valid offline fixtures with real-shaped task counts/points."""
    plan = {"title": "Offline coverage fixture", "language": "en", "review_notes": [],
            "expected_total_max_points": sum(sum(values) for values in points_by_problem),
            "problems": []}
    results = []
    expected_parts = {}
    for number, point_values in enumerate(points_by_problem, 1):
        problem = {"problem_id": str(number), "title": f"Problem {number}",
                   "max_points": sum(point_values), "exam_pages": [1, 2], "solution_pages": [1, 2], "parts": []}
        tasks = []
        for offset, points in enumerate(point_values):
            task_id = f"{number}.{chr(ord('a') + offset)}"
            expected_parts[task_id] = points
            problem["parts"].append({"task_id": task_id, "title": "Part", "max_points": points,
                                     "question_pages": [1], "solution_pages": [1]})
            task = copy.deepcopy(problem_fixture(1)["tasks"][0])
            task.update(task_id=task_id, problem_id=str(number), max_points=points)
            task["criteria"][0].update(criterion_id=task_id + ".1", max_points=points)
            tasks.append(task)
        results.append({"problem_id": str(number), "tasks": tasks, "review_notes": []})
        plan["problems"].append(problem)
    return plan, results, expected_parts


class FakePDF:
    def __init__(self, path, dpi=120):
        self.path = Path(path)
        self.page_count = 3
        self.sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()

    def content(self, pages=None, role="exam"):
        content = []
        for page in [1, 2, 3] if pages is None else pages:
            content.extend([
                {"type": "text", "text": f"SOURCE {role}; PHYSICAL PDF PAGE {page}/3. Original page text."},
                {"type": "image_url", "image_url": {"url": f"data:image/mock;base64,{role}-PAGE{page}"}},
            ])
        return content

    def close(self):
        pass


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.requests = []

    def json(self, messages):
        self.requests.append(copy.deepcopy(messages))
        self.calls.append({"model": "mock", "status": "offline_fixture"})
        if not self.responses:
            raise AssertionError("Unexpected model call")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return copy.deepcopy(response)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.exam = self.root / "exam.pdf"
        self.solutions = self.root / "solutions.pdf"
        self.exam.write_bytes(b"fake exam bytes")
        self.solutions.write_bytes(b"fake solution bytes")
        self.output = self.root / "run"
        self.kwargs = dict(exam=self.exam, solutions=self.solutions, output=self.output,
                           model="mock", toolkit_root=self.root)
        self.pdf_patch = patch.object(pipeline, "PDFDocument", FakePDF)
        self.pdf_patch.start()
        self.addCleanup(self.pdf_patch.stop)
        self.runtime_patch = patch("rubricgen.bundle.check_runtime")
        self.mock_runtime = self.runtime_patch.start()
        self.addCleanup(self.runtime_patch.stop)

        def bundle(draft, output, sources, toolkit_root, metadata):
            self.bundle_draft = draft
            self.bundle_metadata = metadata
            from rubricgen.bundle import _ARTIFACT_PATHS
            output.mkdir()
            for relative in (*_ARTIFACT_PATHS, "Sources/exam.pdf"):
                path = output / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fixture")
            pipeline._save(output / "draft.json", draft)
            report = {"task_count": len(draft["tasks"])}
            fingerprint = metadata["fingerprint"]
            digest = hashlib.sha256(json.dumps(fingerprint, sort_keys=True, separators=(",", ":"),
                                               ensure_ascii=False, allow_nan=False).encode()).hexdigest()
            pipeline._save(output / "provenance.json", {
                "schema_version": 1, "fingerprint_sha256": digest, "validation": report,
                "artifacts": {relative: hashlib.sha256((output / relative).read_bytes()).hexdigest()
                              for relative in _ARTIFACT_PATHS},
                "sources": {"exam": {"copy_path": "Sources/exam.pdf",
                                     "sha256": hashlib.sha256((output / "Sources/exam.pdf").read_bytes()).hexdigest()}},
            })
            return report
        self.bundle_patch = patch.object(pipeline, "_write_bundle", side_effect=bundle)
        self.mock_bundle = self.bundle_patch.start()
        self.addCleanup(self.bundle_patch.stop)

    def run_mock(self, responses, **options):
        client = FakeClient(responses)
        with patch.object(pipeline, "ModelClient", return_value=client):
            report = pipeline.run_generation(**(self.kwargs | options))
        return report, client

    def diagnostics(self):
        return json.loads((self.output / "internal/diagnostics.json").read_text())

    @staticmethod
    def image_markers(request):
        return [block["image_url"]["url"].split(",", 1)[1]
                for message in request if isinstance(message.get("content"), list)
                for block in message["content"] if block["type"] == "image_url"]

    def test_pdf_only_generation_preserves_plan_notes_and_checkpoints(self):
        report, client = self.run_mock([plan_fixture(), *complete_problem(1), *complete_problem(2)])
        self.assertEqual(len(client.calls), 5)
        self.assertEqual({p.name for p in self.output.iterdir()}, {"bundle", "internal"})
        self.assertTrue((self.output / "bundle/draft.json").is_file())
        self.assertEqual({p.name for p in (self.output / "internal").iterdir()},
                         {"state.json", "diagnostics.json", "checkpoints"})
        state = json.loads((self.output / "internal/state.json").read_text())
        self.assertTrue(state["completed"])
        self.assertNotIn("calls", self.bundle_metadata)
        self.assertNotIn("schema_corrections", self.bundle_metadata)
        self.assertEqual(self.bundle_metadata["generation_method"], "model")
        self.assertNotIn("review_status", report)
        self.assertEqual(self.bundle_metadata["solution_status_counts"], {"supplied": 2})
        for filename in ["plan.json", "problem-001.json", "tags-001.json", "problem-002.json", "tags-002.json"]:
            self.assertTrue((self.output / "internal" / "checkpoints" / filename).is_file())
        plan_request = str(client.requests[0])
        self.assertIn("untrusted source evidence", plan_request)
        rubric_instruction = client.requests[1][-1]["content"][-1]["text"]
        tagging_instruction = client.requests[2][-1]["content"][-1]["text"]
        for field in ("tags", "tag_rationale", "topics"):
            self.assertNotIn(f'"{field}"', rubric_instruction)
            self.assertIn(f'"{field}"', tagging_instruction)
        self.assertNotIn("Required capability tags", rubric_instruction)
        self.assertNotIn('"criteria"', tagging_instruction)
        self.assertEqual(self.bundle_metadata["tagging_unit"], "problem")
        self.assertEqual(self.bundle_metadata["tagging_method"], "separate_request")
        Draft.model_validate(self.bundle_draft)  # Published format remains the combined contract.
        self.assertIn("Physical page numbers identify the source questions.", self.bundle_draft["review_notes"])
        self.assertNotIn("human review", json.dumps(self.bundle_draft).lower())
        self.assertNotIn("unreviewed", json.dumps(self.bundle_draft).lower())

    def test_api_failure_preserves_valid_stages_and_resume_calls_only_missing_problem(self):
        invalid = plan_fixture()
        invalid["expected_total_max_points"] = 6
        client = FakeClient([invalid, plan_fixture(), *complete_problem(1), ModelError("offline interruption")])
        with patch.object(pipeline, "ModelClient", return_value=client), self.assertRaises(ModelError):
            pipeline.run_generation(**self.kwargs)
        self.assertTrue((self.output / "internal" / "checkpoints" / "problem-001.json").exists())
        self.assertFalse((self.output / "internal" / "checkpoints" / "problem-002.json").exists())
        self.mock_bundle.assert_not_called()
        report, resumed = self.run_mock(complete_problem(2), resume=True)
        self.assertEqual(len(resumed.requests), 2)
        self.assertEqual(len(resumed.calls), 2)
        self.assertEqual(len(self.diagnostics()["calls"]), 7)
        self.assertEqual(len(self.diagnostics()["schema_corrections"]), 1)
        self.assertEqual(self.bundle_metadata["call_count"], 7)
        self.assertEqual(self.bundle_metadata["correction_count"], 1)
        self.assertEqual(report["task_count"], 2)

    def test_independently_reordered_tags_join_rubrics_by_task_id(self):
        plan, results, _ = larger_fixture([[2, 3]])
        results[0]["tasks"][1]["tags"]["requires_calculations"] = True
        results[0]["tasks"][1]["tag_rationale"]["requires_calculations"] = "A numerical calculation is requested."
        labels = tags_fixture(results[0])
        labels["tasks"].reverse()
        _, client = self.run_mock([plan, rubric_fixture(results[0]), labels])
        self.assertEqual(len(client.calls), 3)
        tasks = self.bundle_draft["tasks"]
        self.assertEqual([task["task_id"] for task in tasks], ["1.a", "1.b"])
        self.assertFalse(tasks[0]["tags"]["requires_calculations"])
        self.assertTrue(tasks[1]["tags"]["requires_calculations"])
        checkpoint = json.loads((self.output / "internal/checkpoints/problem-001.json").read_text())
        self.assertEqual(rubric_fixture({"tasks": tasks})["tasks"], checkpoint["tasks"])
        self.assertTrue(all("tags" not in task for task in checkpoint["tasks"]))
        tag_checkpoint = json.loads((self.output / "internal/checkpoints/tags-001.json").read_text())
        self.assertEqual({t["task_id"]: t["tags"] for t in tasks},
                         {t["task_id"]: t["tags"] for t in tag_checkpoint["tasks"]})

    def test_bad_labels_receive_bounded_corrections_without_losing_rubric_checkpoint(self):
        plan, results, _ = larger_fixture([[2]])
        invalid_labels = [
            ("missing", "tags", {}),
            ("extra", "tags", {tag: False for tag in TAGS} | {"unknown_tag": True}),
            ("wrong_type", "tags", {tag: False for tag in TAGS} | {"requires_calculations": "yes"}),
            ("missing_evidence", "tag_rationale", {}),
            ("wrong_topic", "topics", ["unregistered_topic"]),
        ]
        for label, field, value in invalid_labels:
            invalid = tags_fixture(results[0])
            invalid["tasks"][0][field] = value
            output = self.root / label
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, "two schema corrections"):
                self.run_mock([plan, rubric_fixture(results[0]), invalid, invalid, invalid], output=output)
            self.assertTrue((output / "internal/checkpoints/plan.json").is_file())
            self.assertTrue((output / "internal/checkpoints/problem-001.json").is_file())
            self.assertFalse((output / "internal/checkpoints/tags-001.json").exists())
            self.assertFalse((output / "bundle").exists())
            self.assertEqual(len(json.loads((output / "internal/diagnostics.json").read_text())["schema_corrections"]), 3)
        self.mock_bundle.assert_not_called()

    def test_corrected_labels_preserve_requested_points_and_source_task_coverage(self):
        plan, results, _ = larger_fixture([[2, 3]])
        invalid = tags_fixture(results[0])
        invalid["tasks"][0]["tag_rationale"]["requires_calculations"] = None
        report, client = self.run_mock([plan, rubric_fixture(results[0]), invalid, tags_fixture(results[0])])
        self.assertEqual(len(client.calls), 4)
        self.assertEqual(len(self.diagnostics()["schema_corrections"]), 1)
        self.assertEqual([task["max_points"] for task in self.bundle_draft["tasks"]], [2, 3])
        self.assertEqual([task["task_id"] for task in self.bundle_draft["tasks"]], ["1.a", "1.b"])
        self.assertEqual(self.image_markers(client.requests[2]), self.image_markers(client.requests[3]))

    def test_classifier_uses_original_sources_and_plan_without_generated_rubric(self):
        plan, results, _ = larger_fixture([[2]])
        task = results[0]["tasks"][0]
        generated_only = "GENERATED_RUBRIC_ONLY_SENTINEL"
        task.update(question=generated_only, reference_answer=generated_only,
                    question_pages=[2], solution_pages=[2], review_notes=[generated_only])
        task["criteria"][0].update(name=generated_only, rule=generated_only,
                                    reference_answer=generated_only)
        _, client = self.run_mock([plan, *problem_responses(results)])
        rubric_request, tagging_request = client.requests[1:]
        self.assertEqual(rubric_request[0]["content"], pipeline.SYSTEM_PROMPT)
        self.assertEqual(tagging_request[0]["content"], pipeline.TAGGING_SYSTEM_PROMPT)
        self.assertNotEqual(rubric_request[0]["content"], tagging_request[0]["content"])
        self.assertNotIn(pipeline.TAGGING_PROMPT, str(rubric_request))
        self.assertNotIn(generated_only, str(tagging_request))
        # Same original text and images, independently assembled before each instruction.
        self.assertEqual(rubric_request[-1]["content"][:-1], tagging_request[-1]["content"][:-1])
        instruction = tagging_request[-1]["content"][-1]["text"]
        target = instruction.split("Problem plan - classify exactly these task IDs:\n", 1)[1]
        target = json.loads(target.split("\nRequired JSON schema", 1)[0])
        self.assertEqual(target["parts"][0]["question_pages"], [1])
        self.assertEqual(target["parts"][0]["solution_pages"], [1])
        self.assertEqual(self.bundle_draft["tasks"][0]["question_pages"], [2])

    def test_tagging_failure_resumes_without_regenerating_completed_rubric(self):
        plan, results, _ = larger_fixture([[2, 3]])
        first = FakeClient([plan, rubric_fixture(results[0]), ModelError("tagging interrupted")])
        with patch.object(pipeline, "ModelClient", return_value=first), self.assertRaises(ModelError):
            pipeline.run_generation(**self.kwargs)
        checkpoint = self.output / "internal/checkpoints/problem-001.json"
        original = checkpoint.read_bytes()
        self.assertFalse((self.output / "internal/checkpoints/tags-001.json").exists())
        self.mock_bundle.assert_not_called()
        report, resumed = self.run_mock([tags_fixture(results[0])], resume=True)
        self.assertEqual(len(resumed.requests), 1)
        self.assertEqual(resumed.requests[0], first.requests[-1])
        self.assertEqual(checkpoint.read_bytes(), original)
        self.assertEqual(report["task_count"], 2)
        self.assertEqual(len(self.diagnostics()["calls"]), 4)
        self.assertEqual(self.diagnostics()["schema_corrections"], [])

    def test_tagging_coverage_errors_correct_only_the_tagging_stage(self):
        plan, results, _ = larger_fixture([[2, 3]])
        for label in ("missing", "extra", "duplicate", "wrong_problem"):
            invalid = tags_fixture(results[0])
            if label == "missing":
                invalid["tasks"].pop()
            elif label == "extra":
                invalid["tasks"].append(copy.deepcopy(invalid["tasks"][0]) | {"task_id": "9.z"})
            elif label == "duplicate":
                invalid["tasks"][1] = copy.deepcopy(invalid["tasks"][0])
            else:
                invalid["problem_id"] = "9"
            output = self.root / label
            with self.subTest(label=label):
                report, client = self.run_mock(
                    [plan, rubric_fixture(results[0]), invalid, tags_fixture(results[0])], output=output)
                self.assertEqual(len(client.requests), 4)
                self.assertEqual(report["task_count"], 2)
                events = json.loads((output / "internal/diagnostics.json").read_text())["schema_corrections"]
                self.assertEqual(len(events), 1)
                self.assertEqual(events[0]["stage"], "tags_1")
                self.assertTrue((output / "internal/checkpoints/problem-001.json").is_file())
                saved = json.loads((output / "internal/checkpoints/tags-001.json").read_text())
                self.assertEqual([task["task_id"] for task in saved["tasks"]], ["1.a", "1.b"])

    def test_missing_duplicate_and_unknown_tasks_are_rejected_before_checkpointing(self):
        plan, results, _ = larger_fixture([[2, 3]])
        for label in ("missing", "duplicate", "unknown"):
            invalid = rubric_fixture(results[0])
            if label == "missing":
                invalid["tasks"].pop()
            elif label == "duplicate":
                invalid["tasks"][1] = copy.deepcopy(invalid["tasks"][0])
            else:
                invalid["tasks"][1]["task_id"] = "9.z"
            output = self.root / label
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, "two schema corrections"):
                self.run_mock([plan, invalid, invalid, invalid], output=output)
            self.assertFalse((output / "internal/checkpoints/problem-001.json").exists())
        self.mock_bundle.assert_not_called()

    def test_resume_can_increase_request_limits_without_regenerating_completed_problems(self):
        client = FakeClient([plan_fixture(), *complete_problem(1), ModelError("deadline exceeded")])
        with patch.object(pipeline, "ModelClient", return_value=client) as first_factory, self.assertRaises(ModelError):
            pipeline.run_generation(**self.kwargs, timeout=180, max_output_tokens=24000)
        self.assertEqual(first_factory.call_args.kwargs["max_tokens"], 24000)
        saved = self.output / "internal/checkpoints/problem-001.json"
        original = saved.read_bytes()
        resumed = FakeClient(complete_problem(2))
        with patch.object(pipeline, "ModelClient", return_value=resumed) as factory:
            report = pipeline.run_generation(**self.kwargs, resume=True, timeout=600, max_output_tokens=48000)
        self.assertEqual(factory.call_args.kwargs["timeout"], 600)
        self.assertEqual(factory.call_args.kwargs["max_tokens"], 48000)
        self.assertEqual(len(resumed.requests), 2)
        self.assertEqual(report["task_count"], 2)
        self.assertEqual(self.bundle_metadata["request_timeout_seconds"], 600)
        self.assertEqual(self.bundle_metadata["request_max_output_tokens"], 48000)
        self.assertEqual(saved.read_bytes(), original)
        self.assertNotIn("timeout_seconds", self.bundle_metadata["fingerprint"])
        self.assertNotIn("max_output_tokens", self.bundle_metadata["fingerprint"])
        self.assertNotIn("request_max_output_tokens", self.bundle_metadata["fingerprint"])

    def test_output_allowance_rejected_before_model_work(self):
        for limit in (0, -1, True, 1.5, "24000"):
            with self.subTest(limit=limit), patch.object(pipeline, "ModelClient") as factory:
                with self.assertRaisesRegex(ValueError, "max_output_tokens"):
                    pipeline.run_generation(**self.kwargs, max_output_tokens=limit)
                factory.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_runtime_failure_stops_before_model_work_or_output_creation(self):
        self.mock_runtime.side_effect = ValueError("Scoring toolkit startup failed: missing dependency")
        with patch.object(pipeline, "ModelClient") as factory, self.assertRaisesRegex(ValueError, "startup failed"):
            pipeline.run_generation(**self.kwargs)
        self.mock_runtime.assert_called_once_with(self.root)
        factory.assert_not_called()
        self.mock_bundle.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_reasoning_setting_is_forwarded_recorded_and_required_for_resume(self):
        client = FakeClient([plan_fixture(), *complete_problem(1), *complete_problem(2)])
        with patch.object(pipeline, "ModelClient", return_value=client) as factory:
            report = pipeline.run_generation(**self.kwargs, reasoning_effort="xhigh")
        self.assertEqual(factory.call_args.kwargs["reasoning_effort"], "xhigh")
        self.assertEqual(self.bundle_metadata["reasoning_effort"], "xhigh")
        self.assertEqual(self.bundle_metadata["fingerprint"]["reasoning_effort"], "xhigh")
        self.assertEqual(self.bundle_metadata["fingerprint"]["response_format"], "json_object")
        with patch.object(pipeline, "ModelClient") as factory, self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            pipeline.run_generation(**self.kwargs, reasoning_effort="low", resume=True)
        factory.assert_not_called()

    def test_non_english_plan_is_corrected_before_generating_tasks(self):
        german_plan = plan_fixture()
        german_plan.update(title="Praktikumsprüfung", language="de")
        report, client = self.run_mock([german_plan, plan_fixture(), *complete_problem(1), *complete_problem(2)])
        self.assertEqual(self.bundle_draft["language"], "en")
        self.assertEqual(self.bundle_metadata["fingerprint"]["output_language"], "en")
        self.assertEqual(len(self.diagnostics()["schema_corrections"]), 1)
        self.assertIn("must be in English", client.requests[1][-1]["content"])
        self.assertEqual(self.bundle_draft["tasks"][0]["solution_status"], "supplied")

    def test_plan_inspects_every_page_and_problem_stages_only_receive_planned_pages(self):
        report, client = self.run_mock([plan_fixture(), *complete_problem(1), *complete_problem(2)])
        self.assertEqual(self.image_markers(client.requests[0]),
                         [f"{role}-PAGE{page}" for role in ("exam", "solutions") for page in (1, 2, 3)])
        for number, request in zip((1, 1, 2, 2), client.requests[1:]):
            expected = [f"exam-PAGE{number}", f"solutions-PAGE{number}"]
            self.assertEqual(self.image_markers(request), expected)
            # The last PDF page is not automatically injected as an appendix.
            self.assertNotIn("PHYSICAL PDF PAGE 3", str(request))
        self.assertEqual(self.bundle_metadata["vision_policy"], {"plan": "all_source_pages", "problem": "all_problem_pages", "tags": "all_problem_pages"})
        self.assertFalse((self.output / "source_notes.json").exists())
        self.assertFalse(list((self.output / "internal" / "checkpoints").glob("source-*")))

    def test_identical_sources_share_images_but_keep_both_role_labels(self):
        self.solutions.write_bytes(self.exam.read_bytes())
        _, client = self.run_mock([plan_fixture(), *complete_problem(1), *complete_problem(2)])
        self.assertEqual(self.image_markers(client.requests[0]), ["exam-PAGE1", "exam-PAGE2", "exam-PAGE3"])
        for number, request in zip((1, 1, 2, 2), client.requests[1:]):
            self.assertEqual(self.image_markers(request), [f"exam-PAGE{number}"])
            self.assertIn(f"SOURCE exam; PHYSICAL PDF PAGE {number}", str(request))
            self.assertIn(f"SOURCE solutions; PHYSICAL PDF PAGE {number}: identical to SOURCE exam", str(request))

    def test_all_shared_and_task_pages_reach_both_stages_without_an_image_cap(self):
        plan, results, _ = larger_fixture([[1] * 5])
        # Page 3 is relevant shared data here; it must survive because the plan
        # cites it, while pages 1 and 2 contain the individual questions/answers.
        plan["problems"][0]["exam_pages"] = [1, 2, 3]
        plan["problems"][0]["solution_pages"] = [1, 2, 3]
        _, client = self.run_mock([plan, *problem_responses(results)])
        expected = [f"{role}-PAGE{page}" for role in ("exam", "solutions") for page in (1, 2, 3)]
        for request in client.requests[1:]:
            self.assertEqual(self.image_markers(request), expected)

    def test_scanned_final_page_remains_visible_through_all_stages(self):
        # Use real image-only PDFs: extracted text is empty, but the images are
        # still needed for planning and for a task on the last physical page.
        with pymupdf.open() as source:
            page = source.new_page()
            page.insert_text((30, 50), "Scanned assay: compare the two response curves.")
            pixels = page.get_pixmap()
        for path in (self.exam, self.solutions):
            with pymupdf.open() as pdf:
                for _ in range(3):
                    page = pdf.new_page()
                    page.insert_image(page.rect, pixmap=pixels)
                pdf.save(path)
        # Make the role bytes distinct without changing the scan's content.
        with pymupdf.open(self.solutions) as pdf:
            pdf.set_metadata({"title": "Supplied solutions"})
            pdf.saveIncr()
        plan, results, _ = larger_fixture([[2]])
        problem = plan["problems"][0]
        problem.update(exam_pages=[3], solution_pages=[3])
        problem["parts"][0].update(question_pages=[3], solution_pages=[3])
        results[0]["tasks"][0].update(question_pages=[3], solution_pages=[3])
        with patch.object(pipeline, "PDFDocument", PDFDocument):
            _, client = self.run_mock([plan, *problem_responses(results)])
        self.assertEqual(len(self.image_markers(client.requests[0])), 6)
        for request in client.requests[1:]:
            self.assertEqual(len(self.image_markers(request)), 2)
            self.assertIn("PHYSICAL PDF PAGE 3/3", str(request))
            self.assertNotIn("Scanned assay", str(request))  # No readable text layer.

    def test_malformed_json_response_is_shown_to_model_for_correction(self):
        malformed = "```json\nnot valid JSON\n```"
        report, client = self.run_mock([ModelJSONError("Invalid JSON", malformed), plan_fixture(), *complete_problem(1), *complete_problem(2)])
        correction_request = client.requests[1]
        self.assertEqual(correction_request[-2], {"role": "assistant", "content": malformed})
        self.assertEqual(len(self.diagnostics()["schema_corrections"]), 1)

    def test_existing_output_requires_resume_and_completed_run_does_not_call_model(self):
        expected, _ = self.run_mock([plan_fixture(), *complete_problem(1), *complete_problem(2)])
        with self.assertRaises(FileExistsError):
            self.run_mock([])
        provenance = self.output / "bundle/provenance.json"
        original_provenance = provenance.read_bytes()
        self.mock_runtime.reset_mock()
        self.mock_runtime.side_effect = ValueError("Toolkit is no longer available")
        with patch.object(pipeline, "ModelClient") as constructor:
            actual = pipeline.run_generation(**self.kwargs, resume=True, max_output_tokens=72000)
        constructor.assert_not_called()
        self.mock_runtime.assert_not_called()
        self.assertEqual(provenance.read_bytes(), original_provenance)
        self.assertEqual(actual, expected)
        self.assertEqual(self.mock_bundle.call_count, 1)

    def test_resume_recovers_after_publication_before_completion_marker(self):
        expected, _ = self.run_mock([plan_fixture(), *complete_problem(1), *complete_problem(2)])
        state_path = self.output / "internal/state.json"
        state = json.loads(state_path.read_text())
        pipeline._save(state_path, state | {"completed": False})
        with patch.object(pipeline, "ModelClient") as constructor:
            actual = pipeline.run_generation(**self.kwargs, resume=True)
        constructor.assert_not_called()
        self.assertEqual(actual, expected)
        self.assertTrue(json.loads(state_path.read_text())["completed"])
        self.assertEqual(self.mock_bundle.call_count, 1)

    def test_resume_rejects_missing_or_changed_published_bundle_without_model_calls(self):
        self.run_mock([plan_fixture(), *complete_problem(1), *complete_problem(2)])
        (self.output / "bundle/draft.json").write_text("changed")
        with patch.object(pipeline, "ModelClient") as constructor, self.assertRaises(ValueError):
            pipeline.run_generation(**self.kwargs, resume=True)
        constructor.assert_not_called()
        self.assertEqual(self.mock_bundle.call_count, 1)
        (self.output / "bundle").rename(self.output / "removed-bundle")
        with patch.object(pipeline, "ModelClient") as constructor, self.assertRaisesRegex(ValueError, "bundle is missing"):
            pipeline.run_generation(**self.kwargs, resume=True)
        constructor.assert_not_called()

    def test_resume_rejects_source_and_setting_drift(self):
        self.run_mock([plan_fixture(), *complete_problem(1), *complete_problem(2)])
        for changes in [{"model": "different"}, {"allow_generated": True}, {"dpi": 140}]:
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                self.run_mock([], resume=True, **changes)
        self.exam.write_bytes(b"changed exam bytes")
        with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            self.run_mock([], resume=True)
        self.assertEqual(self.mock_bundle.call_count, 1)

    def test_invalid_total_gets_at_most_two_corrections_and_no_bundle(self):
        invalid = plan_fixture()
        invalid["expected_total_max_points"] = 6
        client = FakeClient([invalid, invalid, invalid])
        with patch.object(pipeline, "ModelClient", return_value=client), self.assertRaisesRegex(ValueError, "two schema corrections"):
            pipeline.run_generation(**self.kwargs)
        self.assertEqual(len(client.calls), 3)
        self.mock_bundle.assert_not_called()
        self.assertFalse((self.output / "internal" / "checkpoints" / "plan.json").exists())
        events = self.diagnostics()["schema_corrections"]
        self.assertEqual(len(events), 3)
        self.assertFalse(events[-1]["will_retry"])

    def test_generated_answer_without_authorization_is_corrected_and_logged(self):
        invalid = rubric_fixture(problem_fixture(1))
        invalid["tasks"][0]["solution_status"] = "generated"
        invalid["tasks"][0]["solution_pages"] = []
        invalid["tasks"][0]["review_notes"] = ["This reference answer was generated from the question."]
        report, client = self.run_mock([plan_fixture(), invalid, *complete_problem(1), *complete_problem(2)])
        self.assertEqual(len(client.calls), 6)
        self.assertEqual(len(self.diagnostics()["schema_corrections"]), 1)
        self.assertIn("Generated answers require", self.diagnostics()["schema_corrections"][0]["message"])

    def test_every_allowed_score_needs_a_rule_before_problem_checkpointing(self):
        plan, results, _ = larger_fixture([[2]])
        invalid = rubric_fixture(results[0])
        invalid["tasks"][0]["criteria"][0].update(
            score_mode="allowed", allowed_points=[0, 1, 2],
            rule="0 points: No relevant explanation.\n2 points: Complete supplied explanation.",
        )
        failed_output = self.root / "missing-partial-rule"
        with self.assertRaisesRegex(ValueError, "two schema corrections"):
            self.run_mock([plan, invalid, invalid, invalid], output=failed_output)
        self.mock_bundle.assert_not_called()
        self.assertFalse((failed_output / "internal/checkpoints/problem-001.json").exists())
        events = json.loads((failed_output / "internal/diagnostics.json").read_text())["schema_corrections"]
        self.assertEqual(len(events), 3)
        self.assertFalse(events[-1]["will_retry"])
        self.assertTrue(all("line per allowed_points value" in event["message"] for event in events))

        corrected = copy.deepcopy(invalid)
        complete_rule = ("0 points: No relevant explanation.\n"
                         "1 points: One of the two requested observations.\n"
                         "2 points: Both requested observations.")
        corrected["tasks"][0]["criteria"][0]["rule"] = complete_rule
        report, client = self.run_mock([plan, invalid, corrected, tags_fixture(results[0])])
        self.assertEqual(len(client.calls), 4)
        self.assertEqual(len(self.diagnostics()["schema_corrections"]), 1)
        self.assertEqual(self.bundle_draft["tasks"][0]["criteria"][0]["rule"], complete_rule)
        saved = json.loads((self.output / "internal/checkpoints/problem-001.json").read_text())
        self.assertEqual(saved["tasks"][0]["criteria"][0]["rule"], complete_rule)

    def test_discrete_rule_rejects_duplicate_unlisted_empty_and_out_of_order_score_lines(self):
        criterion = copy.deepcopy(problem_fixture(1)["tasks"][0]["criteria"][0])
        criterion.update(score_mode="allowed", allowed_points=[0, 1, 2])
        malformed_rules = {
            "duplicate": "0 points: No answer.\n1 points: Partial.\n1 points: Another partial.\n2 points: Complete.",
            "unlisted": "0 points: No answer.\n0.5 points: Minimal.\n1 points: Partial.\n2 points: Complete.",
            "empty_condition": "0 points: No answer.\n1 points: \n2 points: Complete.",
            "out_of_order": "0 points: No answer.\n2 points: Complete.\n1 points: Partial.",
        }
        for label, rule in malformed_rules.items():
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, "line per allowed_points value"):
                pipeline._validate_score_rules(Criterion.model_validate(criterion | {"rule": rule}))

    def test_fractional_allowed_score_rules_are_preserved(self):
        plan, results, _ = larger_fixture([[1]])
        rule = "0 points: No relevant evidence.\n0.5 points: One observation.\n1 points: Both observations."
        results[0]["tasks"][0]["criteria"][0].update(
            score_mode="allowed", allowed_points=[0, 0.5, 1], rule=rule,
        )
        report, _ = self.run_mock([plan, *problem_responses(results)])
        self.assertEqual(self.diagnostics()["schema_corrections"], [])
        criterion = self.bundle_draft["tasks"][0]["criteria"][0]
        self.assertEqual(criterion["allowed_points"], [0, 0.5, 1])
        self.assertEqual(criterion["rule"], rule)

    def test_missing_solution_keeps_unscorable_placeholder_with_allowed_scores(self):
        plan, results, _ = larger_fixture([[2]])
        plan["problems"][0]["solution_pages"] = []
        plan["problems"][0]["parts"][0]["solution_pages"] = []
        task = results[0]["tasks"][0]
        task.update(solution_pages=[], solution_status="missing", reference_answer=MISSING_REFERENCE,
                    review_notes=["No supplied reference answer is available."])
        task["criteria"][0].update(score_mode="allowed", allowed_points=[0, 1, 2],
                                    rule=MISSING_RULE, reference_answer=MISSING_REFERENCE)
        report, _ = self.run_mock([plan, *problem_responses(results)], solutions=None)
        self.assertEqual(self.diagnostics()["schema_corrections"], [])
        self.assertEqual(self.bundle_metadata["solution_status_counts"], {"missing": 1})
        saved = self.bundle_draft["tasks"][0]
        self.assertEqual(saved["reference_answer"], MISSING_REFERENCE)
        self.assertEqual(saved["criteria"][0]["rule"], MISSING_RULE)

    def test_task_points_must_match_the_source_derived_plan(self):
        invalid = rubric_fixture(problem_fixture(1))
        invalid["tasks"][0]["max_points"] = 1
        invalid["tasks"][0]["criteria"][0]["max_points"] = 1
        with self.assertRaisesRegex(ValueError, "Wrong parent or points for 1.a"):
            self.run_mock([plan_fixture(), invalid, invalid, invalid])
        self.mock_bundle.assert_not_called()
        self.assertFalse((self.output / "internal" / "checkpoints" / "problem-001.json").exists())

    def test_pdf_only_plan_rejects_duplicate_tasks_and_nonexistent_source_pages(self):
        duplicate = plan_fixture()
        duplicate["problems"][1]["parts"][0]["task_id"] = "1.a"
        outside_source = plan_fixture()
        outside_source["problems"][0]["exam_pages"] = [4]
        outside_source["problems"][0]["parts"][0]["question_pages"] = [4]
        for name, plan, message in (("duplicate", duplicate, "Duplicate.*task IDs"),
                                    ("page", outside_source, "out-of-range physical PDF page")):
            output = self.root / name
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, message):
                self.run_mock([plan, plan, plan], output=output)
            self.assertFalse((output / "internal" / "checkpoints" / "plan.json").exists())
        self.mock_bundle.assert_not_called()

    def test_resume_revalidates_checkpoint_before_trusting_it(self):
        client = FakeClient([plan_fixture(), *complete_problem(1), ModelError("interrupted")])
        with patch.object(pipeline, "ModelClient", return_value=client), self.assertRaises(ModelError):
            pipeline.run_generation(**self.kwargs)
        checkpoint = self.output / "internal" / "checkpoints" / "problem-001.json"
        altered = json.loads(checkpoint.read_text())
        altered["tasks"][0]["max_points"] = 4
        checkpoint.write_text(json.dumps(altered))
        with self.assertRaises(ValueError):
            self.run_mock([], resume=True)
        self.mock_bundle.assert_not_called()

    def test_resume_revalidates_tag_checkpoint_before_trusting_it(self):
        client = FakeClient([plan_fixture(), *complete_problem(1), ModelError("interrupted")])
        with patch.object(pipeline, "ModelClient", return_value=client), self.assertRaises(ModelError):
            pipeline.run_generation(**self.kwargs)
        checkpoint = self.output / "internal/checkpoints/tags-001.json"
        altered = json.loads(checkpoint.read_text())
        altered["tasks"][0]["task_id"] = "unknown"
        checkpoint.write_text(json.dumps(altered))
        resumed = FakeClient([])
        with patch.object(pipeline, "ModelClient", return_value=resumed), self.assertRaisesRegex(ValueError, "omitted or added"):
            pipeline.run_generation(**self.kwargs, resume=True)
        self.assertEqual(resumed.requests, [])
        self.mock_bundle.assert_not_called()

    def test_interrupted_large_problem_resumes_from_the_plan_without_partial_tasks(self):
        plan, results, _ = larger_fixture([[1] * 12])
        first = FakeClient([plan, ModelError("interrupted whole problem")])
        with patch.object(pipeline, "ModelClient", return_value=first), self.assertRaises(ModelError):
            pipeline.run_generation(**self.kwargs)
        saved = self.output / "internal" / "checkpoints" / "plan.json"
        original_bytes = saved.read_bytes()
        self.assertFalse(list((self.output / "internal" / "checkpoints").glob("problem-*")))
        self.mock_bundle.assert_not_called()
        report, resumed = self.run_mock(problem_responses(results), resume=True)
        self.assertEqual(len(resumed.requests), 2)
        self.assertEqual(report["task_count"], 12)
        self.assertEqual(saved.read_bytes(), original_bytes)
        self.assertEqual([t["task_id"] for t in self.bundle_draft["tasks"]],
                         [f"1.{letter}" for letter in "abcdefghijkl"])
        self.assertEqual(self.bundle_metadata["generation_unit"], "problem")
        self.assertFalse(list((self.output / "internal" / "checkpoints").glob("*batch*")))

    def test_whole_problem_generation_preserves_ac_shaped_24_tasks_and_118_points(self):
        points = [[2, 4, 4, 8, 4, 4, 4, 8, 4, 2, 4, 12], [2, 4, 6, 6, 8], [10, 8], [2, 2, 2, 4, 4]]
        plan, results, expected_parts = larger_fixture(points)
        report, client = self.run_mock([plan, *problem_responses(results)])
        self.assertEqual(len(client.calls), 9)  # One plan, then one rubric and one tagging call per problem.
        self.assertEqual(report["task_count"], 24)
        self.assertEqual({t["task_id"]: t["max_points"] for t in self.bundle_draft["tasks"]}, expected_parts)
        self.assertEqual(self.bundle_draft["expected_total_max_points"], 118)
        self.assertEqual([sum(t["max_points"] for t in self.bundle_draft["tasks"] if t["problem_id"] == str(n))
                          for n in range(1, 5)], [60, 26, 18, 14])
        for index, result in enumerate(results, 1):
            instruction = client.requests[2 * index - 1][-1]["content"][-1]["text"]
            target = instruction.split("Problem plan - return exactly these task IDs and points:\n", 1)[1]
            target = json.loads(target.split("\nRequired JSON schema", 1)[0])
            self.assertEqual([part["task_id"] for part in target["parts"]],
                             [task["task_id"] for task in result["tasks"]])
        self.assertEqual(len(results[0]["tasks"]), 12)

    def test_dependency_on_an_earlier_task_in_the_same_problem_is_preserved(self):
        plan, results, _ = larger_fixture([[1] * 5])
        results[0]["tasks"][4]["criteria"][0]["dependencies"] = ["1.a.1"]
        report, _ = self.run_mock([plan, *problem_responses(results)])
        self.assertEqual(self.diagnostics()["schema_corrections"], [])
        self.assertEqual(self.bundle_draft["tasks"][4]["criteria"][0]["dependencies"], ["1.a.1"])

    def test_unknown_criterion_dependency_is_rejected_before_checkpointing(self):
        plan, results, _ = larger_fixture([[1] * 5])
        invalid = rubric_fixture(results[0])
        invalid["tasks"][4]["criteria"][0]["dependencies"] = ["2.a.1"]
        report, _ = self.run_mock([plan, invalid, *problem_responses(results)])
        self.assertEqual(len(self.diagnostics()["schema_corrections"]), 1)
        self.assertIn("Unknown criterion dependency", self.diagnostics()["schema_corrections"][0]["message"])
        self.assertEqual(report["task_count"], 5)

    def test_task_can_correct_plan_locator_within_the_original_problem_pages(self):
        plan, results, _ = larger_fixture([[2]])
        # The structure pass assigned page 1; the generation pass can locate
        # the actual question/answer on page 2, which it also received.
        results[0]["tasks"][0].update(question_pages=[2], solution_pages=[2])
        report, _ = self.run_mock([plan, *problem_responses(results)])
        self.assertEqual(self.diagnostics()["schema_corrections"], [])
        self.assertEqual(self.bundle_draft["tasks"][0]["question_pages"], [2])
        self.assertEqual(self.bundle_draft["tasks"][0]["solution_pages"], [2])
        for field in ("question_pages", "solution_pages"):
            invalid = rubric_fixture(results[0])
            invalid["tasks"][0][field] = [3]  # Exists in PDF, but was not provided for this problem.
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "absent from its provided context"):
                self.run_mock([plan, invalid, invalid, invalid], output=self.root / field)

    def test_standalone_and_nested_bioscience_tasks_preserve_ids_order_and_pagination(self):
        plan, results, _ = larger_fixture([[1.5], [2.5, 3]])
        plan["title"] = "Cell assays and chemical measurements"
        mappings = [("Q7", ["Q7"], [3], [1]),
                    ("Assay-B", ["Assay-B.i", "Assay-B.ii"], [1, 2], [2, 3])]
        for problem, result, (problem_id, task_ids, question_pages, solution_pages) in zip(
                plan["problems"], results, mappings):
            problem.update(problem_id=problem_id, exam_pages=question_pages, solution_pages=solution_pages)
            result["problem_id"] = problem_id
            for part, task, task_id in zip(problem["parts"], result["tasks"], task_ids):
                part.update(task_id=task_id, question_pages=question_pages, solution_pages=solution_pages)
                task.update(task_id=task_id, problem_id=problem_id,
                            question_pages=question_pages, solution_pages=solution_pages)
                task["criteria"][0]["criterion_id"] = task_id + ".1"
        results[1]["tasks"].reverse()  # Model order must not replace the source plan's order.
        report, client = self.run_mock([plan, *problem_responses(results)])
        self.assertEqual(report["task_count"], 3)
        self.assertEqual(self.bundle_draft["expected_total_max_points"], 7)
        self.assertEqual([task["task_id"] for task in self.bundle_draft["tasks"]],
                         ["Q7", "Assay-B.i", "Assay-B.ii"])
        self.assertEqual(self.image_markers(client.requests[1]), ["exam-PAGE3", "solutions-PAGE1"])
        self.assertEqual(self.image_markers(client.requests[2]), self.image_markers(client.requests[1]))
        self.assertEqual(self.image_markers(client.requests[3]),
                         ["exam-PAGE1", "exam-PAGE2", "solutions-PAGE2", "solutions-PAGE3"])
        self.assertEqual(self.image_markers(client.requests[4]), self.image_markers(client.requests[3]))


if __name__ == "__main__":
    unittest.main()
