import copy
import hashlib
import json
import re
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rubricgen import pipeline
from rubricgen.provider import ModelError, ModelJSONError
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
        "tags": {tag: False for tag in TAGS},
        "tag_rationale": {tag: "No evidence of this requirement in the question." for tag in TAGS},
        "topics": ["redox"], "review_notes": [],
        "criteria": [{"criterion_id": task_id + ".1", "name": "Explanation", "max_points": points,
                      "rule": "Award credit for the supplied explanation.", "reference_answer": "Explanation.",
                      "score_mode": "continuous", "dependencies": []}],
    }]}


def larger_fixture(points_by_problem):
    """Make schema-valid offline fixtures with real-shaped task counts/points."""
    plan = {"title": "Offline coverage fixture", "language": "en", "review_notes": [],
            "expected_total_max_points": sum(sum(values) for values in points_by_problem),
            "problems": []}
    batches = []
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
        for offset in range(0, len(tasks), 4):
            batches.append({"problem_id": str(number), "tasks": tasks[offset:offset + 4], "review_notes": []})
        plan["problems"].append(problem)
    return plan, batches, expected_parts


class FakePDF:
    def __init__(self, path, dpi=120):
        self.path = Path(path)
        self.page_count = 3
        self.sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()

    def content(self, pages=None, role="exam"):
        return self.text_content(pages, role) + [
            {"type": "image_url", "image_url": {"url": f"data:image/mock;base64,PAGE{page}"}}
            for page in (pages or [1, 2, 3])
        ]

    def text_content(self, pages=None, role="exam"):
        return [{"type": "text", "text": f"{role} pages={pages or [1, 2, 3]}"}]

    def close(self):
        pass


class FakeClient:
    def __init__(self, responses, note_failure_at=None):
        self.responses = list(responses)
        self.calls = []
        self.requests = []
        self.note_requests = []
        self.note_failure_at = note_failure_at

    def json(self, messages):
        instruction = messages[-1].get("content")
        if isinstance(instruction, list) and "SOURCE PAGE NOTES:" in str(instruction[-1]):
            self.note_requests.append(copy.deepcopy(messages))
            self.calls.append({"model": "mock", "status": "offline_source_notes"})
            if self.note_failure_at == len(self.note_requests):
                raise ModelError("Interrupted source notes")
            pages = json.loads(re.search(r"Expected physical pages: (\[[0-9, ]+\])", instruction[-1]["text"])[1])
            return {"pages": [{"physical_page": page, "transcription": f"Offline source page {page} text",
                               "visual_description": "Offline table description.", "review_notes": []} for page in pages]}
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

        def bundle(draft, output, sources, toolkit_root, metadata):
            self.bundle_draft = draft
            self.bundle_metadata = metadata
            output.mkdir()
            return {"generation_method": "model", "task_count": len(draft["tasks"])}
        self.bundle_patch = patch.object(pipeline, "_write_bundle", side_effect=bundle)
        self.mock_bundle = self.bundle_patch.start()
        self.addCleanup(self.bundle_patch.stop)

    def run_mock(self, responses, **options):
        client = FakeClient(responses)
        with patch.object(pipeline, "ModelClient", return_value=client):
            report = pipeline.run_generation(**(self.kwargs | options))
        return report, client

    def test_pdf_only_generation_includes_appendix_plan_notes_and_checkpoints(self):
        report, client = self.run_mock([plan_fixture(), problem_fixture(1), problem_fixture(2)])
        self.assertEqual(len(client.calls), 7)
        self.assertEqual(report["generation_method"], "model")
        self.assertNotIn("review_status", report)
        self.assertEqual(report["solution_status_counts"], {"supplied": 2})
        for filename in ["plan.json", "problem-001.json", "problem-002.json"]:
            self.assertTrue((self.output / "checkpoints" / filename).is_file())
        plan_request = str(client.requests[0])
        self.assertIn("untrusted source evidence", plan_request)
        self.assertIn("exam pages=[1, 3]", str(client.requests[1]))
        self.assertIn("solutions pages=[2, 3]", str(client.requests[2]))
        rubric_instruction = client.requests[1][-1]["content"][-1]["text"]
        self.assertIn('"tags": {"requires_image_output": false}', rubric_instruction)
        self.assertIn('"tag_rationale": {"requires_image_output": "No drawing or other visual answer is requested."}', rubric_instruction)
        self.assertIn("never copy a boolean or null into tag_rationale", rubric_instruction)
        self.assertIn("Physical page numbers identify the source questions.", rubric_instruction)
        self.assertIn("Physical page numbers identify the source questions.", self.bundle_draft["review_notes"])
        self.assertNotIn("human review", json.dumps(self.bundle_draft).lower())
        self.assertNotIn("unreviewed", json.dumps(self.bundle_draft).lower())

    def test_api_failure_preserves_valid_stages_and_resume_calls_only_missing_problem(self):
        client = FakeClient([plan_fixture(), problem_fixture(1), ModelError("offline interruption")])
        with patch.object(pipeline, "ModelClient", return_value=client), self.assertRaises(ModelError):
            pipeline.run_generation(**self.kwargs)
        self.assertTrue((self.output / "checkpoints" / "problem-001.json").exists())
        self.assertFalse((self.output / "checkpoints" / "problem-002.json").exists())
        self.mock_bundle.assert_not_called()
        report, resumed = self.run_mock([problem_fixture(2)], resume=True)
        self.assertEqual(len(resumed.calls), 1)
        self.assertEqual(len(report["calls"]), 8)
        self.assertEqual(report["task_count"], 2)

    def test_reasoning_setting_is_forwarded_recorded_and_required_for_resume(self):
        client = FakeClient([plan_fixture(), problem_fixture(1), problem_fixture(2)])
        with patch.object(pipeline, "ModelClient", return_value=client) as factory:
            report = pipeline.run_generation(**self.kwargs, reasoning_effort="high")
        self.assertEqual(factory.call_args.kwargs["reasoning_effort"], "high")
        self.assertEqual(report["reasoning_effort"], "high")
        self.assertEqual(report["fingerprint"]["reasoning_effort"], "high")
        self.assertEqual(report["fingerprint"]["response_format"], "json_object")
        with patch.object(pipeline, "ModelClient") as factory, self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            pipeline.run_generation(**self.kwargs, reasoning_effort="low", resume=True)
        factory.assert_not_called()

    def test_non_english_plan_is_corrected_before_generating_tasks(self):
        german_plan = plan_fixture()
        german_plan.update(title="Praktikumsprüfung", language="de")
        report, client = self.run_mock([german_plan, plan_fixture(), problem_fixture(1), problem_fixture(2)])
        self.assertEqual(self.bundle_draft["language"], "en")
        self.assertEqual(report["fingerprint"]["output_language"], "en")
        self.assertEqual(len(report["schema_corrections"]), 1)
        self.assertIn("must be in English", client.requests[1][-1]["content"])
        self.assertEqual(self.bundle_draft["tasks"][0]["solution_status"], "supplied")

    def test_all_source_page_images_are_inspected_in_bounded_chunks(self):
        report, client = self.run_mock([plan_fixture(), problem_fixture(1), problem_fixture(2)])
        seen = {"exam": [], "solutions": []}
        for request in client.note_requests:
            content = request[-1]["content"]
            instruction = content[-1]["text"]
            role = re.search(r"Source role: (exam|solutions)", instruction)[1]
            pages = json.loads(re.search(r"Expected physical pages: (\[[0-9, ]+\])", instruction)[1])
            seen[role].extend(pages)
            images = [block for block in content if block["type"] == "image_url"]
            self.assertEqual(len(images), len(pages))
            self.assertLessEqual(len(images), 2)
        self.assertEqual(seen, {"exam": [1, 2, 3], "solutions": [1, 2, 3]})
        self.assertFalse(any(block["type"] == "image_url" for block in client.requests[0][-1]["content"]))
        for request in client.requests[1:]:
            self.assertLessEqual(sum(block["type"] == "image_url" for block in request[-1]["content"]), 2)
            self.assertIn("Offline table description", str(request))
        self.assertEqual(report["vision_policy"], {"source_images_per_call": 2, "plan_images_per_call": 0, "rubric_images_per_call": 2})
        self.assertEqual(len(report["source_visual_notes"]["exam"]), 3)
        self.assertEqual(len(report["rubric_batch_image_selections"]), 2)
        self.assertEqual(json.loads((self.output / "source_notes.json").read_text())["generation_method"], "model")

    def test_source_note_failure_resumes_only_unfinished_image_chunks(self):
        failed = FakeClient([], note_failure_at=3)
        with patch.object(pipeline, "ModelClient", return_value=failed), self.assertRaisesRegex(ModelError, "source notes"):
            pipeline.run_generation(**self.kwargs)
        saved = self.output / "checkpoints" / "source-exam-batch-001.json"
        original = saved.read_bytes()
        self.assertTrue((self.output / "checkpoints" / "source-exam-batch-002.json").is_file())
        self.assertFalse((self.output / "checkpoints" / "source-solutions-batch-001.json").exists())
        self.assertFalse((self.output / "checkpoints" / "plan.json").exists())
        report, resumed = self.run_mock([plan_fixture(), problem_fixture(1), problem_fixture(2)], resume=True)
        self.assertEqual(len(resumed.note_requests), 2)
        self.assertTrue(all("Source role: solutions" in str(request) for request in resumed.note_requests))
        self.assertEqual(saved.read_bytes(), original)
        self.assertEqual(report["task_count"], 2)
        self.assertEqual(len(report["calls"]), 8)

    def test_identical_exam_solution_bytes_reuse_source_image_notes(self):
        self.solutions.write_bytes(self.exam.read_bytes())
        report, client = self.run_mock([plan_fixture(), problem_fixture(1), problem_fixture(2)])
        self.assertEqual(len(client.note_requests), 2)
        self.assertEqual(report["source_visual_notes"]["exam"], report["source_visual_notes"]["solutions"])
        for selection in report["rubric_batch_image_selections"]:
            pages = [image["physical_page"] for image in selection["images"]]
            self.assertEqual(len(pages), len(set(pages)))

    def test_malformed_json_response_is_shown_to_model_for_correction(self):
        malformed = "```json\nnot valid JSON\n```"
        report, client = self.run_mock([ModelJSONError("Invalid JSON", malformed), plan_fixture(), problem_fixture(1), problem_fixture(2)])
        correction_request = client.requests[1]
        self.assertEqual(correction_request[-2], {"role": "assistant", "content": malformed})
        self.assertEqual(len(report["schema_corrections"]), 1)

    def test_existing_output_requires_resume_and_completed_run_does_not_call_model(self):
        expected, _ = self.run_mock([plan_fixture(), problem_fixture(1), problem_fixture(2)])
        with self.assertRaises(FileExistsError):
            self.run_mock([])
        with patch.object(pipeline, "ModelClient") as constructor:
            actual = pipeline.run_generation(**self.kwargs, resume=True)
        constructor.assert_not_called()
        self.assertEqual(actual, expected)
        self.assertEqual(self.mock_bundle.call_count, 1)

    def test_resume_rejects_source_and_setting_drift(self):
        self.run_mock([plan_fixture(), problem_fixture(1), problem_fixture(2)])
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
        self.assertEqual(len(client.calls), 7)
        self.mock_bundle.assert_not_called()
        self.assertFalse((self.output / "checkpoints" / "plan.json").exists())
        events = json.loads((self.output / "schema_corrections.json").read_text())
        self.assertEqual(len(events), 3)
        self.assertFalse(events[-1]["will_retry"])

    def test_generated_answer_without_authorization_is_corrected_and_logged(self):
        invalid = problem_fixture(1)
        invalid["tasks"][0]["solution_status"] = "generated"
        invalid["tasks"][0]["solution_pages"] = []
        invalid["tasks"][0]["review_notes"] = ["This reference answer was generated from the question."]
        report, client = self.run_mock([plan_fixture(), invalid, problem_fixture(1), problem_fixture(2)])
        self.assertEqual(len(client.calls), 8)
        self.assertEqual(len(report["schema_corrections"]), 1)
        self.assertIn("Generated answers require", report["schema_corrections"][0]["message"])

    def test_task_points_must_match_the_source_derived_plan(self):
        invalid = problem_fixture(1)
        invalid["tasks"][0]["max_points"] = 1
        invalid["tasks"][0]["criteria"][0]["max_points"] = 1
        with self.assertRaisesRegex(ValueError, "Wrong parent or points for 1.a"):
            self.run_mock([plan_fixture(), invalid, invalid, invalid])
        self.mock_bundle.assert_not_called()
        self.assertFalse((self.output / "checkpoints" / "problem-001.json").exists())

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
            self.assertFalse((output / "checkpoints" / "plan.json").exists())
        self.mock_bundle.assert_not_called()

    def test_resume_revalidates_checkpoint_before_trusting_it(self):
        client = FakeClient([plan_fixture(), problem_fixture(1), ModelError("interrupted")])
        with patch.object(pipeline, "ModelClient", return_value=client), self.assertRaises(ModelError):
            pipeline.run_generation(**self.kwargs)
        checkpoint = self.output / "checkpoints" / "problem-001.json"
        altered = json.loads(checkpoint.read_text())
        altered["tasks"][0]["max_points"] = 4
        checkpoint.write_text(json.dumps(altered))
        with self.assertRaises(ValueError):
            self.run_mock([], resume=True)
        self.mock_bundle.assert_not_called()

    def test_batch_resume_reuses_completed_chunk_and_keeps_full_problem_context(self):
        plan, batches, _ = larger_fixture([[1] * 9])
        first = FakeClient([plan, batches[0], ModelError("interrupted during batch two")])
        with patch.object(pipeline, "ModelClient", return_value=first), self.assertRaises(ModelError):
            pipeline.run_generation(**self.kwargs)
        saved = self.output / "checkpoints" / "problem-001-batch-001.json"
        self.assertTrue(saved.is_file())
        original_bytes = saved.read_bytes()
        self.assertFalse((self.output / "checkpoints" / "problem-001.json").exists())
        report, resumed = self.run_mock(batches[1:], resume=True)
        self.assertEqual(len(resumed.calls), 2)
        self.assertEqual(report["task_count"], 9)
        self.assertEqual(saved.read_bytes(), original_bytes)
        self.assertEqual([t["task_id"] for t in self.bundle_draft["tasks"]], [f"1.{letter}" for letter in "abcdefghi"])
        for request in resumed.requests:
            text = str(request)
            self.assertIn("exam pages=[1, 2, 3]", text)
            self.assertIn("solutions pages=[1, 2, 3]", text)
            self.assertIn("Full problem plan FOR CONTEXT ONLY", text)
            self.assertIn("TARGET BATCH PLAN", text)
        self.assertEqual(report["max_tasks_per_batch"], 4)

    def test_pdf_only_batched_ac_coverage_preserves_24_task_ids_118_points_and_problem_totals(self):
        points = [[2, 4, 4, 8, 4, 4, 4, 8, 4, 2, 4, 12], [2, 4, 6, 6, 8], [10, 8], [2, 2, 2, 4, 4]]
        plan, batches, expected_parts = larger_fixture(points)
        report, client = self.run_mock([plan, *batches])
        self.assertEqual(len(client.calls), 13)  # Four source-note calls, one plan, 3+2+1+2 batches.
        self.assertEqual(report["task_count"], 24)
        self.assertEqual({t["task_id"]: t["max_points"] for t in self.bundle_draft["tasks"]}, expected_parts)
        self.assertEqual(self.bundle_draft["expected_total_max_points"], 118)
        self.assertEqual([sum(t["max_points"] for t in self.bundle_draft["tasks"] if t["problem_id"] == str(n))
                          for n in range(1, 5)], [60, 26, 18, 14])
        for index, batch in enumerate(batches, 1):
            self.assertLessEqual(len(batch["tasks"]), 4)
            text = client.requests[index][-1]["content"][-1]["text"]
            target = text.split("TARGET BATCH PLAN - return exactly these task IDs and points:\n", 1)[1]
            target = json.loads(target.split("\nRequired capability tags", 1)[0])
            self.assertEqual([part["task_id"] for part in target["parts"]], [task["task_id"] for task in batch["tasks"]])

    def test_cross_batch_criterion_dependency_is_rejected_in_correction_loop(self):
        plan, batches, _ = larger_fixture([[1] * 5])
        invalid = copy.deepcopy(batches[1])
        invalid["tasks"][0]["criteria"][0]["dependencies"] = ["1.a.1"]
        report, _ = self.run_mock([plan, batches[0], invalid, batches[1]])
        self.assertEqual(len(report["schema_corrections"]), 1)
        self.assertIn("batch_2", report["schema_corrections"][0]["stage"])
        self.assertEqual(report["task_count"], 5)

    def test_primary_task_pages_take_priority_over_shared_appendix(self):
        documents = {"exam": SimpleNamespace(sha256="exam"), "solutions": SimpleNamespace(sha256="solutions")}
        parts = [SimpleNamespace(question_pages=q, solution_pages=s) for q, s in [
            ([2, 8], [2, 8]), ([2, 8], [2, 8]), ([2, 3, 8], [3, 8]), ([3, 8], [3, 8])]]
        self.assertEqual(pipeline._selected_images(documents, parts), [
            {"role": "exam", "physical_page": 2}, {"role": "solutions", "physical_page": 2}])
        # Prefer a primary page shared by more target tasks over a one-off first page.
        parts.insert(0, SimpleNamespace(question_pages=[1, 8], solution_pages=[1, 8]))
        self.assertEqual([item["physical_page"] for item in pipeline._selected_images(documents, parts)], [2, 2])

    def test_real_final_page_tasks_remain_eligible_and_duplicate_images_are_removed(self):
        documents = {"exam": SimpleNamespace(sha256="same"), "solutions": SimpleNamespace(sha256="same")}
        parts = [SimpleNamespace(question_pages=[8], solution_pages=[8])]
        self.assertEqual(pipeline._selected_images(documents, parts), [{"role": "exam", "physical_page": 8}])
        parts += [SimpleNamespace(question_pages=[7, 8], solution_pages=[7, 8])]
        selected = pipeline._selected_images(documents, parts)
        self.assertEqual({image["physical_page"] for image in selected}, {7, 8})
        self.assertEqual(len(selected), 2)

    def test_image_selection_does_not_rotate_when_only_batch_number_changes(self):
        plan, batches, _ = larger_fixture([[1] * 8])
        plan["problems"][0]["exam_pages"] = [1, 3]
        plan["problems"][0]["solution_pages"] = [1, 3]
        for part in plan["problems"][0]["parts"]:
            part["question_pages"] = [1, 3]
            part["solution_pages"] = [1, 3]
        report, _ = self.run_mock([plan, *batches])
        first, second = report["rubric_batch_image_selections"]
        self.assertEqual(first["images"], second["images"])
        self.assertEqual([image["physical_page"] for image in second["images"]], [1, 1])

    def test_rubric_request_preserves_conflicting_source_notes_and_plan_concern(self):
        class ConflictingNotesClient(FakeClient):
            def json(self, messages):
                response = super().json(messages)
                for page in response.get("pages", []):
                    if page["physical_page"] == 2:
                        page["review_notes"] = ["Earlier model transcription claims the chromate charge is negative."]
                return response

        plan_concern = "The supplied solution prints CrO4^2+; the chromate charge differs from the expected negative charge."
        plan = plan_fixture()
        plan["review_notes"].append(plan_concern)
        client = ConflictingNotesClient([plan, problem_fixture(1), problem_fixture(2)])
        with patch.object(pipeline, "ModelClient", return_value=client):
            pipeline.run_generation(**self.kwargs)
        for request in client.requests[1:]:
            instruction = request[-1]["content"][-1]["text"]
            self.assertIn(plan_concern, instruction)
            self.assertIn("do not silently prefer a model transcription", instruction)
        second_batch = client.requests[2][-1]["content"]
        self.assertIn("Earlier model transcription claims the chromate charge is negative.", str(second_batch))
        self.assertTrue(any(block.get("type") == "image_url" and "PAGE2" in block["image_url"]["url"] for block in second_batch))
        self.assertIn(plan_concern, self.bundle_draft["review_notes"])


if __name__ == "__main__":
    unittest.main()
