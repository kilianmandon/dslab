"""Exercise artifact identity, criterion joins, and visible incomplete results."""
from __future__ import annotations

import copy
import shutil
import tempfile
import unittest
from pathlib import Path

from evaluation.inputs import load_experiment
from evaluation.shared import ExamError
from evaluation.tests.fixtures import ExperimentFixture, digest, read_json, write_json


class InputTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.fixture = ExperimentFixture(self.root)
        self.exam = self.fixture.add_exam("EXAM_A")
        self.sample = self.fixture.add_sample("EXAM_A", "sample-1", [1.25, 0.25, 1])

    def load(self):
        return load_experiment(self.fixture.write())

    def change_tags(self, operation):
        document = read_json(self.exam["tags"])
        operation(document["tasks"])
        write_json(self.exam["tags"], document)
        self.fixture.refresh_bundle_hash("EXAM_A", "task_tags_and_topics.json")

    def external_submission(self):
        submission = self.root / "samples" / "qwen27b_01.pdf"
        submission.parent.mkdir()
        shutil.copyfile(self.sample["submission"], submission)
        provenance = read_json(self.sample["provenance"])
        provenance["fingerprint"].update(
            exam_filename=submission.name,
            runtime={"input_dir": str(submission.parent),
                     "output_dir": str(self.sample["result"].parent),
                     "id_from_filename": True},
        )
        write_json(self.sample["provenance"], provenance)
        return submission

    def test_fractional_scores_join_to_tasks_and_keep_solver_and_grader_distinct(self):
        loaded = self.load()
        self.assertEqual(len(loaded["tasks"]), 2)
        self.assertEqual(loaded["coverage"][0]["status"], "complete")
        by_task = {row["task_id"]: row for row in loaded["task_scores"]}
        self.assertEqual(by_task["1.a"]["awarded_points"], 1.5)
        self.assertEqual(by_task["1.a"]["max_points"], 2)
        self.assertEqual(by_task["1.a"]["score_fraction"], 0.75)
        self.assertEqual(by_task["1.b"]["awarded_points"], 1)
        self.assertEqual(by_task["1.a"]["solver_model"], "solver-a")
        self.assertEqual(by_task["1.a"]["grader_model"], "grader-a")
        self.assertEqual(by_task["1.a"]["grader_model_source"], "recorded")
        self.assertEqual(loaded["coverage"][0]["grader_model_source"], "recorded")
        self.assertEqual(loaded["coverage"][0]["submission_sha256"], digest(self.sample["submission"]))
        self.assertEqual(loaded["tasks"][0]["source_exam_sha256"], digest(self.exam["source"]))
        self.assertNotEqual(loaded["coverage"][0]["submission_sha256"], loaded["tasks"][0]["source_exam_sha256"])

    def test_sample_definition_only_needs_identity_model_and_result(self):
        sample = self.sample["metadata"]
        self.fixture.experiment["samples"] = [{
            "sample_id": sample["sample_id"], "exam_id": sample["exam_id"],
            "solver_model": sample["solver_model"], "result": sample["result"],
        }]
        loaded = self.load()
        self.assertEqual(loaded["coverage"][0]["status"], "complete")
        self.assertEqual(loaded["coverage"][0]["solver_settings"], {})

    def test_optional_course_id_is_exam_metadata_and_reaches_task_scores(self):
        self.assertIsNone(self.load()["exams"][0]["course_id"])
        self.fixture.experiment["exams"][0]["course_id"] = "ac_praktikum"
        loaded = self.load()
        self.assertEqual(loaded["exams"][0]["course_id"], "ac_praktikum")
        for key in ("tasks", "task_scores"):
            self.assertTrue(all(row["course_id"] == "ac_praktikum" for row in loaded[key]))

    def test_generation_metadata_is_independent_of_grading_status_and_grouping(self):
        original = self.load()["coverage"][0]
        self.assertIsNone(original["generation_status"])
        self.assertIsNone(original["n_tasks_failed"])
        self.sample["metadata"].update(generation_status="partial", n_tasks_failed=2)
        loaded = self.load()
        partial = loaded["coverage"][0]
        self.assertEqual(partial["status"], "complete")
        self.assertEqual(partial["solver_group"], original["solver_group"])
        self.assertEqual(partial["generation_status"], "partial")
        self.assertEqual(partial["n_tasks_failed"], 2)
        self.assertTrue(all(row["generation_status"] == "partial" for row in loaded["task_scores"]))
        self.sample["metadata"]["generation_status"] = "failed"
        self.sample["result"].unlink()
        failed = self.load()
        self.assertEqual(failed["coverage"][0]["status"], "missing")
        self.assertEqual(failed["coverage"][0]["generation_status"], "failed")
        self.assertEqual(failed["coverage"][0]["solver_group"], original["solver_group"])
        self.assertEqual(failed["task_scores"], [])

    def test_invalid_generation_metadata_is_rejected(self):
        for key, values in (("generation_status", (None, "", "finished", True, [])),
                            ("n_tasks_failed", (None, -1, True, 1.5, "2"))):
            for value in values:
                with self.subTest(key=key, value=value):
                    self.sample["metadata"][key] = value
                    with self.assertRaisesRegex(ExamError, f"sample.{key}"):
                        self.load()
            del self.sample["metadata"][key]

    def test_course_id_if_supplied_must_be_nonempty_text(self):
        for value in (None, "", "   ", 123, []):
            with self.subTest(value=value):
                self.fixture.experiment["exams"][0]["course_id"] = value
                with self.assertRaisesRegex(ExamError, "exam.course_id"):
                    self.load()

    def test_removed_sample_field_is_not_silently_used_or_ignored(self):
        self.sample["metadata"]["strategy"] = "legacy"
        with self.assertRaisesRegex(ExamError, "sample: required fields"):
            self.load()

    def test_decimal_addition_preserves_point_totals(self):
        data = read_json(self.sample["result"])
        for criterion, score in zip(data["grades"], [0.1, 0.2, 0.3]):
            criterion["awarded_points"] = score
        write_json(self.sample["result"], data)
        self.fixture.refresh_result_hash("sample-1")
        by_task = {row["task_id"]: row for row in self.load()["task_scores"]}
        self.assertEqual(by_task["1.a"]["awarded_points"], 0.3)

    def test_index_only_does_not_require_any_result(self):
        self.fixture.experiment["samples"] = []
        self.sample["result"].unlink()
        loaded = self.load()
        self.assertEqual(len(loaded["tasks"]), 2)
        self.assertEqual(loaded["task_scores"], [])
        self.assertEqual(loaded["coverage"], [])

    def test_missing_result_remains_in_coverage(self):
        self.sample["result"].unlink()
        loaded = self.load()
        self.assertEqual(loaded["coverage"][0]["status"], "missing")
        self.assertEqual(loaded["coverage"][0]["sample_id"], "sample-1")
        self.assertEqual(loaded["task_scores"], [])

    def test_missing_provenance_is_invalid_not_silently_accepted(self):
        self.sample["provenance"].unlink()
        loaded = self.load()
        self.assertEqual(loaded["coverage"][0]["status"], "invalid")
        self.assertTrue(loaded["coverage"][0]["error"])
        self.assertEqual(loaded["task_scores"], [])

    def test_out_of_range_grade_is_invalid_even_with_matching_hash(self):
        data = read_json(self.sample["result"])
        data["grades"][0]["awarded_points"] = 2
        write_json(self.sample["result"], data)
        self.fixture.refresh_result_hash("sample-1")
        loaded = self.load()
        self.assertEqual(loaded["coverage"][0]["status"], "invalid")
        self.assertEqual(loaded["task_scores"], [])

    def test_changed_result_bytes_are_invalid(self):
        self.sample["result"].write_text(self.sample["result"].read_text() + "\n")
        self.assertEqual(self.load()["coverage"][0]["status"], "invalid")

    def test_historical_scorer_code_need_not_equal_current_code(self):
        # All fixture sidecars deliberately contain hashes of an old invented
        # scorer. Historical analysis verifies artifacts, not today's runtime.
        self.assertEqual(self.load()["coverage"][0]["status"], "complete")

    def test_duplicate_task_ids_are_rejected(self):
        self.change_tags(lambda tasks: tasks[1].update(task_id="1.a"))
        with self.assertRaises(ExamError):
            self.load()

    def test_criterion_cannot_belong_to_two_tasks(self):
        self.change_tags(lambda tasks: tasks[1]["criterion_ids"].append("1.a.1"))
        with self.assertRaises(ExamError):
            self.load()

    def test_missing_criterion_mapping_is_rejected(self):
        self.change_tags(lambda tasks: tasks[0]["criterion_ids"].pop())
        with self.assertRaises(ExamError):
            self.load()

    def test_task_mapping_must_match_manifest_part(self):
        def swap(tasks):
            tasks[0]["criterion_ids"], tasks[1]["criterion_ids"] = tasks[1]["criterion_ids"], tasks[0]["criterion_ids"]
        self.change_tags(swap)
        with self.assertRaises(ExamError):
            self.load()

    def test_changed_rubric_hash_is_rejected(self):
        self.exam["rubric"].write_bytes(self.exam["rubric"].read_bytes() + b"changed")
        with self.assertRaises(ExamError):
            self.load()

    def test_tag_values_are_true_false_or_unknown(self):
        self.change_tags(lambda tasks: tasks[0]["tags"].update(requires_calculations="true"))
        with self.assertRaises(ExamError):
            self.load()

    def test_unknown_labels_are_rejected(self):
        self.change_tags(lambda tasks: tasks[0]["tags"].update(not_a_capability=True))
        with self.assertRaises(ExamError):
            self.load()

    def test_duplicate_sample_ids_are_rejected(self):
        self.fixture.experiment["samples"].append(copy.deepcopy(self.fixture.experiment["samples"][0]))
        with self.assertRaises(ExamError):
            self.load()

    def test_sample_ids_must_be_unique_across_exams(self):
        self.fixture.add_exam("EXAM_B")
        duplicate = copy.deepcopy(self.fixture.experiment["samples"][0])
        duplicate.update(exam_id="EXAM_B", result="does-not-exist.json")
        self.fixture.experiment["samples"].append(duplicate)
        with self.assertRaises(ExamError):
            self.load()

    def test_reusing_a_result_path_is_rejected(self):
        duplicate = copy.deepcopy(self.fixture.experiment["samples"][0])
        duplicate.update(sample_id="another-sample")
        self.fixture.experiment["samples"].append(duplicate)
        with self.assertRaises(ExamError):
            self.load()

    def test_relative_paths_resolve_against_experiment_file(self):
        # The test process runs in the repository, not this temporary directory.
        loaded = self.load()
        self.assertEqual(loaded["coverage"][0]["status"], "complete")
        self.assertTrue(Path(loaded["coverage"][0]["result_path"]).is_absolute())

    def test_unknown_experiment_fields_are_rejected(self):
        self.fixture.experiment["samplez"] = []
        with self.assertRaises(ExamError):
            self.load()

    def test_prompt_and_submission_changes_are_detected_when_present(self):
        for path in (self.exam["prompt"], self.sample["submission"]):
            original = path.read_bytes()
            with self.subTest(path=path.name):
                path.write_bytes(original + b"changed")
                self.assertEqual(self.load()["coverage"][0]["status"], "invalid")
                path.write_bytes(original)

    def test_report_does_not_need_available_prompt_or_submission_bytes(self):
        self.exam["prompt"].unlink()
        self.sample["submission"].unlink()
        self.assertEqual(self.load()["coverage"][0]["status"], "complete")

    def test_runtime_overrides_use_generated_config_and_external_submission(self):
        previous = self.load()["coverage"][0]
        config_bytes = self.exam["config"].read_bytes()
        submission = self.external_submission()
        loaded = self.load()["coverage"][0]
        self.assertEqual(loaded["status"], "complete")
        self.assertEqual(loaded["submission_sha256"], digest(submission))
        self.assertEqual(loaded["grading_conditions"], previous["grading_conditions"])
        self.assertEqual(self.exam["config"].read_bytes(), config_bytes)

    def test_changed_external_submission_is_detected(self):
        submission = self.external_submission()
        submission.write_bytes(submission.read_bytes() + b"changed")
        loaded = self.load()
        self.assertEqual(loaded["coverage"][0]["status"], "invalid")
        self.assertIsNone(loaded["coverage"][0]["grader_model_source"])
        self.assertIn("scored submission: SHA256 mismatch", loaded["coverage"][0]["error"])
        self.assertEqual(loaded["task_scores"], [])

    def test_missing_external_submission_remains_portable(self):
        self.external_submission().unlink()
        self.assertEqual(self.load()["coverage"][0]["status"], "complete")

    def test_malformed_runtime_overrides_are_invalid(self):
        self.external_submission()
        provenance = read_json(self.sample["provenance"])
        runtime = provenance["fingerprint"]["runtime"]
        malformed = [None, {}, {**runtime, "input_dir": "samples"},
                     {**runtime, "output_dir": "scores"},
                     {**runtime, "input_dir": str(self.root / "samples/../elsewhere")},
                     {**runtime, "id_from_filename": "true"},
                     {**runtime, "id_from_filename": 1},
                     {**runtime, "input_dir": None}]
        for value in malformed:
            with self.subTest(runtime=value):
                provenance["fingerprint"]["runtime"] = value
                write_json(self.sample["provenance"], provenance)
                loaded = self.load()
                self.assertEqual(loaded["coverage"][0]["status"], "invalid")
                self.assertTrue(loaded["coverage"][0]["error"])
                self.assertEqual(loaded["task_scores"], [])

    def test_runtime_record_requires_submission_filename(self):
        self.external_submission()
        provenance = read_json(self.sample["provenance"])
        del provenance["fingerprint"]["exam_filename"]
        write_json(self.sample["provenance"], provenance)
        self.assertEqual(self.load()["coverage"][0]["status"], "invalid")

    def test_adapted_scoring_config_can_differ_from_generated_bundle_config(self):
        adapted = self.root / "adapted_scoring"
        shutil.copytree(self.exam["bundle"], adapted)
        adapted_config = adapted / "exam_config.json"
        config = read_json(adapted_config)
        config["notes"] = "Grade the appended answer sheets."
        config["approved_for_scoring"] = True
        write_json(adapted_config, config)
        self.fixture.experiment["exams"][0]["scoring_config"] = "adapted_scoring/exam_config.json"
        provenance = read_json(self.sample["provenance"])
        provenance["fingerprint"]["config_sha256"] = digest(adapted_config)
        write_json(self.sample["provenance"], provenance)
        self.assertEqual(self.load()["coverage"][0]["status"], "complete")

    def test_different_historical_prompts_for_one_comparison_are_rejected(self):
        second = self.fixture.add_sample("EXAM_A", "sample-2", [0, 0, 0])
        self.exam["prompt"].unlink()
        provenance = read_json(second["provenance"])
        provenance["fingerprint"]["prompt_sha256"] = "0" * 64
        write_json(second["provenance"], provenance)
        with self.assertRaisesRegex(ExamError, "[Pp]rompt"):
            self.load()

    def test_available_source_pdf_bytes_are_verified(self):
        loaded = self.load()
        self.assertEqual(loaded["exams"][0]["source_verification"],
                         {"exam": "verified", "solutions": "verified"})
        for path in (self.exam["source"], self.exam["bundle"] / "Sources/solutions.pdf"):
            original = path.read_bytes()
            with self.subTest(source=path.name):
                path.write_bytes(original + b"changed")
                with self.assertRaises(ExamError):
                    self.load()
                path.write_bytes(original)

    def test_absent_source_pdf_bytes_remain_portable_and_explicit(self):
        self.exam["source"].unlink()
        (self.exam["bundle"] / "Sources/solutions.pdf").unlink()
        loaded = self.load()
        self.assertEqual(loaded["coverage"][0]["status"], "complete")
        self.assertEqual(loaded["exams"][0]["source_verification"],
                         {"exam": "unavailable", "solutions": "unavailable"})


if __name__ == "__main__":
    unittest.main()
