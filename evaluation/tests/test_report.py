"""Check the declared weighting and category semantics against authored examples."""
from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from evaluation.inputs import load_experiment
from evaluation.report import build_report
from evaluation.tests.fixtures import ExperimentFixture, digest, read_json, write_json


class ReportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.fixture = ExperimentFixture(Path(temporary.name))
        self.fixture.add_exam("EXAM_A")

    def report(self):
        return build_report(load_experiment(self.fixture.write()))

    def test_overlapping_tags_select_tasks_once_per_category(self):
        self.fixture.add_sample("EXAM_A", "sample-1", [1.25, 0.25, 1])
        report = self.report()
        rows = {row["category_id"]: row for row in report["category_scores"]}
        self.assertEqual(rows["overall"]["task_count"], 2)
        self.assertEqual(rows["overall"]["awarded_points"], 2.5)
        self.assertEqual(rows["overall"]["score_fraction"], 0.625)
        self.assertEqual(rows["tag:requires_calculations"]["task_count"], 2)
        self.assertEqual(rows["tag:requires_calculations"]["awarded_points"], 2.5)
        self.assertEqual(rows["tag:requires_image_input"]["task_count"], 1)
        self.assertEqual(rows["tag:requires_image_input"]["awarded_points"], 1.5)
        self.assertEqual(rows["tag:requires_explanation"]["awarded_points"], 1)
        self.assertEqual(rows["topic:stoichiometry"]["score_fraction"], 0.75)

    def test_unknown_labels_and_empty_categories_are_distinct(self):
        self.fixture.add_sample("EXAM_A", "sample-1", [1.25, 0.25, 1])
        report = self.report()
        rows = {row["category_id"]: row for row in report["category_scores"]}
        self.assertEqual(rows["tag:requires_image_input"]["unknown_task_count"], 1)
        self.assertEqual(rows["tag:requires_image_output"]["task_count"], 0)
        self.assertEqual(rows["tag:requires_image_output"]["max_points"], 0)
        self.assertIsNone(rows["tag:requires_image_output"]["score_fraction"])
        categories = {row["category_id"]: row for row in report["categories"]}
        self.assertEqual(categories["tag:requires_image_input"]["members"],
                         [{"exam_id": "EXAM_A", "task_id": "1.a"}])
        self.assertEqual(categories["tag:requires_image_input"]["unknown_members"],
                         [{"exam_id": "EXAM_A", "task_id": "1.b"}])
        summary = {row["category_id"]: row for row in report["summary"]}
        empty = summary["tag:requires_image_output"]
        self.assertEqual(empty["exams_with_category_tasks"], 0)
        self.assertEqual(empty["exams_with_usable_grades"], 0)
        self.assertEqual(empty["usable_grades"], 0)
        self.assertFalse(empty["grading_complete"])

    def test_exam_means_are_equal_weighted_despite_unequal_sample_counts(self):
        self.fixture.add_exam("EXAM_B", maxima=(3, 1, 4))
        self.fixture.add_sample("EXAM_A", "a1", [1.5, 0.5, 2])
        self.fixture.add_sample("EXAM_A", "a2", [0, 0, 0])
        self.fixture.add_sample("EXAM_B", "b1", [3, 1, 4])
        report = self.report()
        exams = {row["exam_id"]: row for row in report["exam_scores"] if row["category_id"] == "overall"}
        self.assertEqual(exams["EXAM_A"]["mean_score_fraction"], 0.5)
        self.assertAlmostEqual(exams["EXAM_A"]["sample_sd"], math.sqrt(0.5))
        self.assertEqual(exams["EXAM_B"]["mean_score_fraction"], 1)
        self.assertIsNone(exams["EXAM_B"]["sample_sd"])
        overall = [row for row in report["summary"] if row["category_id"] == "overall"]
        self.assertEqual(len(overall), 1)
        self.assertEqual(overall[0]["mean_score_fraction"], 0.75)
        self.assertEqual(overall[0]["exams_with_category_tasks"], 2)
        self.assertEqual(overall[0]["exams_with_usable_grades"], 2)
        self.assertEqual(overall[0]["usable_grades"], 3)
        self.assertTrue(overall[0]["grading_complete"])

    def test_missing_grades_do_not_become_zero_scores(self):
        self.fixture.add_sample("EXAM_A", "a1", [1.5, 0.5, 2])
        missing = self.fixture.add_sample("EXAM_A", "a2", [0, 0, 0])
        missing["result"].unlink()
        report = self.report()
        overall = next(row for row in report["summary"] if row["category_id"] == "overall")
        self.assertEqual(overall["mean_score_fraction"], 1)
        self.assertEqual(overall["expected_samples"], 2)
        self.assertEqual(overall["usable_grades"], 1)
        self.assertEqual(overall["missing_grades"], 1)
        self.assertFalse(overall["grading_complete"])

    def test_generation_outcomes_do_not_split_groups_or_drop_partial_answers(self):
        complete = self.fixture.add_sample("EXAM_A", "ok", [1.5, 0.5, 2],
                                           solver_settings={"use_coding": True})
        partial = self.fixture.add_sample("EXAM_A", "partial", [0, 0, 0],
                                          solver_settings={"use_coding": True})
        failed = self.fixture.add_sample("EXAM_A", "failed", [0, 0, 0],
                                         solver_settings={"use_coding": True})
        for sample, status, n in ((complete, "ok", 0), (partial, "partial", 1), (failed, "failed", 2)):
            sample["metadata"].update(generation_status=status, n_tasks_failed=n)
        failed["result"].unlink()
        report = self.report()
        rows = [row for row in report["summary"] if row["category_id"] == "overall"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["mean_score_fraction"], 0.5)
        self.assertEqual(rows[0]["expected_samples"], 3)
        self.assertEqual(rows[0]["usable_grades"], 2)
        self.assertEqual(rows[0]["missing_grades"], 1)
        self.assertFalse(rows[0]["grading_complete"])

    def test_grading_complete_can_include_a_partially_generated_answer(self):
        partial = self.fixture.add_sample("EXAM_A", "partial", [0, 0, 0])
        partial["metadata"].update(generation_status="partial", n_tasks_failed=1)
        report = self.report()
        overall = next(row for row in report["summary"] if row["category_id"] == "overall")
        self.assertEqual(report["coverage"][0]["generation_status"], "partial")
        self.assertEqual(overall["usable_grades"], 1)
        self.assertEqual(overall["exams_with_usable_grades"], 1)
        self.assertEqual(overall["mean_score_fraction"], 0)
        self.assertTrue(overall["grading_complete"])

    def test_courses_select_only_their_exams_and_keep_equal_exam_weighting(self):
        self.fixture.add_exam("EXAM_B", maxima=(3, 1, 4))
        self.fixture.add_exam("EXAM_C")
        for exam, course_id in zip(self.fixture.experiment["exams"], ("ac", "ac", "pc")):
            exam["course_id"] = course_id
        self.fixture.add_sample("EXAM_A", "a1", [1.5, 0.5, 2])
        self.fixture.add_sample("EXAM_A", "a2", [0, 0, 0])
        self.fixture.add_sample("EXAM_B", "b1", [3, 1, 4])
        self.fixture.add_sample("EXAM_C", "c1", [0, 0, 0])
        missing = self.fixture.add_sample("EXAM_C", "c2", [0, 0, 0])
        missing["result"].unlink()
        report = self.report()
        summary = {row["category_id"]: row for row in report["summary"]}
        ac = summary["course:ac"]
        self.assertEqual(ac["exam_ids_with_category_tasks"], ["EXAM_A", "EXAM_B"])
        self.assertEqual(ac["mean_score_fraction"], 0.75)
        self.assertEqual(ac["expected_samples"], 3)
        self.assertEqual(ac["usable_grades"], 3)
        self.assertEqual(ac["missing_grades"], 0)
        self.assertTrue(ac["grading_complete"])
        self.assertEqual(summary["course:pc"]["mean_score_fraction"], 0)
        self.assertEqual(summary["course:pc"]["missing_grades"], 1)
        self.assertFalse(summary["course:pc"]["grading_complete"])
        # Equal exam means (0.5 + 1 + 0) / 3, not equal course means (0.75 + 0) / 2.
        self.assertEqual(summary["overall"]["mean_score_fraction"], 0.5)
        categories = {row["category_id"]: row for row in report["categories"]}
        self.assertEqual({member["exam_id"] for member in categories["course:ac"]["members"]},
                         {"EXAM_A", "EXAM_B"})
        self.assertEqual(categories["course:ac"]["unknown_members"], [])
        for row in report["exam_scores"]:
            if row["exam_id"] == "EXAM_C":
                self.assertEqual(row["course_id"], "pc")
                if row["category_id"] == "course:ac":
                    self.assertEqual(row["max_points"], 0)
                    self.assertIsNone(row["mean_score_fraction"])

    def test_exams_without_course_remain_in_overall_without_inferred_course(self):
        self.fixture.add_exam("EXAM_B")
        self.fixture.experiment["exams"][1]["course_id"] = "pc"
        self.fixture.add_sample("EXAM_A", "a1", [1.5, 0.5, 2])
        self.fixture.add_sample("EXAM_B", "b1", [0, 0, 0])
        report = self.report()
        courses = [row for row in report["categories"] if row["kind"] == "course"]
        self.assertEqual([row["category_id"] for row in courses], ["course:pc"])
        summary = {row["category_id"]: row for row in report["summary"]}
        self.assertEqual(summary["overall"]["mean_score_fraction"], 0.5)
        self.assertEqual(summary["course:pc"]["exam_ids_with_category_tasks"], ["EXAM_B"])

    def test_unscored_exam_remains_visible_in_summary_coverage(self):
        self.fixture.add_exam("EXAM_B")
        self.fixture.add_sample("EXAM_A", "a1", [1.5, 0.5, 2])
        missing = self.fixture.add_sample("EXAM_B", "b1", [0, 0, 0])
        missing["result"].unlink()
        overall = next(row for row in self.report()["summary"] if row["category_id"] == "overall")
        self.assertEqual(overall["exams_with_category_tasks"], 2)
        self.assertEqual(overall["exams_with_usable_grades"], 1)
        self.assertEqual(overall["exam_ids_with_category_tasks"], ["EXAM_A", "EXAM_B"])
        self.assertEqual(overall["exam_ids_with_usable_grades"], ["EXAM_A"])
        self.assertFalse(overall["grading_complete"])

    def test_distinct_graders_are_not_pooled(self):
        self.fixture.add_sample("EXAM_A", "a1", [1.5, 0.5, 2], grader_model="grader-a")
        self.fixture.add_sample("EXAM_A", "a2", [0, 0, 0], grader_model="grader-b")
        overall = [row for row in self.report()["summary"] if row["category_id"] == "overall"]
        self.assertEqual(len(overall), 2)
        self.assertEqual({row["grader_model"] for row in overall}, {"grader-a", "grader-b"})
        self.assertEqual({row["mean_score_fraction"] for row in overall}, {0, 1})
        self.assertEqual(len({row["grading_conditions"] for row in overall}), 2)
        for row in overall:
            self.assertEqual(row["expected_samples"], 2)
            self.assertEqual(row["usable_grades"], 1)
            self.assertEqual(row["missing_grades"], 0)
            self.assertEqual(row["invalid_grades"], 0)
            self.assertEqual(row["exams_with_usable_grades"], 1)
            self.assertFalse(row["grading_complete"])
            self.assertNotIn("other_grader_samples", row)

    def test_grade_model_source_is_retained_in_aggregate_rows(self):
        self.fixture.add_sample("EXAM_A", "a1", [1.5, 0.5, 2])
        loaded = load_experiment(self.fixture.write())
        for source in ("recorded", "declared", "default"):
            with self.subTest(source=source):
                loaded["coverage"][0]["grader_model_source"] = source
                report = build_report(loaded)
                for key in ("category_scores", "exam_scores", "summary"):
                    self.assertTrue(all(row["grader_model_source"] == source for row in report[key]))

    def test_distinct_solver_settings_are_not_pooled(self):
        self.fixture.add_sample("EXAM_A", "a1", [1.5, 0.5, 2], solver_settings={"temperature": 0})
        self.fixture.add_sample("EXAM_A", "a2", [0, 0, 0], solver_settings={"temperature": 1})
        overall = [row for row in self.report()["summary"] if row["category_id"] == "overall"]
        self.assertEqual(len(overall), 2)
        self.assertEqual({row["mean_score_fraction"] for row in overall}, {0, 1})

    def test_index_only_still_exports_dataset_membership(self):
        report = self.report()
        categories = {row["category_id"]: row for row in report["categories"]}
        self.assertEqual(len(categories["overall"]["members"]), 2)
        self.assertEqual(report["category_scores"], [])
        self.assertEqual(report["summary"], [])

    def test_different_exam_sets_have_different_comparison_ids(self):
        self.fixture.add_exam("EXAM_B")
        self.fixture.add_sample("EXAM_A", "a1", [1.5, 0.5, 2], solver_model="solver-a")
        self.fixture.add_sample("EXAM_A", "a2", [1.5, 0.5, 2], solver_model="solver-b")
        self.fixture.add_sample("EXAM_B", "b2", [1.5, 0.5, 2], solver_model="solver-b")
        rows = {row["solver_model"]: row for row in self.report()["summary"] if row["category_id"] == "overall"}
        self.assertNotEqual(rows["solver-a"]["comparison_set_id"], rows["solver-b"]["comparison_set_id"])
        self.assertEqual(rows["solver-a"]["exam_ids_with_category_tasks"], ["EXAM_A"])
        self.assertEqual(rows["solver-b"]["exam_ids_with_category_tasks"], ["EXAM_A", "EXAM_B"])

    def test_all_missing_results_still_produce_summary_without_invented_grader(self):
        missing = self.fixture.add_sample("EXAM_A", "a1", [0, 0, 0])
        missing["result"].unlink()
        overall = next(row for row in self.report()["summary"] if row["category_id"] == "overall")
        self.assertIsNone(overall["mean_score_fraction"])
        self.assertIsNone(overall["grader_model"])
        self.assertEqual(overall["expected_samples"], 1)
        self.assertEqual(overall["missing_grades"], 1)
        self.assertEqual(overall["exams_with_usable_grades"], 0)
        self.assertFalse(overall["grading_complete"])

    def test_cross_report_prompt_changes_change_comparison_identity(self):
        sample = self.fixture.add_sample("EXAM_A", "a1", [1.5, 0.5, 2])
        first = next(row for row in self.report()["summary"] if row["category_id"] == "overall")
        prompt = self.fixture.exams["EXAM_A"]["prompt"]
        prompt.write_text("A different historical grading prompt.\n", encoding="utf-8")
        provenance = read_json(sample["provenance"])
        provenance["fingerprint"]["prompt_sha256"] = digest(prompt)
        write_json(sample["provenance"], provenance)
        second = next(row for row in self.report()["summary"] if row["category_id"] == "overall")
        self.assertEqual(first["grading_conditions"], second["grading_conditions"])
        self.assertNotEqual(first["comparison_set_id"], second["comparison_set_id"])

    def test_reported_models_separate_groups_even_for_identical_requested_model(self):
        first = self.fixture.add_sample("EXAM_A", "a1", [1.5, 0.5, 2], grader_model="grader-alias")
        second = self.fixture.add_sample("EXAM_A", "a2", [0, 0, 0], grader_model="grader-alias")
        for sample, reported_model in ((first, "grader-version-1"), (second, "grader-version-2")):
            provenance = read_json(sample["provenance"])
            provenance["response"]["reported_model"] = reported_model
            write_json(sample["provenance"], provenance)
        report = self.report()
        overall = [row for row in report["summary"] if row["category_id"] == "overall"]
        self.assertEqual(len(overall), 2)
        self.assertEqual({row["grader_model"] for row in overall}, {"grader-alias"})
        self.assertEqual({row["mean_score_fraction"] for row in overall}, {0, 1})
        self.assertEqual(len({row["grading_conditions"] for row in overall}), 2)
        self.assertEqual({row["reported_grader_model"] for row in report["coverage"]},
                         {"grader-version-1", "grader-version-2"})


if __name__ == "__main__":
    unittest.main()
