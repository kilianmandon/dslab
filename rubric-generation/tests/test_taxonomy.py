import copy
import json
import unittest

from rubricgen.taxonomy import TAGS, TOPICS, summarize_tasks


class TaxonomyTests(unittest.TestCase):
    def setUp(self):
        self.tasks = [
            {
                "task_id": "1.a", "problem_id": "1", "max_points": 2,
                "tags": {
                    "requires_calculations": True,
                    "requires_image_input": False,
                    "requires_explanation": True,
                },
                "topics": ["solubility_equilibria", "stoichiometry"],
                "criteria": [{"rubric_item": f"1.a.{i}"} for i in range(7)],
            },
            {
                "task_id": "1.b", "problem_id": "1", "max_points": 6,
                "tags": {
                    "requires_calculations": None,
                    "requires_image_input": True,
                    "requires_explanation": True,
                },
                "topics": ["solubility_equilibria"],
                "criteria": [],
            },
        ]

    def test_unknown_is_distinct_from_false_and_denominators_are_explicit(self):
        result = summarize_tasks(self.tasks)
        self.assertEqual(result["total_tasks"], 2)
        self.assertEqual(result["total_points"], 8)
        calculations = result["tags"]["requires_calculations"]
        self.assertEqual(calculations["true_count"], 1)
        self.assertEqual(calculations["false_count"], 0)
        self.assertEqual(calculations["unknown_count"], 1)
        self.assertEqual(calculations["known_count"], 1)
        self.assertEqual(calculations["true_points"], 2)
        self.assertEqual(calculations["unknown_points"], 6)
        self.assertEqual(calculations["true_fraction_all_tasks"], 0.5)
        self.assertEqual(calculations["true_fraction_known_tasks"], 1.0)
        self.assertEqual(calculations["true_points_fraction_all_points"], 0.25)
        self.assertEqual(calculations["true_points_fraction_known_points"], 1.0)
        images = result["tags"]["requires_image_input"]
        self.assertEqual(images["false_count"], 1)
        self.assertEqual(images["false_points"], 2)
        self.assertEqual(images["true_points_fraction_known_points"], 0.75)
        missing = result["tags"]["requires_image_output"]
        self.assertEqual(missing["unknown_count"], 2)
        self.assertEqual(missing["unknown_points"], 8)
        self.assertEqual(missing["true_fraction_all_tasks"], 0.0)
        self.assertIsNone(missing["true_fraction_known_tasks"])

    def test_multilabel_totals_can_exceed_exam_and_criteria_do_not_count(self):
        result = summarize_tasks(self.tasks)
        self.assertTrue(result["multilabel"])
        self.assertGreater(sum(r["true_fraction_all_tasks"] for r in result["tags"].values()), 1)
        self.assertGreater(sum(r["points"] for r in result["topics"].values()), result["total_points"])
        self.assertEqual(result["topics"]["stoichiometry"]["task_count"], 1)
        self.assertEqual(result["topics"]["stoichiometry"]["task_fraction_all_tasks"], 0.5)
        self.assertEqual(result["topics"]["stoichiometry"]["points_fraction_all_points"], 0.25)
        altered = copy.deepcopy(self.tasks)
        altered[0]["criteria"] = []
        altered[1]["criteria"] = [None] * 100
        self.assertEqual(summarize_tasks(altered), result)

    def test_mixed_chemistry_and_bioscience_topics_share_task_and_point_denominators(self):
        tasks = [
            {"task_id": "1.a", "max_points": 4, "tags": {"requires_calculations": True},
             "topics": ["kinetics", "biochemistry", "data_analysis"]},
            {"task_id": "2.a", "max_points": 6, "tags": {"requires_explanation": True},
             "topics": ["microbiology", "biotechnology", "experimental_design"]},
            {"task_id": "3.a", "max_points": 2, "tags": {"requires_calculations": True},
             "topics": ["stoichiometry", "biochemistry"]},
        ]
        result = summarize_tasks(tasks)
        self.assertEqual((result["total_tasks"], result["total_points"]), (3, 12))
        biochemistry = result["topics"]["biochemistry"]
        self.assertEqual(biochemistry["task_count"], 2)
        self.assertEqual(biochemistry["points"], 6)
        self.assertEqual(biochemistry["task_fraction_all_tasks"], 2 / 3)
        self.assertEqual(biochemistry["points_fraction_all_points"], 0.5)
        self.assertEqual(result["topics"]["kinetics"]["points"], 4)
        self.assertEqual(result["topics"]["microbiology"]["points"], 6)
        self.assertEqual(result["topics"]["stoichiometry"]["points"], 2)
        self.assertEqual(result["topics"]["molecular_biology"]["task_count"], 0)
        self.assertEqual(result["tags"]["requires_calculations"]["true_count"], 2)
        self.assertGreater(sum(topic["points"] for topic in result["topics"].values()), 12)

    def test_empty_input_uses_null_for_undefined_fractions(self):
        result = summarize_tasks([])
        self.assertEqual(result["total_tasks"], 0)
        self.assertEqual(result["total_points"], 0)
        self.assertEqual(set(result["tags"]), set(TAGS))
        self.assertEqual(set(result["topics"]), set(TOPICS))
        for row in result["tags"].values():
            self.assertEqual(row["unknown_count"], 0)
            self.assertIsNone(row["true_fraction_all_tasks"])
            self.assertIsNone(row["true_fraction_known_tasks"])
            self.assertIsNone(row["true_points_fraction_all_points"])
        json.dumps(result, allow_nan=False)

    def test_zero_points_still_counts_task_and_decimal_totals_do_not_drift(self):
        tasks = [
            {"task_id": str(i), "max_points": p, "tags": {"requires_calculations": True}}
            for i, p in enumerate([0, 0.1, 0.2])
        ]
        result = summarize_tasks(tasks)
        self.assertEqual(result["total_points"], 0.3)
        self.assertEqual(result["total_tasks"], 3)
        self.assertEqual(result["tags"]["requires_calculations"]["true_points"], 0.3)
        zero = summarize_tasks(tasks[:1])["tags"]["requires_calculations"]
        self.assertEqual(zero["true_fraction_all_tasks"], 1.0)
        self.assertIsNone(zero["true_points_fraction_all_points"])

    def test_identical_or_conflicting_duplicate_ids_are_rejected(self):
        for second in [copy.deepcopy(self.tasks[0]), {**self.tasks[1], "task_id": "1.a"}]:
            with self.subTest(second=second), self.assertRaisesRegex(ValueError, "Duplicate task_id"):
                summarize_tasks([self.tasks[0], second])

    def test_invalid_points_tag_values_and_label_names_are_rejected(self):
        cases = [
            {"max_points": -1}, {"max_points": float("nan")},
            {"max_points": float("inf")}, {"max_points": True},
            {"max_points": "2"}, {"tags": {"requires_calculations": 1}},
            {"tags": {"requires_calculations": "false"}},
            {"tags": {"requires_calculation": True}}, {"topics": ["invented"]},
            {"topics": ["redox", "redox"]}, {"task_id": ""},
        ]
        for changes in cases:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                summarize_tasks([{**self.tasks[0], **changes}])

    def test_missing_tag_object_is_unknown_and_input_is_unchanged(self):
        original = copy.deepcopy(self.tasks)
        summarize_tasks(self.tasks)
        self.assertEqual(self.tasks, original)
        result = summarize_tasks([{"task_id": "1.a", "max_points": 2}])
        self.assertTrue(all(r["unknown_count"] == 1 for r in result["tags"].values()))
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
