import copy
import unittest

from rubricgen.schema import Criterion, Draft, SourceFigure, Task, MISSING_REFERENCE, MISSING_RULE, validate_criteria, validate_draft_sources
from rubricgen.taxonomy import TAGS


class SchemaTests(unittest.TestCase):
    @staticmethod
    def supplied_task():
        return dict(task_id="1.a", problem_id="1", title="Structure", question="Identify the structure.", max_points=2,
                    question_pages=[1], solution_pages=[1], solution_status="supplied", reference_answer="Supplied structure.",
                    tags={k: False for k in TAGS}, tag_rationale={k: "Not required here." for k in TAGS}, topics=[],
                    criteria=[dict(criterion_id="1.a.1", name="Identity", max_points=2, rule="Award 2 for the supplied identity.",
                                   reference_answer="Supplied identity.", score_mode="allowed", allowed_points=[0, 2])],
                    review_notes=[])

    def test_missing_answer_cannot_hide_in_criterion(self):
        task = dict(task_id="1.a", problem_id="1", title="Question", question="Calculate.", max_points=2,
                    question_pages=[1], solution_pages=[], solution_status="missing", reference_answer=MISSING_REFERENCE,
                    tags={k: None for k in TAGS}, tag_rationale={k: "Not established" for k in TAGS}, topics=[],
                    criteria=[dict(criterion_id="1.a.1", name="Pending", max_points=2, rule="Award points for42", reference_answer="42", score_mode="allowed", allowed_points=[0, 2])],
                    review_notes=["Human reference required"])
        with self.assertRaisesRegex(ValueError, "invented grading answers"):
            Task.model_validate(task)
        task["criteria"][0].update(rule=MISSING_RULE, reference_answer=MISSING_REFERENCE)
        self.assertEqual(Task.model_validate(task).solution_status, "missing")

    def test_dependencies_checked_before_checkpointing(self):
        a = Criterion(criterion_id="1.a", name="a", max_points=1, rule="r", reference_answer="r", score_mode="allowed", allowed_points=[0, 1])
        for criteria, message in [([a, copy.deepcopy(a)], "Duplicate"), ([a.model_copy(update={"dependencies": ["unknown"]})], "Unknown"),
                                  ([a.model_copy(update={"dependencies": ["1.b"]}), a.model_copy(update={"criterion_id": "1.b", "dependencies": ["1.a"]})], "Cyclic")]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                validate_criteria(criteria)

    def test_visual_reference_contract_and_legacy_task(self):
        self.assertEqual(Task.model_validate(self.supplied_task()).visual_references, [])
        full = SourceFigure(source="exam", page=2, caption="Molecular structure used in the question.")
        self.assertIsNone(full.bbox)
        cropped = SourceFigure(source="solutions", page=3, bbox=[0.1, 0.2, 0.8, 0.9], caption="Reference product structure.")
        self.assertEqual(cropped.bbox, [0.1, 0.2, 0.8, 0.9])
        for bbox in ([0.0, 0.0, 1.0], [-0.1, 0.0, 1.0, 1.0], [0.0, 0.0, 1.1, 1.0],
                     [0.8, 0.0, 0.2, 1.0], [0.0, 0.5, 1.0, 0.5], [0.0, 0.0, float("nan"), 1.0],
                     [0.0, 0.0, float("inf"), 1.0], ["0.1", 0.0, 1.0, 1.0], [False, 0.0, 1.0, 1.0]):
            with self.subTest(bbox=bbox), self.assertRaises(ValueError):
                SourceFigure(source="exam", page=1, bbox=bbox, caption="Figure.")
        for invalid in ({"source": "student", "page": 1, "caption": "Figure."},
                        {"source": "exam", "page": 0, "caption": "Figure."},
                        {"source": "exam", "page": 1, "caption": "   "}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                SourceFigure.model_validate(invalid)

    def test_visual_reference_source_pages_are_checked_independently(self):
        task = self.supplied_task()
        task["visual_references"] = [dict(source="exam", page=3, caption="Shared reference table."),
                                     dict(source="solutions", page=2, caption="Reference structure.")]
        draft = Draft(exam_id="visual_test", title="Visual test", language="en", expected_total_max_points=2,
                      tasks=[Task.model_validate(task)], review_notes=[])
        # Shared figure pages need not duplicate the task's question/answer page lists.
        validate_draft_sources(draft, exam_count=3, solution_count=2)
        for exam_count, solution_count in ((2, 2), (3, 1)):
            with self.subTest(exam_count=exam_count, solution_count=solution_count), self.assertRaisesRegex(ValueError, "visual reference"):
                validate_draft_sources(draft, exam_count, solution_count)
        task.update(solution_pages=[], solution_status="generated", review_notes=["Answer generated from the question."])
        draft.tasks = [Task.model_validate(task)]
        with self.assertRaisesRegex(ValueError, r"visual reference \(solutions\)"):
            validate_draft_sources(draft, exam_count=3, solution_count=0)


if __name__ == "__main__":
    unittest.main()
