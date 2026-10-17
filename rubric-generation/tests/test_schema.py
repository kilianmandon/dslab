import copy
import unittest

from rubricgen.schema import Criterion, Task, MISSING_REFERENCE, MISSING_RULE, validate_criteria
from rubricgen.taxonomy import TAGS


class SchemaTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
