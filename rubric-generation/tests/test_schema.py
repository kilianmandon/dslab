import copy
import unittest

from rubricgen.schema import (
    Criterion, Draft, ProblemPlan, ProblemResult, ProblemTags, RubricProblemResult, Task, TaskTags,
    MISSING_REFERENCE, MISSING_RULE, validate_criteria, validate_draft_sources, validate_problem,
    validate_problem_tags,
)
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

    def test_score_policies_preserve_fractional_points_without_mixing_modes(self):
        criterion = dict(criterion_id="1.a.1", name="Calculation", max_points=2.5,
                         rule="Award the permitted score for the calculation.", reference_answer="42")
        valid = [dict(score_mode="allowed", allowed_points=[0, 1, 2.5]),
                 dict(score_mode="step", score_step=0.5), dict(score_mode="continuous")]
        for policy in valid:
            with self.subTest(policy=policy):
                self.assertEqual(Criterion.model_validate(criterion | policy).max_points, 2.5)
        invalid = [dict(score_mode="step", score_step=0.5, allowed_points=[0, 1, 2.5]),
                   dict(score_mode="step", score_step=1),
                   dict(score_mode="allowed", allowed_points=[0, 1, 2.5], score_step=0.5),
                   dict(score_mode="continuous", allowed_points=[0, 2.5])]
        for policy in invalid:
            with self.subTest(policy=policy), self.assertRaises(ValueError):
                Criterion.model_validate(criterion | policy)

    def test_task_citations_can_correct_plan_locators_within_provided_context(self):
        content = self.supplied_task()
        content.update(question_pages=[1], solution_pages=[3],
                       review_notes=["The supplied answer is on physical page 3, not page 2 as planned."])
        plan = ProblemPlan(problem_id="1", title="Problem", max_points=2,
                           exam_pages=[1, 2, 3, 4], solution_pages=[1, 2, 3, 4],
                           parts=[dict(task_id="1.a", title="Part", max_points=2,
                                       question_pages=[1, 2], solution_pages=[2])])

        def result(task):
            return ProblemResult(problem_id="1", tasks=[task], review_notes=[])

        # Model-extracted locators can be wrong; the original pages take precedence.
        validate_problem(result(content), plan, allow_generated=False)
        # Relevant shared context can still be cited, but unseen pages cannot.
        validate_problem(result(content | {"question_pages": [1, 4], "solution_pages": [3, 4]}),
                         plan, allow_generated=False)
        for field in ("question_pages", "solution_pages"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "absent from its provided context"):
                validate_problem(result(content | {field: [5]}), plan, allow_generated=False)
        mixed = content | {"solution_status": "mixed", "review_notes": ["One answer component was generated."]}
        validate_problem(result(mixed), plan, allow_generated=True)
        # A genuinely generated answer cannot claim supplied solution citations.
        generated = content | {"solution_status": "generated", "solution_pages": [],
                               "review_notes": ["Answer generated from the question."]}
        validate_problem(result(generated), plan, allow_generated=True)

    def test_task_contract_omits_image_embedding_metadata(self):
        schema = Task.model_json_schema()
        task = Task.model_validate(self.supplied_task()).model_dump(mode="json")
        for field, value in (("visual_references", []), ("bbox", None)):
            with self.subTest(field=field):
                self.assertNotIn(field, schema["properties"])
                self.assertNotIn(field, task)
                with self.assertRaisesRegex(ValueError, "Extra inputs are not permitted"):
                    Task.model_validate(self.supplied_task() | {field: value})

    def test_final_problem_contract_requires_rubric_and_tags_in_the_task_shape(self):
        original = self.supplied_task()
        problem = ProblemResult(problem_id="1", tasks=[original], review_notes=[])
        for field in ("tags", "tag_rationale", "topics"):
            incomplete = {key: value for key, value in original.items() if key != field}
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Field required"):
                ProblemResult(problem_id="1", tasks=[incomplete], review_notes=[])
        with self.assertRaisesRegex(ValueError, "criterion points do not sum"):
            ProblemResult(problem_id="1", tasks=[original | {"max_points": 3}], review_notes=[])
        with self.assertRaisesRegex(ValueError, "every defined requirement tag"):
            ProblemResult(problem_id="1", tasks=[original | {"tags": {}}], review_notes=[])
        final = Draft(exam_id="combined_test", title="Combined test", language="en", expected_total_max_points=2,
                      tasks=problem.tasks, review_notes=[])
        self.assertEqual(final.tasks[0].model_dump(mode="json"), Task.model_validate(original).model_dump(mode="json"))

    def test_independent_generation_contracts_exclude_the_other_stages_fields(self):
        original = self.supplied_task()
        tag_fields = ("task_id", "tags", "tag_rationale", "topics")
        rubric = {key: value for key, value in original.items() if key not in tag_fields[1:]}
        labels = {key: original[key] for key in tag_fields}
        result = RubricProblemResult(problem_id="1", tasks=[rubric], review_notes=[])
        tags = ProblemTags(problem_id="1", tasks=[labels])
        self.assertEqual(result.tasks[0].max_points, 2)
        self.assertEqual(tags.tasks[0].task_id, "1.a")
        for field in tag_fields[1:]:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Extra inputs are not permitted"):
                RubricProblemResult(problem_id="1", tasks=[rubric | {field: original[field]}], review_notes=[])
        for field in ("criteria", "question", "reference_answer", "max_points", "question_pages"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Extra inputs are not permitted"):
                ProblemTags(problem_id="1", tasks=[labels | {field: original[field]}])
        plan = ProblemPlan(problem_id="1", title="Problem", max_points=2, exam_pages=[1], solution_pages=[1],
                           parts=[dict(task_id="1.a", title="Part", max_points=2, question_pages=[1], solution_pages=[1])])
        validate_problem(result, plan, allow_generated=False)
        validate_problem_tags(tags, plan)

    def test_problem_tags_require_exact_unique_ids_and_restore_source_order(self):
        original = self.supplied_task()
        labels = {key: original[key] for key in ("task_id", "tags", "tag_rationale", "topics")}
        plan = ProblemPlan(problem_id="1", title="Problem", max_points=4, exam_pages=[1], solution_pages=[1],
                           parts=[dict(task_id=task_id, title="Part", max_points=2,
                                       question_pages=[1], solution_pages=[1]) for task_id in ("1.a", "1.b")])
        valid = {"problem_id": "1", "tasks": [labels | {"task_id": "1.b"}, labels]}
        tags = ProblemTags.model_validate(valid)
        validate_problem_tags(tags, plan)
        self.assertEqual([task.task_id for task in tags.tasks], ["1.a", "1.b"])
        invalid = [valid | {"problem_id": "2"},
                   valid | {"tasks": [labels]},
                   valid | {"tasks": [labels, labels]},
                   valid | {"tasks": [labels, labels | {"task_id": "unknown"}]},
                   valid | {"tasks": valid["tasks"] + [labels | {"task_id": "extra"}]}]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_problem_tags(ProblemTags.model_validate(value), plan)

    def test_tagging_requires_complete_registered_labels_and_text_rationales(self):
        original = self.supplied_task()
        labels = {key: original[key] for key in ("task_id", "tags", "tag_rationale", "topics")}
        first_tag = next(iter(TAGS))
        invalid = [
            labels | {"tags": {}},
            labels | {"tags": labels["tags"] | {"unknown_tag": False}},
            labels | {"tag_rationale": {}},
            labels | {"tag_rationale": labels["tag_rationale"] | {first_tag: " "}},
            labels | {"tag_rationale": labels["tag_rationale"] | {first_tag: None}},
            labels | {"topics": ["unknown_topic"]},
            labels | {"topics": ["redox", "redox"]},
        ]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                TaskTags.model_validate(value)
        uncertain = labels | {"tags": {tag: None for tag in TAGS}}
        self.assertTrue(all(value is None for value in TaskTags.model_validate(uncertain).tags.values()))

    def test_final_task_retains_both_rubric_and_tag_validation(self):
        original = self.supplied_task()
        with self.assertRaisesRegex(ValueError, "criterion points do not sum"):
            Task.model_validate(original | {"max_points": 3})
        with self.assertRaisesRegex(ValueError, "every defined requirement tag"):
            Task.model_validate(original | {"tags": {}})

    def test_task_source_pages_are_checked_independently(self):
        task = self.supplied_task()
        task.update(question_pages=[1, 3], solution_pages=[2])
        draft = Draft(exam_id="source_test", title="Source test", language="en", expected_total_max_points=2,
                      tasks=[Task.model_validate(task)], review_notes=[])
        validate_draft_sources(draft, exam_count=3, solution_count=2)
        for exam_count, solution_count in ((2, 2), (3, 1)):
            with self.subTest(exam_count=exam_count, solution_count=solution_count), self.assertRaisesRegex(ValueError, "out-of-range physical PDF page"):
                validate_draft_sources(draft, exam_count, solution_count)
        task.update(solution_pages=[], solution_status="generated", review_notes=["Answer generated from the question."])
        draft.tasks = [Task.model_validate(task)]
        validate_draft_sources(draft, exam_count=3, solution_count=0)


if __name__ == "__main__":
    unittest.main()
