"""Strict draft contracts, source references and exact point accounting."""
from __future__ import annotations

from decimal import Decimal
import json
import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .taxonomy import TAGS, TOPICS

ID = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.()-]*$", max_length=80)]
Text = Annotated[str, Field(min_length=1)]
Points = Annotated[float, Field(gt=0, le=10000)]
Page = Annotated[int, Field(gt=0)]
MISSING_REFERENCE = "MISSING - human reference required"
MISSING_RULE = "UNSCORABLE - human reference answer and grading rule required."


def total(values):
    return sum((Decimal(str(x)) for x in values), Decimal(0))


def unique(values, label):
    values = list(values)
    if len(values) != len(set(x.casefold() for x in values)):
        raise ValueError(f"Duplicate or case-colliding {label}")


def validate_criteria(criteria):
    unique((c.criterion_id for c in criteria), "criterion IDs")
    graph = {c.criterion_id: c.dependencies for c in criteria}
    seen, active = set(), set()
    def visit(node):
        if node not in graph:
            raise ValueError(f"Unknown criterion dependency: {node}")
        if node in active:
            raise ValueError("Cyclic criterion dependency")
        if node in seen:
            return
        active.add(node)
        for child in graph[node]:
            visit(child)
        active.remove(node)
        seen.add(node)
    for node in graph:
        visit(node)


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class PartPlan(Strict):
    task_id: ID
    title: Text
    max_points: Points
    question_pages: list[Page] = Field(min_length=1)
    solution_pages: list[Page]


class ProblemPlan(Strict):
    problem_id: ID
    title: Text
    max_points: Points
    exam_pages: list[Page] = Field(min_length=1)
    solution_pages: list[Page]
    parts: list[PartPlan] = Field(min_length=1)

    @model_validator(mode="after")
    def check(self):
        unique((p.task_id for p in self.parts), "task IDs")
        if total(p.max_points for p in self.parts) != total([self.max_points]):
            raise ValueError(f"Problem {self.problem_id}: subpart points do not sum to problem total")
        for p in self.parts:
            if not set(p.question_pages) <= set(self.exam_pages):
                raise ValueError("Part question pages must be included in problem exam_pages")
            if not set(p.solution_pages) <= set(self.solution_pages):
                raise ValueError("Part solution pages must be included in problem solution_pages")
        return self


class ExamPlan(Strict):
    title: Text
    language: Text
    expected_total_max_points: Points
    problems: list[ProblemPlan] = Field(min_length=1)
    review_notes: list[str]

    @model_validator(mode="after")
    def check(self):
        unique((p.problem_id for p in self.problems), "problem IDs")
        unique((t.task_id for p in self.problems for t in p.parts), "task IDs")
        if total(p.max_points for p in self.problems) != total([self.expected_total_max_points]):
            raise ValueError("Problem points do not sum to exam total")
        return self


class Criterion(Strict):
    criterion_id: ID
    name: Annotated[str, Field(min_length=1, max_length=90, description=(
        "Short, single-line PDF heading (at most 90 characters); put grading details in rule."
    ))]
    max_points: Points
    rule: Text
    reference_answer: Text
    score_mode: Literal["allowed", "step", "continuous"] = Field(description=(
        "Choose exactly one score policy. Prefer allowed for discrete exam points: list every "
        "permitted score in allowed_points and omit score_step. For step, supply only score_step. "
        "For continuous, omit both. The rule must use the same permitted scores."
    ))
    allowed_points: list[float] | None = Field(default=None, description=(
        "For allowed mode only: ascending distinct scores including 0 and max_points; "
        "omit or set null for step and continuous."
    ))
    score_step: Points | None = Field(default=None, description=(
        "For step mode only: a positive increment dividing max_points exactly; "
        "omit or set null for allowed and continuous. Never combine with allowed_points."
    ))
    dependencies: list[ID] = Field(default_factory=list)

    @model_validator(mode="after")
    def check(self):
        if any(c in self.name for c in "\r\n"):
            raise ValueError("Criterion names must fit a single PDF heading line")
        m = Decimal(str(self.max_points))
        if self.score_mode == "allowed":
            a = self.allowed_points
            if a is None or a != sorted(set(a)) or not a or a[0] != 0 or a[-1] != self.max_points:
                raise ValueError("allowed_points must be sorted, unique, and include zero and maximum")
            if any(x < 0 or x > self.max_points for x in a) or self.score_step is not None:
                raise ValueError("Invalid allowed score policy")
        elif self.score_mode == "step":
            if self.score_step is None or m % Decimal(str(self.score_step)) != 0 or self.allowed_points is not None:
                raise ValueError("Positive score_step must divide max_points; omit allowed_points")
        elif self.allowed_points is not None or self.score_step is not None:
            raise ValueError("Continuous scores cannot carry allowed_points or score_step")
        unique(self.dependencies, "dependencies")
        if self.criterion_id in self.dependencies:
            raise ValueError("Criterion cannot depend on itself")
        return self


class RubricTask(Strict):
    task_id: ID
    problem_id: ID
    title: Text
    question: Text
    max_points: Points
    question_pages: list[Page] = Field(min_length=1)
    solution_pages: list[Page]
    solution_status: Literal["supplied", "generated", "mixed", "missing"]
    reference_answer: Text
    criteria: list[Criterion] = Field(min_length=1)
    review_notes: list[str]

    @model_validator(mode="after")
    def check_rubric(self):
        if total(c.max_points for c in self.criteria) != total([self.max_points]):
            raise ValueError(f"{self.task_id}: criterion points do not sum to task points")
        if self.solution_status in ("supplied", "mixed") and not self.solution_pages:
            raise ValueError("Supplied solution claims require source pages")
        if self.solution_status in ("generated", "missing") and self.solution_pages:
            raise ValueError("Generated/missing answers cannot claim supplied solution pages")
        if self.solution_status in ("missing", "mixed", "generated") and not self.review_notes:
            raise ValueError("Missing or generated solutions need explicit review notes")
        if self.solution_status == "missing":
            if self.reference_answer != MISSING_REFERENCE or any(c.reference_answer != MISSING_REFERENCE or c.rule != MISSING_RULE for c in self.criteria):
                raise ValueError(f"Missing solutions cannot contain invented grading answers: use reference_answer={MISSING_REFERENCE!r} on task and every criterion, and every criterion rule={MISSING_RULE!r}")
        return self


class TaskTags(Strict):
    task_id: ID
    tags: dict[str, bool | None] = Field(description=(
        "Include every defined capability key, each with true, false or null for uncertainty. "
        "Do not omit false or uncertain tags."
    ))
    tag_rationale: dict[str, str] = Field(description=(
        "Include every defined capability key with a short, nonempty evidence rationale, "
        "including tags set to false or null. Every rationale must be a text string."
    ))
    topics: list[str]

    @model_validator(mode="after")
    def check_tags(self):
        if set(self.tags) != set(TAGS):
            raise ValueError("tags must include every defined requirement tag, using null for uncertainty")
        if set(self.tag_rationale) != set(TAGS) or any(not x.strip() for x in self.tag_rationale.values()):
            raise ValueError("Every tag requires a nonempty evidence rationale")
        if len(self.topics) != len(set(self.topics)) or set(self.topics) - set(TOPICS):
            raise ValueError("Unknown or duplicate topic")
        return self


class Task(RubricTask, TaskTags):
    """One task's independently generated rubric and capability labels."""


class RubricProblemResult(Strict):
    problem_id: ID
    tasks: list[RubricTask] = Field(min_length=1)
    review_notes: list[str]


class ProblemTags(Strict):
    problem_id: ID
    tasks: list[TaskTags] = Field(min_length=1)


class ProblemResult(RubricProblemResult):
    tasks: list[Task] = Field(min_length=1)


class RubricDraft(Strict):
    schema_version: Literal[1] = 1
    exam_id: ID
    title: Text
    language: Text
    expected_total_max_points: Points
    tasks: list[RubricTask] = Field(min_length=1)
    review_notes: list[str]

    @model_validator(mode="after")
    def check(self):
        unique((t.task_id for t in self.tasks), "task IDs")
        criteria = [c for t in self.tasks for c in t.criteria]
        validate_criteria(criteria)
        if total(t.max_points for t in self.tasks) != total([self.expected_total_max_points]):
            raise ValueError("Task points do not sum to exam total")
        return self


class Draft(RubricDraft):
    tasks: list[Task] = Field(min_length=1)


def strict_json(text: str):
    """Accept bare JSON or one whole fenced block, never silently repair data."""
    text = text.strip()
    # Models with reasoning in content can use either marker family.
    for opening, closing in [("<think>", "</think>"), ("<|inner_prefix|>", "<|inner_suffix|>")]:
        if text.startswith(opening):
            if closing not in text:
                raise ValueError("Unclosed model reasoning marker; no final JSON")
            text = text.split(closing, 1)[1].strip()
    match = re.fullmatch(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if match:
        text = match.group(1)
    def pairs(entries):
        obj = {}
        for key, value in entries:
            if key in obj:
                raise ValueError(f"Duplicate JSON key: {key}")
            obj[key] = value
        return obj
    def constant(value):
        raise ValueError(f"Nonfinite JSON number: {value}")
    return json.loads(text, object_pairs_hook=pairs, parse_constant=constant)


def validate_pages(pages, count, label):
    if len(pages) != len(set(pages)) or any(p < 1 or p > count for p in pages):
        raise ValueError(f"{label}: duplicate or out-of-range physical PDF page")


def validate_plan(plan, exam_count, solution_count):
    for problem in plan.problems:
        validate_pages(problem.exam_pages, exam_count, problem.problem_id)
        validate_pages(problem.solution_pages, solution_count, problem.problem_id)
        for part in problem.parts:
            validate_pages(part.question_pages, exam_count, part.task_id)
            validate_pages(part.solution_pages, solution_count, part.task_id)


def validate_problem(result, plan, allow_generated):
    if result.problem_id != plan.problem_id:
        raise ValueError("Model returned a different problem ID")
    expected = {p.task_id: p for p in plan.parts}
    unique((t.task_id for t in result.tasks), "task IDs")
    validate_criteria([c for t in result.tasks for c in t.criteria])
    if set(t.task_id for t in result.tasks) != set(expected):
        raise ValueError("Model omitted or added task parts")
    for task in result.tasks:
        part = expected[task.task_id]
        if task.problem_id != plan.problem_id or total([task.max_points]) != total([part.max_points]):
            raise ValueError(f"Wrong parent or points for {task.task_id}")
        if not set(task.question_pages) <= set(plan.exam_pages) or not set(task.solution_pages) <= set(plan.solution_pages):
            raise ValueError("Task cites pages absent from its provided context")
        if not allow_generated and task.solution_status in ("generated", "mixed"):
            raise ValueError("Generated answers require --allow-generated-solutions")
    # Enforce source order independently of the model's returned order.
    result.tasks.sort(key=lambda t: list(expected).index(t.task_id))


def validate_problem_tags(result, plan):
    if result.problem_id != plan.problem_id:
        raise ValueError("Model returned a different problem ID for tags")
    unique((t.task_id for t in result.tasks), "tag task IDs")
    expected = [part.task_id for part in plan.parts]
    if {task.task_id for task in result.tasks} != set(expected):
        raise ValueError("Model omitted or added task parts in tags")
    result.tasks.sort(key=lambda task: expected.index(task.task_id))


def validate_draft_sources(draft, exam_count, solution_count):
    for task in draft.tasks:
        validate_pages(task.question_pages, exam_count, task.task_id)
        validate_pages(task.solution_pages, solution_count, task.task_id)
