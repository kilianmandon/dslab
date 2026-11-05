# Offline task evaluation

Index tasks from generated rubric bundles, join saved criterion grades to those
tasks, and report scores by course, capability or subject topic across exams and solution
samples. This consumes the existing generator and scorer outputs. It makes no
model calls, loads no credentials, and does not render or parse PDFs.

Requires Python 3.10 or newer and this repository's sibling scoring/taxonomy
modules. There are **no additional Python dependencies**. Run the module from the
repository root; it is not a standalone installed package.

## Try it

From the repository root, create an entirely synthetic two-exam demonstration:

```bash
python3 -B -m evaluation.demo --output evaluation/demo-workspace
```

Open `evaluation/demo-workspace/report/report.md`. Both solver models cover the same
two exams, with different point totals and unequal sample counts. The authored
scores yield **37.50%** for `solver-a` and **75.00%** for `solver-b`. The demo
reuses the test fixture builder: its PDF-shaped files are hash inputs, not usable
exam PDFs. These numbers are not model-performance measurements.
The generated experiment configuration is
`evaluation/demo-workspace/evaluation.config.json`.

To analyze the existing local AC pilot instead:

```bash
python3 -B -m evaluation \
  --config evaluation/examples/ac-pilot.config.json \
  --output evaluation/reports/ac-pilot
```

That example reuses the local rubric at
`rubric-generation/runs/ac-practical/bundle/` and the original pilot's
scoring result. It works when those ignored artifacts are present; they are not
distributed in a fresh checkout. The expected stored scores are 114/118 overall, 52/52 on calculation
tasks, and 44/48 on explanation tasks. Both graphical categories are empty and
show N/A. The exact solver model was not recorded in those artifacts,
so the example marks it `unknown`; it does not infer the solver from the grader.

Always choose a new output directory. Existing reports are never overwritten.

## Experiment configuration

Name the file `evaluation.config.json` or give it a descriptive `.config.json`
name, such as `ac-pilot.config.json`, and pass it with `--config`.
Use JSON with exactly these top-level fields. Paths are relative to the
configuration file, not the working directory; absolute paths are also accepted.
A sample is one generated answer to a complete exam. An experiment collects the
expected samples and the exams against which they are evaluated.

```json
{
  "schema_version": 1,
  "experiment_id": "baseline-pilot",
  "exams": [
    {
      "exam_id": "the-exact-bundle-exam-id",
      "course_id": "ac_praktikum",
      "bundle": "../generated-rubric/bundle",
      "scoring_config": "../scoring-workspace/exam_config.json"
    }
  ],
  "samples": [
    {
      "sample_id": "model-a-sample-1",
      "exam_id": "the-exact-bundle-exam-id",
      "solver_model": "exact-solver-model-id",
      "solver_settings": {"temperature": 0.7, "input_mode": "text-and-images"},
      "result": "../scoring-workspace/evals/Exam001.json"
    }
  ]
}
```

- `exams` must be nonempty; its IDs must be unique. Each entry names a generated
  bundle and the configuration used to score its submissions. The generated
  bundle configuration and adapted scoring configuration may differ, but their
  rubric and manifest bytes must match.
  When scoring directly from a generated bundle, `scoring_config` points to that
  bundle's `exam_config.json`; separate adapted configurations are unnecessary.
- `course_id` is optional exam metadata and must be a nonempty string when
  supplied. Use the same ID for exams from the same course. It creates a
  `course:<id>` category without changing the rubric or scoring configuration.
  Exams without a course ID still contribute to overall, capability and topic
  scores; no course is inferred from their filenames or topics.
- `samples` explicitly enumerates expected solution samples, including ones whose
  results have not arrived. Use an empty list to build only the task index and
  category membership, without loading any scoring results.
- `sample_id` identifies one generated full-exam answer and must be unique across
  the entire experiment. All identifiers are strings.
  A result path cannot be counted twice. Repeated grading of the same answer is
  not a new solver sample; use separate experiments for grader-repeat studies.
- `solver_settings` is optional (defaults to `{}`) and must be a JSON object.
  Include conditions that affect comparability, such as prompt version, sampling
  parameters, and image handling. Distinct settings produce distinct groups.
- `generation_status` optionally records the solver's `ok`, `partial` or
  `failed` outcome. `n_tasks_failed` optionally records a nonnegative integer
  count of failed solving tasks. These are supplied generation metadata, not
  grader decisions, and do not change comparison groups or score calculations.
  Omitted generation status is shown as unrecorded; it is never inferred from
  whether a grade exists.
- `provenance` is an optional explicit path to a scoring sidecar. Otherwise it
  is read from `.provenance/<result filename>` beside the result.
- Solver model and optional solver settings come from this explicit metadata.
  Grader model/settings come from the scoring sidecar. Unknown historical solver metadata should be
  labelled `unknown`; the tool cannot reconstruct it.
- Unknown fields are rejected to catch misspellings. There is no separate
  category-expression language: version 1 supplies overall, each declared course,
  every registered capability tag, and every registered subject topic.

The teammate's solver only needs to provide a stable exam ID, solver model,
sample ID, and final answer PDF, plus any solver settings you want to record.
Score that PDF with the existing scorer, then reference its JSON here. Neither solver nor scorer needs
to change its result schema to use this tool.

## Index and task categories

`task_categories.json` holds the corpus index and its category membership together.
Its `tasks` list contains one record per `(exam_id, task_id)`, where a task is an
exam subpart such as `1.a`. Records retain the task title, page references,
criteria, point maximum, course ID, tags, tag rationales and topics, with source-exam,
rubric, manifest and tag hashes. No source PDFs are copied into the report.

Its `categories` list contains named selections with explicit `(exam_id, task_id)`
members. IDs are `overall`, `course:ac_praktikum`, `tag:requires_calculations`,
`tag:requires_image_input`, `tag:requires_image_output`, and
`topic:stoichiometry`, for example. Each definition includes a description and
an `unknown_members` list for unresolved capability labels. These categories can
be inspected without grading any submissions.

The taxonomy is reused directly from the rubric generator. Tags are independent
and may overlap; unknown/null is different from false. Topics are the existing
subject labels, not a new inferred hierarchy of academic domains. A task is
counted once within each category and may belong to multiple categories.

## Scoring and aggregation

1. Sum a task's criterion scores using its explicit `criterion_ids` mapping.
2. Within each exam/sample/category, divide selected tasks' awarded points by
   their maximum points. A missing/invalid result does not create task-score rows.
3. Within each exam, average the available sample fractions equally and report
   the sample standard deviation (`n-1`) when at least two samples exist.
4. Across exams, average the available exam means equally. Neither exams with
   more points nor exams with more solution samples receive extra weight.

Course categories use the same averaging, restricted to that course's exams.
For example, course A with exam means 50% and 100% scores 75%; course B with one
exam mean of 0% scores 0%. The overall score is 50%: all three exams receive
equal weight. It is not the 37.5% average of the two course means. Missing samples
from another course do not reduce a course category's coverage.

Machine-readable scores are **fractions in [0, 1]**, not percentages. The Markdown
report formats percentages. No points are rounded before task/category sums.
An empty category has a null fraction (blank CSV cell), displayed as N/A. Its
maximum and task count are zero; this is not a zero performance score.

Missing and invalid samples are excluded from means and reported explicitly.
Partial means are descriptive: a successful subset may be biased. The summary's
`complete` flag requires all expected samples for all eligible exams in that
group. `eligible_exam_ids` and `scored_exam_ids` expose the exact coverage;
`comparison_set_id` identifies eligible tasks, their rubric/manifest/tag versions,
and the per-exam grading prompts (unknown for entirely unavailable exams).
Compare complete results on matching sets with compatible grading conditions.
Different planned exam sets do not silently become a common benchmark.

A partial generated answer can have a complete, valid grade and remains in
the mean. A failed generation without a PDF remains an expected sample with a
missing grade; it is not assigned zero. The Markdown report separately shows
generation outcomes by solver model/settings, including coding on/off, before
the score tables. Thus complete grading coverage does not imply successful
answer generation. Per-sample generation status and failed-task counts remain
in `provenance.json.samples` and in task-score rows when a grade exists.

Solver groups include model and solver settings. Grading groups include
historical model request settings, the reported model identity when available,
scorer code and library versions. Different
grading groups are reported separately; `other_grader_samples` explains why one
group does not cover the full expected inventory. Grading prompt hashes may
differ across exams, but prompt variants for the same exam/conditions must be
analyzed in separate experiments. Historical scorer code need not equal today's
code to analyze a saved result.

Each task's full point allocation contributes to each applicable category.
Thus a graphical-task score describes performance on tasks requiring graphics;
it does not isolate visual reasoning from the tasks' other requirements. The
tool reports existing grader judgments and does not validate scientific content,
task labels or grading accuracy. Review flags are retained, not used to exclude
results automatically. Sample standard deviation describes observed solver-score
variation, which can also contain grader variation.

## Validation and provenance

The loader reuses `exam_common.load_config()` and `validate_result()` and checks:

- Exact criterion coverage, valid scores, task/problem mappings and point totals.
- Bundle artifact hashes for the rubric, manifest and tags; scoring inputs must
  match those rubric/manifest versions.
- Scoring result hashes and recorded exam/config/rubric/manifest identity.
- Current prompt and submission bytes against recorded hashes when available.
  Portable historical analysis may omit them; their recorded hashes are retained.
- Copied source exam/solution PDFs against their provenance hashes when available;
  `source_verification` records which source copies were verified or unavailable.

The scoring sidecar's `exam_sha256` is the **submitted answer PDF**, not the blank
source exam. Reports preserve the separate meanings as `submission_sha256` and
`source_exam_sha256`. Provenance verifies local consistency, not authenticity or
grading correctness. Use stable input files while generating a report.

When scoring uses command-line input/output or filename-ID overrides, the
existing scoring sidecar records them under `fingerprint.runtime`. Evaluation
checks submissions in that recorded input directory. Older results without
runtime overrides continue to use the input directory from their scoring
configuration. Missing historical submission files remain optional in either
case; available files must match their recorded hashes.

Malformed experiment definitions or inconsistent bundles stop publication.
Missing score files and invalid individual results remain sample records in
`provenance.json`, so the remaining valid results can be inspected. Invalid
samples never get zero points; `report.md` also lists unavailable samples and
their errors.

## Output files

An experiment with expected samples produces six files, each serving a distinct
use:

| File | Contents |
|---|---|
| `task_categories.json` | Task index under `tasks`, with named selections and membership under `categories` |
| `task_scores.csv` | Detailed task scores for each completed grade, with course IDs and generation outcomes for custom analysis |
| `exam_scores.csv` | Per-exam means, course IDs, sample standard deviations and completion counts |
| `summary.csv` | Final equal-exam comparisons by model/category, with coverage and comparison-set IDs |
| `provenance.json` | Input/code/output hashes, grader settings, aggregation policy, and every expected sample's generation outcome and grading status/errors under `samples` |
| `report.md` | Solver settings and generation outcomes, overall/category tables, and unavailable-sample details |

Per-sample category scores are intermediate values that can be reconstructed
from task scores and category membership, so they are not exported separately.
Coverage already lives in `provenance.json.samples` and the readable report;
there is no separate coverage export.

An index-only configuration (`samples: []`) produces just `task_categories.json`,
`provenance.json` and `report.md`. It does not create empty score tables. When
samples are expected but some or all results are unavailable, the six-file layout
remains stable and exposes that incomplete coverage.

CSV lists/objects use JSON cells. Potential formula-like imported text is escaped
for spreadsheet viewing; JSON artifacts preserve the original text.

Exit codes: **0** for complete or index-only reports; **2** when a published
report contains missing/invalid samples; **1** for an input/output error with no
new report. Argument errors use argparse's standard exit code 2. The command
prints the report path when publication succeeds.

## Tests

```bash
python3 -B -m unittest discover -s evaluation/tests -v
```

Tests use authored offline fixtures covering fractional credit, invalid mappings,
provenance changes, unknown/overlapping categories, missing results, unequal sample
counts, course weighting and coverage, grader separation and report publication. The local AC integration test
runs only when its ignored artifacts are present. No credentials are needed.
