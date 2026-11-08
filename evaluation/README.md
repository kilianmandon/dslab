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

Always choose a new output directory. Existing reports are never overwritten.

## Shared solver dataset

Use the dataset and original rubric outputs downloaded by `utils/data.sh` directly:

```bash
python3 -B -m evaluation \
  --dataset llm-exam-solving/dataset \
  --rubrics rubric-generation/out/rubrics \
  --available-exams \
  --output evaluation/reports/shared-dataset
```

This reads `samples.jsonl`, `scores/<sample_id>.json`, and native `bundle/`
folders recursively under `--rubrics`. No rubric copies, second sample list or
evaluation configuration are needed. Without `--rubrics`, the default remains
`<dataset>/rubrics/`. Original sample IDs, model/configuration and generation
outcomes are retained; repeated samples remain separate for robustness analysis.
Duplicate sample IDs are rejected. Different coding/image settings form separate
groups, including when an older configuration omits a newer setting.

`--available-exams` selects exams with a matching rubric and at least one saved
score. It retains every expected sample for each selected exam, including failed
generations and missing grades. Existing scores are still validated; invalid
scores are not silently excluded. The report and `provenance.json` record which
exams were selected or skipped and why. This is a subset of the shared dataset,
not a claim that the entire dataset is complete. Without this option, every
exam in the manifest must have a matching rubric.

In dataset mode, missing scoring provenance files are accepted: marks still must
match the rubric's criteria and point limits, but their historical grading inputs
are marked unverified. The grader defaults to
`RCP-AIaaS/zai-org/GLM-5.3-Flash`, matching the SwissAI scorer's default, with
`grader_model_source: default`. This is an assumption about missing history;
other grading settings are not invented. Shared settings can override it once with, for example,
`--grader-settings '{"deployment":"confirmed-grader-model","reasoning_effort":"low","max_output_tokens":48000}'`.
Declared settings have `grader_model_source: declared`; grading provenance has
`grader_model_source: recorded` and takes precedence. These grading conditions
remain separate. They are never inferred from rubric-generation metadata.
If a scoring sidecar exists at `scores/.provenance/<sample_id>.json`, its full
checks still apply; a corrupt or mismatched sidecar is invalid, not ignored.
Explicit `--config` experiments retain their requirement for scoring provenance.

Bundles are matched using the original source-exam filename and the score's
recorded exam ID when available. A source named `<exam>_solution.pdf` also matches `<exam>` only
when its provenance explicitly records `generation.exam_has_solutions: true`.
Every selected exam needs a matching bundle; missing bundles
stop evaluation unless the exam is excluded by `--available-exams`. Missing or invalid scores remain in
coverage. When scoring provenance is present, local answer PDFs are checked against the score's recorded hash.
If PDFs were modified before scoring (for example, to remove links), the shared
dataset must contain those exact scored bytes; a mismatch makes the grade invalid.
Course IDs come from an explicit JSONL `course_id` or the source path
`.../exams/<course>/<exam>.pdf`; other paths leave the course unspecified.
The existing six report files are used, with the JSONL's hash in provenance.

Generation status and failed-task counts already come from `samples.jsonl`.
Run logs provide optional diagnostics; they are not required for calculating
scores. Solver task numbers refer to the solver's generated task list and are
not automatically mapped to rubric subtasks. A fatal failure can have zero
failed-task events; `finished: true` means execution ended, not that it succeeded.

## Experiment configuration

Name the file `evaluation.config.json` or give it a descriptive `.config.json`
name, such as `comparison.config.json`, and pass it with `--config`.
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
- `submission` optionally names a local answer PDF that must match the recorded
  grading hash.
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

Missing and invalid grades are excluded from means and reported explicitly.
Partial means are descriptive: a successful subset may be biased. The summary's
`grading_complete` flag requires usable grades for all expected samples in the
category's exams under that row's grading conditions. It does not mean the
answers were fully solved or correct. `exam_ids_with_category_tasks` and
`exam_ids_with_usable_grades` expose the exact exam coverage;
`comparison_set_id` identifies eligible tasks, their rubric/manifest/tag versions,
and the per-exam grading prompts (unknown for entirely unavailable exams).
Compare results with complete grading coverage on matching sets and compatible grading conditions.
Different planned exam sets do not silently become a common benchmark.

A partial generated answer can have a complete, valid grade and remains in
the mean. A failed generation without a PDF remains an expected sample with a
missing grade; it is not assigned zero. The Markdown report separately shows
generation outcomes by solver model/settings, including coding on/off, in a
visible section before the overall scores. Thus complete grading coverage does not imply successful
answer generation. Per-sample generation status and failed-task counts remain
in `provenance.json.samples` and in task-score rows when a grade exists.

Solver groups include model and solver settings. Grading groups include
historical model request settings, the reported model identity when available,
scorer code and library versions. Different
grading groups are reported separately. Each row counts usable grades for its
own grading conditions; grades under other conditions are not counted as missing
or invalid. The per-sample provenance retains those details without an extra
summary count column. Grading prompt hashes may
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

The loader reuses `exam_common.load_config()` and `validate_result()`. Rubric and
score checks always apply; scoring-provenance checks apply when that file exists
(and remain mandatory for explicit `--config` experiments):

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
| `task_scores.csv` | Detailed task scores for each usable grade, with course IDs and generation outcomes for custom analysis |
| `exam_scores.csv` | Per-exam means, course IDs, sample standard deviations and grading coverage counts |
| `summary.csv` | Final equal-exam comparisons by model/category, with coverage and comparison-set IDs |
| `provenance.json` | Input/code/output hashes, grader settings, aggregation policy, and every expected sample's generation outcome and grading status/errors under `samples` |
| `report.md` | Solver settings and generation outcomes, overall/category tables, and unavailable-sample details |

The CSV grading columns use these meanings:

| Column | Meaning |
|---|---|
| `expected_samples` | All expected answer samples for this row, including partial or failed generations |
| `usable_grades` | Valid saved grades used in this row's calculations |
| `missing_grades` | Samples with no saved grade |
| `invalid_grades` | Saved grades that failed validation |
| `exams_with_category_tasks` | Exams with points available in this category |
| `exams_with_usable_grades` | Those exams with at least one usable grade under this row's conditions |
| `grading_complete` | Every expected sample in this row has a usable grade under its grading conditions |
| `grader_model` | Grader from saved request metadata, an explicit declaration, or the GLM default |
| `grader_model_source` | `recorded`, `declared`, or `default`; blank when no usable grade establishes a grader |

There is one grader-model column in the CSVs. The actual service-reported model,
when available, is retained as `reported_grader_model` in per-sample provenance.
The Markdown tables show solver models and settings directly; their counts show
covered/expected values. Generation outcomes appear above the overall scores.
A shared grader is mentioned once; grader columns appear only when grading
conditions differ. Failures and exam-selection details are expandable.
Group IDs and full model IDs remain in the CSVs.

These names replace the older `completed_samples`, `missing_samples`,
`invalid_samples`, `scored_exams` and `complete` columns. Existing saved reports
are unchanged; generate a new report to use the new names.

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
