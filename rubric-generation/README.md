# Automatic rubric generation

This is my contribution to `dslab`: generate an **English rubric PDF**, a scoring-toolkit-compatible **rubric_manifest.json**, and **per-task capability tags and summaries** from an exam and its solutions. Questions and supplied answers are translated faithfully; original source-page images retain their language. The implementation is separate from Kilian's `llm-exam-solving` code and uses `command_line_scoring` for format validation.

## 1. Use the project in Ubuntu / WSL

From the root of your `dslab` checkout, install the dependencies with Python 3.12 or newer and `uv`:

```bash
cd rubric-generation
uv sync --frozen
.venv/bin/python generate_rubric.py --help
```

Alternatively, create a virtual environment with `python3 -m venv .venv` and install with `.venv/bin/python -m pip install -e .`. Each collaborator creates their own local environment and configures their own Swiss AI key.

The toolkit uses Unix file locks, so run it with Linux Python in WSL. The generator uses ReportLab and Ubuntu's DejaVuSans fonts (`fonts-dejavu-core`); XeLaTeX is not needed. For an Ubuntu checkout at `~/projects/dslab`, the folder is accessible in Windows at the following path (replace `<linux-user>` with your WSL username):

```text
\\wsl.localhost\Ubuntu\home\<linux-user>\projects\dslab\rubric-generation
```

## 2. Configure Swiss AI

```bash
.venv/bin/python configure_key.py
.venv/bin/python generate_rubric.py models
```

The key helper hides input and saves the key in this folder's ignored `.env` file. It refuses to overwrite an existing file. The configured default is GLM-5.3-Flash; for a fresh setup, add `SWISSAI_MODEL=RCP-AIaaS/zai-org/GLM-5.3-Flash` to `.env`, as shown in `.env.example`. Override it for a run with `--model` and an available model's exact ID. Generation sends the selected PDFs' text and page images to that model. There is no automatic provider fallback. Offline rendering, validation and tests do not need API access.

## 3. Run the first-page example

The prepared inputs in `examples/ac_practical_2023_w_first_page/inputs/` contain only the first page of the AC practical exam and its supplied solutions. Their subset header identifies **tasks 1.a–1.c: 2 + 4 + 4 = 10 points**. The waterworks story and table are context, not an extra scored task. Supply the exam and solution PDFs; task IDs, point allocations and totals are extracted from their contents.

```bash
.venv/bin/python generate_rubric.py generate \
  --exam examples/ac_practical_2023_w_first_page/inputs/exam.pdf \
  --solutions examples/ac_practical_2023_w_first_page/inputs/solutions.pdf \
  --model 'RCP-AIaaS/zai-org/GLM-5.3-Flash' \
  --reasoning-effort low \
  --timeout 180 \
  --output runs/ac-first-page
```

Use a new output directory for another run. To continue an interrupted run, repeat the identical command with `--resume`. Source hashes, model, settings and code must match its fingerprint; a completed output is never overwritten.

GLM-5.3-Flash supports images. Ordinary GLM-5.2 and GLM-5.3 are text-only, so they are not interchangeable with Flash for this pipeline. The [publisher's model card](https://huggingface.co/zai-org/GLM-5.3-Flash) lists `low`, `high` and `max` reasoning levels and defaults to `max` when none is supplied. This example uses `low`; other models can use `--reasoning-effort default` to omit the parameter.

The full eight-page PDFs are saved in `examples/ac_practical_2023_w/inputs/`, copied unchanged from Windows Downloads. Their printed title is *Schriftliche Kontrolle Praktikum 2022-FP*, with four problems, 24 parts and 118 points. The matching original solutions in the toolkit are `Rubrics/rubric.pdf`; `Rubrics/rubric_ac_praktikum.pdf` is an already reformatted rubric, not an independent input.

```bash
.venv/bin/python generate_rubric.py generate \
  --exam 'examples/ac_practical_2023_w/inputs/AC-Praktikum 2023 W.pdf' \
  --solutions 'examples/ac_practical_2023_w/inputs/AC-Praktikum 2023 W (Solution).pdf' \
  --model 'RCP-AIaaS/zai-org/GLM-5.3-Flash' \
  --reasoning-effort low --timeout 180 \
  --output runs/ac-full
```

Choose a fresh output path if `runs/ac-full` already exists. Keep only the most recent run in `runs/`, removing older run directories and their logs after the new run completes successfully. The saved generation fingerprint describes the code and prompts actually used for that run.

## 4. How generation works

1. Read the source PDFs as text and page images, recording exact file hashes.
2. Inspect all pages in groups of at most two images and save visual notes.
3. Extract task IDs, point allocations and source pages from the PDFs. Check that extracted task points sum to problem totals and problem totals sum to the exam total.
4. Generate at most four tasks per request, including concise questions, answers, scoring criteria, partial-credit rules, tags and essential visual references. Shared context appears once per problem. Retain the relevant source text and notes and prioritize task pages for the repeated images.
5. Validate JSON, task coverage, points, source references, scoring modes and dependencies. Invalid responses can receive up to two correction requests.
6. Render the PDF, manifest and summaries, then run the toolkit's preparation and consistency checks.

Requests use JSON-object response mode and default to low reasoning effort. Internal validation checks the generated rubric against the extracted exam plan, verifies point sums and source-page references, and checks toolkit compatibility. No separate task map or checks file is needed. Requests are streamed and bounded by a separate worker-process deadline (180 seconds by default). A stream that closes without a completion marker gets one retry within the existing retry budget; partial answers and responses cut off by the token limit are rejected. Images default to 120 dpi, adjustable from 60 to 180 dpi. Completed stages are checkpointed.

`model_calls.json` records timings, chunk counts and final-text/reasoning character counts without storing reasoning text. A missing completion marker indicates an interrupted upstream response; increasing the local timeout cannot fix an upstream cutoff. Swiss AI's [gateway timeout code](https://github.com/swiss-ai/serving-api/blob/main/backend/services/llm_service.py) documents this failure mode.

Concrete discrepancies in supplied solutions are recorded as source notes. Answers retain their origin: `supplied`, `generated`, `mixed` or `missing`. For a PDF that includes solutions, use `--exam-has-solutions` instead of `--solutions`. Add `--allow-generated-solutions` to let the model fill absent answers; otherwise missing answers remain explicit placeholders.

## 5. Outputs

```text
runs/ac-first-page/
  run_fingerprint.json
  checkpoints/
  source_notes.json
  model_calls.json
  schema_corrections.json
  draft.json
  run_report.json
  bundle/
    Rubrics/rubric.pdf
    rubric_manifest.json
    task_tags.json
    task_summary.json
    task_summary.csv
    topic_summary.csv
    draft.json
    generation_provenance.json
    validation_report.json
    NOTES.txt
    exam_config.json
    Prompts/prompt.template.txt
    Prompts/prompt.txt
    Sources/exam.pdf
    Sources/solutions.pdf
    RawExams/
    evals/
```

The scoring PDF follows a compact, continuous layout: a short heading, concise English questions, and criterion blocks with expected answers and scoring rules. It has no separate cover, forced page break for each task, or complete source appendix. Diagnostic notes remain in `NOTES.txt` and `draft.json`; capability tags and summaries remain in their JSON/CSV files. Every condition that affects a score belongs in the criterion's rule. The existing `draft.json` filename and `review_notes` field names are retained for compatibility.

Essential diagrams, tables and visual reference answers stay inside the scoring PDF. Each task can specify `visual_references` with a source (`exam` or `solutions`), one-based physical page, English caption, and an optional crop `bbox: [x0, y0, x1, y1]` measured from 0 to 1 on the displayed page from its top-left corner. `bbox: null` retains the full page when a crop is uncertain. If visual requirements are true or unknown but no figure references are supplied, the renderer conservatively retains relevant cited source pages; older drafts remain usable. Complete originals are still copied into `Sources/` for provenance. The toolkit attaches only the rubric and student submission, so those separate source files cannot substitute for required visual evidence in the rubric.

Each manifest entry describes a **scoring criterion**. Tags describe **task parts**, such as `1.a`, and list their criterion IDs. The PDF's criterion headings match the manifest exactly. Source hashes and model-call metadata are saved in provenance. The toolkit checks structural consistency between the config, PDF, manifest and generated prompt. This command generates materials; it does not run exam scoring.

## 6. Render without another model call

Re-render saved rubric data into a new directory to apply the current layout. This preserves its questions, answers, criterion IDs, point allocations and rules. Edit `draft.json` first only when you intend to change that content:

```bash
.venv/bin/python generate_rubric.py render \
  --draft runs/ac-first-page/draft.json \
  --exam examples/ac_practical_2023_w_first_page/inputs/exam.pdf \
  --solutions examples/ac_practical_2023_w_first_page/inputs/solutions.pdf \
  --output runs/ac-first-page-compact
```

Validate an existing bundle:

```bash
.venv/bin/python generate_rubric.py validate \
  --config runs/ac-first-page-compact/exam_config.json
```

Rendering recreates the files and runs the toolkit checks. Changes to the PDF, manifest or prompt template require regeneration; do not edit generated `Prompts/prompt.txt` by hand.

## 7. Task summaries and charts

The definitions in `rubricgen/taxonomy.py` cover images, calculations, table interpretation, equations, explanations, dependencies, nomenclature, structures, mechanisms and stereochemistry. Subject topics are separate labels.

Each capability has a `true`, `false` or `null` value plus a rationale. Counts use task parts, never scoring criteria. Tags can overlap, so percentages need not sum to 100%. Unknowns remain separate from false values. Point-weighted statistics are reported separately from task counts. These describe task requirements, not model accuracy.

```bash
.venv/bin/python plot_task_summary.py runs/ac-first-page/bundle/task_summary.json \
  --output runs/ac-first-page/task-distribution.pdf
```

Keep the model ID, source hashes and task denominator with exported statistics. Kilian's separate benchmark results can later join by task and criterion IDs.

## 8. Tests

```bash
.venv/bin/python -B -m unittest discover -s tests -v
```

Tests run offline. Renderer integration uses the sibling toolkit; set `SCORING_TOOLKIT=/absolute/path/to/command_line_scoring` for another location. `runs/`, `.venv/` and `.env` are ignored by Git.
