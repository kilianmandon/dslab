# Automatic rubric generation

Generate an **English rubric PDF**, a scoring-toolkit-compatible **rubric_manifest.json**, and **per-task capability tags and summaries** from chemistry or applied biosciences exam and solution PDFs.

```bash
.venv/bin/python generate_rubric.py generate --exam /path/to/exam.pdf --solutions /path/to/solutions.pdf --output runs/my-exam
```

Run this from `rubric-generation/`, with `SWISSAI_MODEL` configured as below. The workflow is automated, but the folder is not dependency-free: it needs the Python environment, PDF fonts, Swiss AI access and the scoring toolkit. It reads the sibling `command_line_scoring/` by default; use `--toolkit /path/to/command_line_scoring` for a toolkit stored elsewhere. It does not modify that toolkit. Successful generation means the files pass structural and toolkit checks, not that their scientific content or grading decisions have been certified.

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

## 3. Generate a rubric from the full exam

The included inputs in `examples/ac_practical_2023_w/inputs/` are the complete eight-page AC practical exam and its eight-page solution PDF. Their printed title is *Schriftliche Kontrolle Praktikum 2022-FP*: four problems, 24 parts and 118 points.

```bash
.venv/bin/python generate_rubric.py generate \
  --exam 'examples/ac_practical_2023_w/inputs/AC-Praktikum 2023 W.pdf' \
  --solutions 'examples/ac_practical_2023_w/inputs/AC-Praktikum 2023 W (Solution).pdf' \
  --model 'RCP-AIaaS/zai-org/GLM-5.3-Flash' \
  --reasoning-effort low --timeout 600 --max-output-tokens 48000 \
  --output runs/ac-practical
```

For another chemistry or applied biosciences exam, replace the two input paths with its exam and solution PDFs and choose a fresh output path. The generator extracts the task structure from those source pages.

Use a new output directory for another run. To continue an interrupted run, repeat the command with `--resume`. Source hashes, model, generation settings and code must match; `--timeout` and `--max-output-tokens` may be increased. A completed bundle is checked against its recorded hashes and returned without another model call. Existing output is never overwritten. Remove superseded runs after the replacement completes successfully.

Choose a vision-capable model. Reasoning levels (`low`, `medium`, `high`, `max`, `xhigh`) depend on the selected model; they are forwarded unchanged. Use `--reasoning-effort default` to omit the setting.

## 4. How generation works

1. Check the local PDF fonts, toolkit entry point, prompt template and toolkit startup before making model requests. Extract text and render page images, recording exact source hashes. Scanned pages are included even when they have no extractable text.
2. Read **all original source pages in one planning request** to identify problems, scored tasks, printed points and the relevant question/solution pages. Check exact sums and page bounds. Planning extracts structure rather than reviewing the science.
3. Generate **one complete problem's rubric per request**, using every relevant original page's text and image. This request contains only rubric instructions and a rubric-only schema. Shared context appears once; tasks within a problem can refer to each other's criteria. Include needed table values in the rubric itself. Keep expected results separate from concise grading rules. Verify task page locators against the originals and record corrections to the plan.
4. Classify **the same problem's tasks in a separate request**, with a dedicated classification prompt and tags-only schema. The classifier reads the original text, images and task plan; it does not receive the generated rubric. It returns capability tags, short evidence rationales and topics for each task. Classify the original question's requirements: optional solution commentary adds no requirements, and shared introductory data alone are not a cross-task dependency.
5. Validate each response before checkpointing it. Check exact task and tag coverage, criterion/task/problem point totals, score policies, dependencies and source-page consistency. Generated discrete criteria must define exactly one labelled rule for each permitted score; an allowed partial score without a rule is rejected. This checks score coverage, not whether the prose conditions are scientifically correct or exhaustive. Invalid responses can receive up to two correction requests for that stage; failed or truncated output is never published.
6. Join the independently validated rubric and tags by task ID in Python, then render the compact PDF and derive the manifest, task tags and JSON/CSV summaries. Run both scoring-toolkit preparation and consistency checks before publishing the bundle.

Rubric generation and classification have separate prompts, response contracts and checkpoints. If tagging fails, resume reuses the validated rubric and repeats only the missing classification work. Each stage reads the relevant original pages independently. An exam with N problems normally needs 1 + 2N model calls (nine for the included four-problem exam), plus any bounded retries/corrections. Joining by task ID, summaries, point accounting and rendering are deterministic Python work.

All stages use the same configured vision-capable model, JSON-object response mode and low reasoning effort by default. Requests are streamed and bounded by a separate worker-process deadline (`--timeout`, default 600 seconds). `--max-output-tokens` sets the positive token allowance per request (default 48000); reasoning tokens can count toward this allowance, depending on the model. One transient transport retry and up to two JSON/contract corrections are bounded; there is no automatic provider/model fallback. A missing completion marker or token-limit cutoff is an error, not a partial success. Images default to 120 dpi (`--dpi`, 60–180).

The plan and each problem's rubric and tags are checkpointed separately. `--resume` revalidates checkpoints and requires matching source bytes, model, generation settings and implementation. The request deadline and token allowance are independent: `--timeout` and `--max-output-tokens` may be increased when resuming an interrupted run. Older workflows' interrupted runs cannot resume under changed code; completed `draft.json` files remain renderable. If rendering fails, the validated plan and problems remain checkpointed for resume; an existing bundle is never replaced. `internal/diagnostics.json` records calls and correction events together, including stage, image count, request deadline, actual token allowance, timings and token/character counts. Provenance records the final generation invocation's request allowance; diagnostics retain each call's allowance across resumes. Neither stores model reasoning text.

The direct-page approach avoids information loss through model-written intermediate notes. It does not guarantee scientific correctness: local checks prove structural consistency, not that a model read every source fact correctly or that every grading rule is sound. Supplied-answer provenance and concrete source discrepancies remain visible in the draft and notes; scoring-relevant treatment belongs in the criterion rule. Necessary visuals must be represented faithfully in the rubric; source citations alone are insufficient because the scoring model cannot open `Sources/`. The command completes and publishes all outputs without manual editing. Source review is a separate quality decision before real grading: models can still invent extra requirements, misread an answer or assign incorrect tags. If a reviewer chooses to change content, edit `draft.json` and use the optional `render` command. Extra model review or higher reasoning effort can assist, but neither certifies correctness.

Input files have a local safety limit of 60 pages and 50 MiB each; this is **not** a promise that every model supports that many page images or a very long problem in one request. Choose a model/context budget and timeout suitable for the exam, or split a larger exam into coherent sections. No pages or task parts are silently dropped to meet a limit.

For a PDF containing both questions and answers, use `--exam-has-solutions` instead of `--solutions`. With no supplied answer, generation keeps an explicit unscorable placeholder unless `--allow-generated-solutions` is set. Generated and mixed answers remain labelled.

## 5. Outputs

```text
runs/ac-practical/
  bundle/                       # The portable output to use and share
    Rubrics/rubric.pdf
    rubric_manifest.json
    task_tags_and_topics.json
    tag_and_topic_summary.json
    tag_summary.csv
    topic_summary.csv
    draft.json                  # One editable source for this bundle
    provenance.json             # Sources, settings, hashes and validation results
    exam_config.json
    Prompts/prompt.template.txt
    Prompts/prompt.txt
    Sources/exam.pdf
    Sources/solutions.pdf
    RawExams/
    evals/
  internal/                     # Only needed for resume and troubleshooting
    state.json                  # Input/settings fingerprint and completion marker
    diagnostics.json            # Model calls and schema correction events
    checkpoints/                # Validated plan, problem rubrics and task tags
```

The scoring PDF follows a compact, continuous layout: a short heading, concise English questions, and criterion blocks with expected answers and scoring rules. It has no separate cover, forced page break for each task, or complete source appendix. Every condition that affects a score belongs in the criterion's rule. Source ambiguities and review notes remain in the editable `bundle/draft.json`; tags and summaries remain in their JSON/CSV files.

`provenance.json` combines the useful provenance and validation information in one compact record. Detailed diagnostics and the implementation fingerprint are kept only under `internal/`; they are not repeated in the bundle. There are no separate run report, validation report, notes or editorial-review files. Source review is still necessary for grading quality, and any corrections belong in the draft before rendering.

The saved AC practical bundle is an unedited result of the `generate` command. Its draft is assembled directly from the accepted rubric and tagging checkpoints, and its other outputs are derived by Python. No manual content correction or separate rendering step was used. This example demonstrates complete automatic generation and toolkit compatibility; the scientific and grading limitations described above still apply.

The toolkit uses the PDF, manifest, config and prompts. Tags/summaries serve analysis, the draft supports editing, and provenance supports traceability. The toolkit does not consume `internal/`; you may omit it when sharing a bundle, or delete it if resume and troubleshooting are no longer needed.

Newly generated or re-rendered bundles set `approved_for_scoring=true` so the scorer can use them directly. This enables scoring; it does not certify the generated content. Existing bundles are unchanged.

The scoring PDF contains generated text and source-page citations. Complete original PDFs are copied into `Sources/` for provenance. The toolkit sends the rubric and student submission to the scoring model; the separate source files stay local.

Each manifest entry describes a **scoring criterion**. Tags describe **task parts**, such as `1.a`, and list their criterion IDs. The PDF's criterion headings match the manifest exactly. Source hashes and a compact generation summary are saved in provenance. The toolkit checks structural consistency between the config, PDF, manifest and generated prompt. This command generates materials; it does not run exam scoring.

## 6. Render without another model call

Re-render saved rubric data into a new directory to apply the current layout. This preserves its questions, answers, criterion IDs, point allocations and rules. Edit `draft.json` first only when you intend to change that content:

```bash
.venv/bin/python generate_rubric.py render \
  --draft runs/ac-practical/bundle/draft.json \
  --exam 'examples/ac_practical_2023_w/inputs/AC-Praktikum 2023 W.pdf' \
  --solutions 'examples/ac_practical_2023_w/inputs/AC-Praktikum 2023 W (Solution).pdf' \
  --output runs/ac-practical-rendered
```

Validate an existing bundle:

```bash
.venv/bin/python generate_rubric.py validate \
  --config runs/ac-practical-rendered/exam_config.json
```

Rendering creates a standalone bundle directly in the requested directory and runs the toolkit checks; it does not create generation checkpoints or diagnostics. Changes to the PDF, manifest or prompt template require regeneration; do not edit generated `Prompts/prompt.txt` by hand.

## 7. Task summaries and charts

The definitions in `rubricgen/taxonomy.py` cover images, calculations, table interpretation, equations, explanations, dependencies, nomenclature, structures, mechanisms and stereochemistry. Subject topics are separate labels, covering chemistry and broad applied biosciences areas such as biochemistry, molecular biology, microbiology, biotechnology, physiology, experimental design and data analysis. The existing capability keys are stable; subject-specific requirements can be false or uncertain when inapplicable.

Each capability has a `true`, `false` or `null` value plus a rationale. Counts use task parts, never scoring criteria. Tags can overlap, so percentages need not sum to 100%. Unknowns remain separate from false values. Point-weighted statistics are reported separately from task counts. These describe task requirements, not model accuracy.

```bash
.venv/bin/python plot_task_summary.py runs/ac-practical/bundle/tag_and_topic_summary.json \
  --output runs/ac-practical/task-distribution.pdf
```

Keep the model ID, source hashes and task denominator with exported statistics.

To combine these task labels with saved grading results, use the repository's
[offline evaluation tool](../evaluation/README.md). It builds a cross-exam task
index and category membership, then reports task/category scores with sample and
exam coverage. It reuses this bundle's criterion mappings and makes no model calls.

## 8. Tests

```bash
.venv/bin/python -B -m unittest discover -s tests -v
```

Tests run offline. Renderer integration uses the sibling toolkit; set `SCORING_TOOLKIT=/absolute/path/to/command_line_scoring` for another location. `runs/`, `.venv/` and `.env` are ignored by Git.
