# Automatic rubric generation

This is my independent contribution to `dslab`: generate a **reviewable draft rubric PDF**, the scoring toolkit's **rubric_manifest.json**, and **per-task capability tags and summaries**. It reads `command_line_scoring` as a format reference and validator. 

The implemented provider uses the Swiss AI Research API. There is no automatic fallback to a closed-model provider. Generation sends the selected exam and solution text plus page images to the explicitly selected model. Offline rendering and validation do not call a model.

## 1. Use the project in Ubuntu / WSL

Open an Ubuntu terminal, then:

```bash
cd /home/manue/projects/dslab/rubric-generation
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python generate_rubric.py --help
```

This environment has already been installed for this project. You can start with the `--help` command. For a fresh clone, `uv sync --frozen` uses the included `uv.lock` when uv is available.

If `.venv` is already installed, reuse it; the commands below explicitly select its Linux Python. No Windows Python installation or virtual environment activation is needed. This folder has its own environment, separate from Kilian's.

The scoring toolkit uses Unix file locks, so its Linux/WSL requirement is separate from Codex's Windows support. Generated PDFs use ReportLab and the system's DejaVuSans fonts; **XeLaTeX is not needed**. If PDF generation reports missing fonts, install Ubuntu's `fonts-dejavu-core` package.

Windows can browse this folder at:

```text
\\wsl.localhost\Ubuntu\home\manue\projects\dslab\rubric-generation
```

## 2. Configure your key locally

```bash
.venv/bin/python configure_key.py
```

The prompt hides the key and saves it in this folder's ignored `.env` file. Do not paste it into chat, commit it, or put it directly into a shell command. The setup helper refuses to overwrite an existing `.env`.

Then list the exact model IDs available to your account:

```bash
.venv/bin/python generate_rubric.py models
```

Choose a model with **image input support** because chemical diagrams, tables and page layout must be visible. The model list is an availability list, not a guarantee of image support. Use Kimi only if the listed deployment supports the required image inputs. Supply its exact ID with `--model`, or set `SWISSAI_MODEL` in `.env`. A key is not needed for `render`, `validate`, or offline tests.

## 3. Start with the AC practical exam

The primary test case is the pair of PDFs you supplied in Windows Downloads:

| File | Role |
| --- | --- |
| `/mnt/c/Users/manue/Downloads/AC-Praktikum 2023 W.pdf` | Original eight-page question paper |
| `/mnt/c/Users/manue/Downloads/AC-Praktikum 2023 W (Solution).pdf` | Corresponding eight-page paper with supplied solutions |

The files are named **2023 W**, while their printed title is **Schriftliche Kontrolle Praktikum 2022-FP**. Their bytes match the repository's corresponding original PDFs. Preserve the filename and printed title in provenance; this is a naming alias, not a different point allocation.

`examples/ac_practical_2023_w_checks.json` independently checks **24 task parts, four problems and 118 points** (problem totals 60, 26, 18 and 14). It supplies no model answers or criterion allocation. Its task-part definition gives the summaries a reproducible denominator.

The first generation uses the **original questions and original supplied solutions**. The periodic table on page 8 is an image and must remain available to the model and reviewer.

The checks also carry three source-review flags: the chromate charge sign in solution 1e (solution PDF page 2), unbalanced iron coefficients in nitrate detection 1l (page 4), and the fallback-value cross-reference in 1k (page 4). These are suspected source typos for a reviewer to resolve. The draft must identify them and distinguish proposed corrections from the supplied answers.

The following uses the Kimi deployment whose image input was verified during setup. Run `models` first if its availability changes:

```bash
.venv/bin/python generate_rubric.py generate \
  --exam '/mnt/c/Users/manue/Downloads/AC-Praktikum 2023 W.pdf' \
  --solutions '/mnt/c/Users/manue/Downloads/AC-Praktikum 2023 W (Solution).pdf' \
  --checks examples/ac_practical_2023_w_checks.json \
  --model 'CSCS-Inference/moonshotai/Kimi-K2.7-Code' \
  --timeout 300 \
  --output runs/ac-practical-2023-w-01
```

This command makes live model requests. It first reads every original page in groups of two images and checkpoints unverified visual notes. It inventories the problems from all extracted text and those notes, checks points and source pages, then drafts at most four tasks per call. Rubric calls retain all relevant problem text and visual notes and use at most two selected original page images, prioritizing the target tasks' first cited pages over later appendix context; image selections are recorded in provenance. Known source-review concerns are repeated in every rubric request, with instructions to retain conflicts rather than silently trust model transcriptions. The script validates returned JSON, IDs, page references, point totals, scoring modes and dependencies. The visual-note stage covers every page, including scanned pages and figures that text extraction misses. These model transcriptions remain unverified, and the complete originals remain available for review. Responses are streamed and bounded by a separate worker-process deadline; even a stalled stream can be stopped. The command allows 300 seconds per request for the longer chemistry problems; the CLI default is 180 seconds. The default image resolution is 120 dpi, configurable from 60 to 180 dpi. Pages are sent as compressed JPEG images alongside extracted text to reduce request size; an oversized request fails explicitly rather than dropping source pages.

An interrupted generation can resume with the **same command plus `--resume`**. Checkpoints are reused only when source hashes, model, settings and implementation match. A completed output is not silently overwritten. For changed inputs or settings, select a new run directory.

To use one PDF that already includes its solutions, replace `--solutions ...` with `--exam-has-solutions`. To let the model propose missing answers, explicitly add `--allow-generated-solutions`. Generated and mixed answers remain labelled and require review. Without that flag, the model is not permitted to silently fill missing solutions.

The repository's matching original PDFs are `../command_line_scoring/examples/ac_praktikum_ws23/empty_exam.pdf` and `Rubrics/rubric.pdf`. Its `Rubrics/rubric_ac_praktikum.pdf` is an already reformatted rubric; do not use it as an independent generation input. Its existing manifest has 67 criteria, but a new generator is not required to reproduce that decomposition. Never inherit the existing example's approval flag.

An optional checks file, `examples/ac_practical_2022_sp_checks.json`, describes the **different** 106-point summer exam. Its normalization notes distinguish duplicated source labels and define 28 task units. Do not use that file with the primary 2023 W PDFs.

## 4. Understand the outputs

```text
runs/ac-practical-2023-w-01/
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
    REVIEW.txt
    exam_config.json
    Prompts/prompt.template.txt
    Prompts/prompt.txt
    Sources/exam.pdf
    Sources/solutions.pdf
    RawExams/
    evals/
```

The rubric contains question text, reference answers, proposed scoring criteria and rules, source-page references, and the complete source documents in an image appendix. Each distinct source document appears once in the appendix. Every output page says **DRAFT - UNREVIEWED**. Copies and SHA256 hashes identify the exact source bytes used.

Solution provenance is explicit: `supplied`, `generated`, `mixed`, or `missing`. **Even with a supplied answer, the generated criterion decomposition, point allocation and partial-credit rules are proposals.** Supplied answers can themselves contain ambiguities or errors; review notes should identify these rather than silently replacing them.

The toolkit manifest describes independently scored **criteria**, while tags describe visible **task parts**, such as `1.a`. These are different units. Criterion IDs in `task_tags.json` connect the two.

The PDF's criterion headings are extractable single lines, matching the manifest exactly. The actual, unmodified toolkit creates the final prompt and checks PDF/manifest/prompt agreement before the bundle is published. The toolkit rejects PDF annotations, so source references use clear document/page labels instead of clickable PDF links.

## 5. Review and re-render without another model call

Read `bundle/REVIEW.txt`, the rubric and the original sources together. Review task coverage, source pages, reference answers, point allocation, grading rules, dependencies and tags. The script sets `approved_for_scoring=false` and does not grant approval.

Edit the run's `draft.json` or its bundle copy, then render into a **new** directory:

```bash
.venv/bin/python generate_rubric.py render \
  --draft runs/ac-practical-2023-w-01/draft.json \
  --exam '/mnt/c/Users/manue/Downloads/AC-Praktikum 2023 W.pdf' \
  --solutions '/mnt/c/Users/manue/Downloads/AC-Praktikum 2023 W (Solution).pdf' \
  --output runs/ac-practical-2023-w-reviewed-draft
```

Rendering performs strict schema/source-page checks, recreates the outputs, and runs toolkit validation. It does not contact Swiss AI and does not claim human approval. The regenerated config still has `approved_for_scoring=false`.

Validate an existing workspace read-only:

```bash
.venv/bin/python generate_rubric.py validate \
  --config runs/ac-practical-2023-w-01/bundle/exam_config.json
```

This invokes the toolkit's actual `prepare_exam.py --config ... --check`. It checks structure and exact generated-prompt consistency, not chemical correctness. Changes to the PDF, manifest or prompt template require regeneration. Do not edit the generated `Prompts/prompt.txt` by hand.

Only an authorized human review can establish a scoring-approved profile. Follow the toolkit's `docs/ADAPT_AN_EXAM.md` and record that review separately. The generator never sets the approval flag to true, uploads student submissions, or runs live scoring. Adapting the scorer's model API is a separate follow-up.

## 6. Use the task-type summaries

The tag definitions are in `rubricgen/taxonomy.py`. They include image input/output, calculations, tables/graphs, chemical structures, structure drawing from names, nomenclature, reaction equations and mechanisms. Topics describe subject areas separately from required capabilities.

- Each requirement tag is `true`, `false`, or `null` (unknown), with an evidence rationale per task.
- Counts and fractions use **task parts as the denominator, never rubric criteria**. The primary 2023 W checks define 24 parts, regardless of how many criteria the model proposes. State the normalization convention when comparing different exams.
- Tags are multi-label. A task can require both calculations and a table, so percentages need not add to 100%.
- `true_fraction_all_tasks` divides by every task, including unknown classifications. `true_fraction_known_tasks` excludes unknowns. A zero denominator yields `null`, not an invented percentage.
- Point-weighted statistics (`true_points`, `false_points`, `unknown_points` and corresponding fractions) are separate from task counts. They sum each task's maximum points, not measured model performance.
- The summaries describe the **task requirements**, not whether a model solved them correctly. Kilian's benchmark results can later join by the stable task/criterion IDs.

For the presentation, use the generated task distribution alongside Kilian's separate baseline scores. Retain the model ID, source hashes, draft/review status and denominator with any exported statistics.

## 7. Offline tests

```bash
.venv/bin/python -B -m unittest discover -s tests -v
```

The renderer integration tests use the sibling scoring toolkit and temporary synthetic PDFs. For another checkout location, set `SCORING_TOOLKIT=/absolute/path/to/command_line_scoring`. Tests do not need an API key or make live model requests. The offline fixture/tests demonstrate software behavior; they are not an AC model benchmark.

## Optional presentation chart

Export task counts to a standalone PDF after generation:

```bash
.venv/bin/python plot_task_summary.py runs/ac-practical-2023-w-01/bundle/task_summary.json \
  --output runs/ac-practical-2023-w-task-chart.pdf
```

This displays true and unknown requirements separately and marks the chart as provisional. It does not report solver accuracy.

## Completed AC practical runs

`runs/ac_practical_2023_w` is the original full-exam Kimi generation: **24 tasks, 80 criteria and 118 points**. Its original generated answers, grading criteria and tags are retained. The folder was previously called `ac_practical_2023_w_small_pages`; only its folder name and the report's bundle-location field were changed. The page-batching implementation detail does not change the exam coverage.

`runs/ac-first-page-learning-01` is your separate first-page run: **3 tasks, 9 criteria and 10 points**.

Both retained runs contain the generator's outputs. The separate assistant-edited full-exam review draft and the chart derived from it were removed at your request to keep the distinction clear.

The full-exam run needed checkpointed resumes after interrupted API requests and two automatic schema-correction rounds. Its fingerprints, checkpoints and model-call records remain available for understanding the generation process. Regenerate with the current code into a fresh run directory if the recorded implementation fingerprint differs.

Both bundles passed the scoring toolkit's consistency checks. That establishes structural compatibility, not chemical correctness or instructor approval. All generated grading policies, reference answers and task tags still require human review before live scoring.
