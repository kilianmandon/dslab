# Evaluate available exams

Final results (December 2026): [RESULTS.md](reports/RESULTS.md), with figures in
[reports/figures](reports/figures/) (regenerate with `llm-exam-solving/.venv/bin/python experiments/figures/make_figures.py`).
Earlier results: [fourth evaluation](reports/fourth-evaluation/report.md).

Use the shared dataset and original rubric outputs already downloaded on this PC.
From the repository root:

```bash
python3 -B -m evaluation \
  --dataset llm-exam-solving/dataset \
  --rubrics rubric-generation/out/rubrics \
  --available-exams \
  --output experiments/reports/next-evaluation
```

Open `report.md` in the new output folder for the readable results.
`summary.csv` contains the model/category comparisons.

Only exams with a rubric and at least one saved score are selected. All expected
samples for those exams remain visible, including missing scores and generation
failures. Skipped exams are listed in the report and its provenance. Exit code 2
means the report was created with missing or invalid scores; it is not a failed
publication.

This is offline analysis: no model calls, credentials or environment activation
are needed. Missing grader metadata defaults to GLM-5.3-Flash and is labelled
`default`; saved or explicitly declared settings take precedence. Scores without
grading provenance remain marked unverified.

Use a new output name for each report. To refresh
the inputs first, run `./utils/data.sh pull`. See `evaluation/README.md` for details.
