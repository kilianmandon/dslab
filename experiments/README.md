# Evaluate available exams

Use the shared dataset and original rubric outputs already downloaded on this PC.
From the repository root:

```bash
python3 -B -m evaluation \
  --dataset llm-exam-solving/dataset \
  --rubrics rubric-generation/out/rubrics \
  --available-exams \
  --output experiments/reports/first-evaluation
```

Open `experiments/reports/first-evaluation/report.md` for the readable results.
`summary.csv` contains the model/category comparisons.

Only exams with a rubric and at least one saved score are selected. All expected
samples for those exams remain visible, including missing scores and generation
failures. Skipped exams are listed in the report and its provenance. Exit code 2
means the report was created with missing or invalid scores; it is not a failed
publication.

This is offline analysis: no model calls, credentials or environment activation
are needed. Grader identity stays unknown unless shared settings are supplied;
scores without grading provenance are marked unverified.

Use a new output name, such as `second-evaluation`, for another report. To refresh
the inputs first, run `./utils/data.sh pull`. See `evaluation/README.md` for details.
