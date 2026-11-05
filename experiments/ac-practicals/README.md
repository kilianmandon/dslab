# AC practical experiment

Compare two exams with Qwen 3.8 27B and Apertus 1.5 70B, three samples each
(12 prepared solution PDFs).

From the repository root, using the Swiss AI key in `rubric-generation/.env`:

```bash
source rubric-generation/.venv/bin/activate
export SCORING_PROVIDER=swissai
export SWISSAI_MODEL=RCP-AIaaS/zai-org/GLM-5.3-Flash

python experiments/ac-practicals/batch.py rubrics
# Review the generated rubrics before scoring.
python experiments/ac-practicals/batch.py score
python experiments/ac-practicals/batch.py evaluate
```

Run the stages in order. Scoring uses the generated configurations directly;
no configuration setup step is needed. Add `--dry-run` to preview a stage.

`batch.config.json` lists the commands; `evaluation.config.json` lists the exams
and expected model samples. Outputs go to `rubrics/`, `scores/`, and `reports/`.
Read the final comparison in `reports/first-comparison/report.md`.

For another attempt at rubric generation or evaluation, use a new output folder;
to resume interrupted generation, run the affected native command with `--resume`.
