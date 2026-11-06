# Chemistry benchmark

23 AC practical exams, each with four models and coding on/off: **184 expected
samples, 182 PDFs**. All 23 rubrics are generated afresh. The other 65 exams
remain pending reference solutions.

## Run

From the repository root, with credentials in `rubric-generation/.env`:

```bash
source rubric-generation/.venv/bin/activate
export SCORING_PROVIDER=swissai
export SWISSAI_MODEL=RCP-AIaaS/zai-org/GLM-5.3-Flash

python experiments/batch.py rubrics --config experiments/chemistry-benchmark/batch.config.json
# Review the rubrics before scoring.
python experiments/batch.py score --config experiments/chemistry-benchmark/batch.config.json
python experiments/batch.py evaluate --config experiments/chemistry-benchmark/batch.config.json
```

Add `--dry-run` to preview commands. The separate `check` stage is optional;
scoring already performs preflight checks. For interrupted rubric generation,
use the affected command with `--resume`. Each new evaluation needs a new report
output directory in the batch configuration.

## Files

- `inputs/`: exam questions and reference solutions, stored separately.
- `samples/<course>/<exam>/<sample_id>.pdf`: candidate answers; IDs become score filenames.
- `rubrics/`, `scores/`, `reports/`: outputs created by the existing tools.
- `batch.config.json`: commands; `evaluation.config.json`: exams and expected samples.

The samples include 151 successful, 31 partial and two failed generations.
Failed samples have no PDF but remain registered. All samples used text-only
input. The original `samples/samples.jsonl` refers to paths inside the supplied
archive, not the reorganized local folders.

Before adding basic courses, review scanned AC exams 2018 W, 2019 S and 2022 W,
and PC exams 2013 S, 2014 S/W and 2015 S. The solution-containing AC worksheet
2011 W stays excluded under `inputs/excluded/`.
