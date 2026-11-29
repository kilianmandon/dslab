# Past-exam RAG

Changes relative to `cd65f935fd42fd063c3c7a18d5a076752eb1a3e9`:

- `pipeline.py`: import RAG helpers; validate the pack/hash and reject an indexed
  exam as the target; retrieve examples from the current problem's question text,
  prepend them to solving input and log selections; require problem splitting.
- `utils.py`: add `past_exam_reference_file=None`, `past_exam_reference_sha256=None`
  and `past_exam_top_k=3`. The entry point fills these settings.
- `past_exams_rag.py`: prepare/load the corpus, verify sources and select examples
  with local BM25. It uses original older question/master-solution text and
  existing older task metadata for grouping/search. Its `prepare`/`run` commands
  prepare the pack locally or call the unchanged original `solve_all()`.

All additions to original files are marked with past-exams comments. Terminology
comments explain that legacy **task** means our **problem** (1), while our **task**
means a subpart (1a). Original names, prompts, tools and rendering are unchanged.

The corpus contains 46 problems from the twelve 2010–2015 S/W exams. Retrieval
includes up to three matching problems with their solutions, keeps shared pages
once and has **no character cap**. References contain extracted text only.

From `llm-exam-solving/`:

```bash
.venv/bin/python -B past_exams_rag.py prepare
.venv/bin/python -B past_exams_rag.py run \
  --model CSCS-Inference/google/gemma-4-31B-it \
  --exam ac_praktikum_2016_S --name rag-gemma-2016S
```

Preparation writes `out/ac_praktikum/rag-12.json`; reuse the existing pack.
Runs use the original layout under `out/<name>/<exam>/`. Existing packs
and run names are not overwritten. `--dry-run` checks a run without model calls;
`--pack` and `--top-k` optionally select another RAG pack or number of examples.
Normal solver credentials and PDF-rendering setup apply.

`experiments/` remains dedicated to final evaluation reports. Generated packs,
intermediate files and solver runs belong in `out/`.
