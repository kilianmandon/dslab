# What Helps Language Models Ace Chemistry Exams?

Data Science Lab project (ETH Zurich, fall 2026): open-weight language models solve complete ETH chemistry exams, and we
test what helps them: splitting the exam into smaller calls, page images, a Python tool, drawing tools (including our
chemistry drawing library ocdraw), and retrieval from past exams. Answers are graded by a language model against rubrics
generated from the official solutions.

| Folder | Contents |
|---|---|
| `llm-exam-solving/` | the exam solver: models, tools (Python, Matplotlib + RDKit, ocdraw), splitting and retrieval |
| `rubric-generation/` | rubrics and capability tags generated from exams and official solutions |
| `command_line_scoring/` | grading of answer PDFs against the rubrics (third-party, see below) |
| `evaluation/` | scores by course, capability and topic |
| `experiments/` | experiment runs, final results ([RESULTS.md](experiments/reports/RESULTS.md), [grader consistency](experiments/reports/GRADER_CONSISTENCY.md)) and figures |
| `report/` | final report: LaTeX source, figure scripts and [PDF](report/report.pdf) |
| `utils/` | job queue for the runs, scoring helpers, grader consistency |
| `poster/` | poster sources |

## Licence

Our code is under the MIT License (see [`LICENSE`](LICENSE)). `command_line_scoring/` is adapted from Gerd Kortemeyer's
exam-scoring toolkit (https://gitlab.ethz.ch/adevos/command_line_scoring) and remains under the AGPL-3.0 (see
[`command_line_scoring/LICENSE`](command_line_scoring/LICENSE)), including our modifications.
