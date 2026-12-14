# Final results (December 2026)

LLMs solving real chemistry exams: AC Praktikum (23 exams, 463 tasks) and a set of 9 image-generation exams built from
Allgemeine Chemie I (OC) (330 rubric criteria that mostly require drawing structures, projections or diagrams).
Every answer is graded against generated rubrics by GLM-5.3-Flash (RCP endpoint). Image-generation answers are
graded visually: the grader sees the rendered drawings. Score = awarded / maximum points, averaged over exams.

Figures: [`figures/`](figures/) (PNG + SVG, made by [`../figures/make_figures.py`](../figures/make_figures.py)).
Full reports: [`final-baselines-ac`](final-baselines-ac/report.md), [`final-baselines-igen`](final-baselines-igen/report.md),
[`final-rag`](final-rag/report.md), [`final-visual`](final-visual/report.md),
[`final-gemma-nonnative`](final-gemma-nonnative/report.md).

## Models

| Name | Endpoint id | Notes |
|---|---|---|
| Kimi K3.1 | RCP-AIaaS/moonshotai/Kimi-K3.1-Pro | vision, native tools and reasoning |
| GLM 5.3 Flash | CSCS-Inference/zai-org/GLM-5.3-Flash | vision, native tools and reasoning |
| gpt-oss-120b | RCP-AIaaS/openai/gpt-oss-120b | text only (no page-image or image-gen runs) |
| Gemma 4 31B | CSCS-Inference/google/gemma-4-31B-it | vision; see caveats |
| Apertus 1.5 70B | CSCS-Inference/swiss-ai/Apertus-v1.5-70B-thinking | text tools via prompt tags |

## 1. AC Praktikum baselines

![AC baselines](figures/1_ac_baselines.png)

Mean over 23 exams, mean of repeats (spread = max - min across repeat means):

| Model | repeats | whole exam in one call | split by problem | + page images | + Python tool |
|---|---|---|---|---|---|
| Kimi K3.1 | 3 | 93.7 (0.1) | **93.9** (0.5) | **94.6** (1.0) | 93.4 (0.6) |
| GLM 5.3 Flash | 2 | 89.9 (0.5) | 92.6 (0.3) | 92.1 (0.4) | 90.8 (1.8) |
| gpt-oss-120b | 3 | 77.2 (3.2) | 84.0 (0.7) | - | 81.8 (2.3) |
| Gemma 4 31B | 3 | 31.3 (17.3)* | 76.3 (5.4) | 75.7 (2.2) | 26.9 (8.2)* |
| Apertus 1.5 70B | 2 | 13.6 (5.3) | 27.8 (2.7) | 17.1 (1.6) | 21.3 (3.5) |

\* not a measure of the model, see caveats.

- Splitting the exam into one call per problem helps every model except Kimi, which is already at its ceiling.
- The Python tool never helps: −0.5 to −2.2 points for Kimi, GLM and gpt-oss, −6.5 for Apertus. These exams need
  little computation that a strong model cannot do in its head.
- Page images help a little for Kimi and not for GLM; Apertus drops with images.
- Repeats agree closely for the strong models (figure 4: median per-exam difference 1.9-2.3 points for Kimi and GLM,
  ~6 for Gemma and Apertus).

![stability](figures/4_repeat_stability.png)
![skills](figures/9_ac_skills.png)
![time](figures/7_score_vs_time.png)

## 2. Image-generation exams

![image-gen](figures/2_igen_tools.png)

Mean over 9 exams, repeat 1 / repeat 2:

| Model | no drawing tool | generic drawing tool (matplotlib) | chemistry drawing tool (ocdraw) |
|---|---|---|---|
| Kimi K3.1 | 46.6 / 41.0 | 82.3 / 82.8 | **86.0 / 86.7** |
| GLM 5.3 Flash | 38.2 / 43.5 | 82.2 / 82.2 | 82.2 / 85.4 |
| Gemma 4 31B | 22.6 / 19.2 | 10.3 / 9.2* | 4.9 / 1.0* |
| Apertus 1.5 70B | 4.1 / 3.8 | 6.9 / 4.6 | 8.2 / 7.4 |

- A drawing tool adds about 40 points for Kimi and GLM. The chemistry-specific tool adds a few more for Kimi.
- Without a tool the strong models still earn ~40%: tasks that can be answered in text (names, R/S labels,
  calculations) and text-art diagrams (MO energy levels) that the visual grader accepts. Structural formulas
  (exam 01) score 0-1 without a tool and 87-100 with one (figure 3).

![heatmap](figures/3_igen_heatmap.png)

## 3. Solving per subpart and past-exam retrieval (11 AC exams)

![subpart](figures/10_subpart_solving.png)
![rag](figures/6_rag.png)

- Retrieving similar problems from past exams (BM25, Qwen embeddings, hybrid) or a mined cheat sheet changes
  scores by at most ±3 points for Kimi, GLM and Apertus. Gemma's retrieval runs are dominated by garbled runs
  (one BM25 repeat scored 9), so they show no reliable effect either way.
- One call per subpart instead of per problem is the largest gain for the weak models: Apertus 29 → 47,
  Gemma 77 → 88 (one repeat).

## Caveats

- **Stream cut-offs.** The SwissAI endpoints sometimes close a stream without a finish reason. The client now
  retries such calls (up to 2 times); 84 affected runs were redone (figure 5). Apertus and Gemma on the CSCS endpoint
  are cut at a fixed ~301 s; Apertus calls are not retried (a retry cannot help), so long Apertus answers are
  truncated in every experiment. This hurts "whole exam in one call" most.
- **Gemma 4 on the CSCS endpoint** produces degenerate output under load (~15-18% of calls retried as garbled). In the
  variants with tools it answers in nearly every run that its input is "corrupted" and rarely calls the tool
  (figure 8); passing the tools as prompt text instead of the native API did not help (8 exams: 18.1 vs 20.7 / 40.1 /
  29.3 native). Gemma's coding, generic-drawing and chemistry-drawing scores and its whole-exam score (301 s cap)
  should not be read as model ability; split by problem and page images (76) are the fair numbers. Gemma ran without
  a concurrency cap of its own (14 parallel requests per API key).
- **Repeats.** Kimi, gpt-oss and Gemma have 3 AC repeats, GLM and Apertus 2 in this round (an earlier third run
  used older code and is not included). Image-gen: 2 repeats.
- One image-gen answer (GLM, chem, exam 03, repeat 2) was too large for the grader at the default resolution and was
  graded at 80 dpi, as all answers of exam 06 are.
- Grades are from one LLM grader; 5 of 1,127 AC grades are missing (failed runs).
