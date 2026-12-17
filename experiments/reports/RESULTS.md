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
| GLM 5.3 Flash | 3 | 90.0 (0.5) | 92.5 (0.5) | 92.3 (0.8) | 90.7 (1.8) |
| gpt-oss-120b | 3 | 77.2 (3.2) | 84.0 (0.7) | - | 81.8 (2.3) |
| Gemma 4 31B | 3 | 31.3 (17.3)* | 76.3 (5.4) | 75.7 (2.2) | 26.9 (8.2)* |
| Apertus 1.5 70B | 3 | 11.6 (8.7) | 27.1 (3.6) | 18.1 (3.9) | 21.5 (3.5) |

\* not a measure of the model, see caveats.

- Splitting the exam into one call per problem helps every model except Kimi, which is already at its ceiling.
- The Python tool never helps: −0.5 to −2.2 points for Kimi, GLM and gpt-oss, −5.6 for Apertus. These exams need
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

- A drawing tool adds about 40 points for Kimi and GLM. The chemistry tool (ocdraw: structures, Newman and chair
  projections, Hückel MO diagrams) adds a few more for Kimi (+4) and GLM (+2) on average.
- Without a tool the strong models still earn ~40%: tasks that can be answered in text (names, R/S labels,
  calculations) and text-art diagrams (MO energy levels) that the visual grader accepts. Structural formulas
  score 0-1 without a tool and 87-100 with one (figure 3).
- Apertus and Gemma stay below 20 on every exam with any tool. Gemma's tool variants are not usable (caveats).

![per exam](figures/3_igen_per_exam.png)

**Showcase tasks** (figure 11, images in [`../figures/examples/`](../figures/examples/)):

- *Kimi, ring conformations, Aufgabe 16 b (double Newman projections, 12 points).* With the generic tool Kimi
  spent all 7 tool turns computing chair coordinates in numpy and never drew a projection: 0% in both repeats.
  With the chemistry tool it called `od.double_newman(...)` once and scored 92%.
- *Apertus, MO diagrams, Aufgabe 7 (benzene π orbitals, 6 points).* Without a tool or with the generic tool Apertus
  wrote a prose list of orbitals with the wrong ordering: 0% in both repeats. With the chemistry tool,
  `od.huckel(6, cyclic=True, electrons=6)` gives the textbook diagram: 100%. The tool does the chemistry here;
  the model only has to pick the right call. In repeat 1 Apertus drew an open-chain (hexatriene) diagram instead,
  which is wrong for benzene but was also given full marks: a grader blind spot.

![examples](figures/11_igen_examples.png)

## 3. Solving per subpart and past-exam retrieval (11 AC exams)

![subpart](figures/10_subpart_solving.png)
![rag](figures/6_rag.png)

- Rubric scores (figure 12, paired with no retrieval on the same exam and repeat, 95% bootstrap CI over 11 exams):
  no retrieval setup has an interval that excludes zero. Kimi and GLM change by -0.2 to +1.4.
- For Apertus per subpart, BM25 past exams (+3.4), cheat sheet with Qwen (+2.8) and cheat sheet with BM25 (+2.1)
  are positive in both repeats; hybrid (+1.3) and Qwen past exams (-0.5) are not. Hybrid is not better than BM25
  in any setup (it was only run here). The per-exam noise between two identical no-retrieval runs is ±10 points,
  so 11 exams × 2 repeats cannot resolve effects of 2-3 points.
- Judged pairwise instead of by rubric (figure 13): GLM compared Apertus answers with and without retrieved
  cheat-sheet entries on 30 subparts × 3 seeds, blind to which answer had context. The cheat sheet was better in
  45, tied in 24, worse in 21 of 90 pairs (net positive on 18 of 30 subparts, negative on 6); an oracle hint written
  from the master answer reached 60 / 11 / 19. Caveats: only subparts where the gate found an entry were tested,
  and there was no placebo arm (an irrelevant entry), so judge preference for longer or more confident answers is
  not ruled out.
- Gemma's retrieval runs are dominated by garbled runs (one BM25 repeat scored 9) and are left out.
- One call per subpart instead of per problem is the largest gain for the weak models: Apertus 29 → 47,
  Gemma 77 → 88 (one repeat).

![retrieval effect](figures/12_retrieval_effect.png)
![judged](figures/13_sheet_judged.png)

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
- **Repeats.** Every model has 3 AC repeats, all with the current code (the GLM and Apertus third repeat was
  redone on 14 Dec; an earlier November run used older code without retries and is not included). Image-gen: 2 repeats.
- One image-gen answer (GLM, chem, exam 03, repeat 2) was too large for the grader at the default resolution and was
  graded at 80 dpi, as all answers of exam 06 are.
- Grades are from one LLM grader; 5 of 1,127 AC grades are missing (failed runs).
