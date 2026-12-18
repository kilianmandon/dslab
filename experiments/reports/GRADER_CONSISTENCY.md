# Grader consistency

Repeated gradings of the same answers with identical requests (report Section 5.4).

## consist1: 28 answers, graded 3 more times

Created with `utils/grader_consistency.py` (sample: `command_line_scoring/runs_consist1_sample.json`).

28 answers, 0 gradings missing, 0 answers with non-identical requests

| group | answers | criteria | all gradings equal % | pairwise equal % | SD of score (points) | median max-min | largest max-min | new mean - original |
|---|---|---|---|---|---|---|---|---|
| all | 28 | 1899 | 86.4 | 90.7 | 7.24 | 2.6 | 42.2 | +1.5 |
| ac | 15 | 754 | 88.6 | 92.2 | 1.66 | 2.5 | 6.6 | -0.6 |
| igen | 13 | 1145 | 84.9 | 89.7 | 10.48 | 2.6 | 42.2 | +3.9 |
| Kimi-K3.1-Pro | 7 | 443 | 85.6 | 90.1 | 11.14 | 1.9 | 42.2 | +2.5 |
| GLM-5.3-Flash | 7 | 554 | 78.5 | 85.3 | 9.00 | 6.2 | 41.3 | +6.0 |
| gpt-oss-120b | 3 | 162 | 87.7 | 91.6 | 2.71 | 4.7 | 6.6 | -0.4 |
| gemma-4-31B-it | 5 | 309 | 91.3 | 94.2 | 1.02 | 2.5 | 2.6 | -1.5 |
| Apertus-v1.5-70B-thinking | 6 | 431 | 93.3 | 95.5 | 0.93 | 1.7 | 2.9 | -1.4 |
| score < 30 | 7 | 553 | 94.8 | 96.5 | 0.90 | 1.6 | 2.9 | -1.4 |
| score 30-80 | 8 | 500 | 71.6 | 80.8 | 13.24 | 8.7 | 42.2 | +5.4 |
| score >= 80 | 13 | 846 | 89.6 | 92.8 | 2.16 | 2.6 | 9.9 | +0.7 |

| answer | exam | model | variant | original | regrades |
|---|---|---|---|---|---|
| ffdf004cf8 | ac_praktikum_2022_S | Kimi-K3.1-Pro | basic | 100.0 | 98.1 / 100.0 / 100.0 |
| e7cdc264c7 | ac_praktikum_2012_S | Kimi-K3.1-Pro | coding | 91.1 | 91.8 / 91.8 / 90.4 |
| d89af5d025 | ac_praktikum_2019_W | Kimi-K3.1-Pro | images | 96.7 | 95.9 / 95.9 / 96.7 |
| 423eaa4705 | ac_praktikum_2010_W | GLM-5.3-Flash | basic | 91.2 | 90.6 / 89.4 / 92.5 |
| e5ddccbef0 | ac_praktikum_2017_W | GLM-5.3-Flash | coding | 89.8 | 88.2 / 92.9 / 89.8 |
| 3722ed48e4 | ac_praktikum_2018_S | GLM-5.3-Flash | images | 91.3 | 93.2 / 91.3 / 91.3 |
| 2d43c08af3 | ac_praktikum_2014_S | gpt-oss-120b | superbasic | 56.2 | 56.2 / 49.6 / 56.2 |
| 0cd4f1efb4 | ac_praktikum_2012_S | gpt-oss-120b | basic | 88.4 | 89.7 / 87.0 / 88.4 |
| a8f1e0a48f | ac_praktikum_2011_W | gpt-oss-120b | coding | 88.5 | 87.0 / 90.1 / 91.7 |
| ea75501dce | ac_praktikum_2017_S | gemma-4-31B-it | basic | 77.3 | 72.0 / 72.0 / 72.0 |
| 66fb484060 | ac_praktikum_2023_W | gemma-4-31B-it | images | 90.7 | 91.5 / 90.7 / 89.0 |
| 926da90d98 | ac_praktikum_2019_S | gemma-4-31B-it | basic | 72.5 | 71.7 / 70.0 / 72.5 |
| f2f9c92f45 | ac_praktikum_2013_W | Apertus-v1.5-70B-thinking | coding | 31.0 | 30.2 / 31.0 / 32.5 |
| 03c5e8fb46 | ac_praktikum_2017_W | Apertus-v1.5-70B-thinking | images | 13.4 | 14.2 / 12.6 / 13.4 |
| 9cd777566f | ac_praktikum_2018_S | Apertus-v1.5-70B-thinking | basic | 26.2 | 27.2 / 25.2 / 24.3 |
| fe8c273442 | image_gen_01_strukturformeln | Kimi-K3.1-Pro | imggen | 100.0 | 100.0 / 100.0 / 100.0 |
| 7bca62cc02 | image_gen_07_resonanz_aromatizitaet | Kimi-K3.1-Pro | noimg | 25.5 | 20.5 / 62.7 / 23.0 |
| bde168d9eb | image_gen_02_isomere_funktionelle_gruppen | Kimi-K3.1-Pro | chem | 100.0 | 99.3 / 99.3 / 96.7 |
| 2d904ad313 | image_gen_04_symmetrie_topizitaet | Kimi-K3.1-Pro | imggen | 68.3 | 68.3 / 98.4 / 68.3 |
| bd41bbd675 | image_gen_01_strukturformeln | GLM-5.3-Flash | chem | 93.8 | 92.4 / 96.5 / 98.6 |
| f7c335a4c2 | image_gen_02_isomere_funktionelle_gruppen | GLM-5.3-Flash | noimg | 52.6 | 59.5 / 63.2 / 52.3 |
| 75c7759a89 | image_gen_05_konformation_offenkettig | GLM-5.3-Flash | imggen | 73.9 | 77.6 / 79.8 / 87.5 |
| 4279485ee4 | image_gen_03_stereochemie | GLM-5.3-Flash | noimg | 36.6 | 78.6 / 37.3 / 71.7 |
| bb47ad0425 | image_gen_08_mo_diagramme | Apertus-v1.5-70B-thinking | imggen | 15.4 | 9.2 / 8.7 / 8.7 |
| 3598adb48c | image_gen_04_symmetrie_topizitaet | Apertus-v1.5-70B-thinking | noimg | 3.2 | 3.2 / 3.2 / 3.2 |
| bfdc829e3e | image_gen_01_strukturformeln | Apertus-v1.5-70B-thinking | chem | 4.2 | 3.5 / 2.4 / 1.7 |
| 8b5ba3e87c | image_gen_01_strukturformeln | gemma-4-31B-it | noimg | 0.0 | 0.0 / 0.0 / 0.7 |
| 45d80251ee | image_gen_05_konformation_offenkettig | gemma-4-31B-it | noimg | 16.0 | 15.4 / 13.5 / 16.0 |

## drawing3: all Kimi and GLM answers on the drawing exams, graded 2 more times

Created with `utils/regrade_drawing.py`. Original = the grading used in the main results.

108 answers, 2 gradings missing

| model | setting | answers | original | regrade 1 | regrade 2 | mean of all | median per answer | pairwise equal % | SD per grading | median range | range > 20 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Kimi-K3.1-Pro | noimg | 18/18 | 43.8 | 36.0 | 43.1 | 41.0 | 40.0 | 84.3 | 15.1 | 11.1 | 7 |
| Kimi-K3.1-Pro | imggen | 18/18 | 82.6 | 83.7 | 85.2 | 83.8 | 83.0 | 89.4 | 6.3 | 4.8 | 2 |
| Kimi-K3.1-Pro | chem | 18/18 | 86.4 | 87.8 | 87.3 | 87.1 | 87.3 | 92.9 | 2.9 | 2.4 | 0 |
| GLM-5.3-Flash | noimg | 18/18 | 40.9 | 42.5 | 56.0 | 46.5 | 40.4 | 75.7 | 24.0 | 15.9 | 9 |
| GLM-5.3-Flash | imggen | 18/18 | 82.2 | 83.0 | 82.9 | 82.7 | 82.3 | 88.7 | 3.8 | 5.5 | 0 |
| GLM-5.3-Flash | chem | 17/18 | 84.2 | 85.1 | 85.2 | 84.8 | 84.9 | 90.9 | 2.4 | 4.1 | 0 |

| exam | model | setting | run | original / regrades |
|---|---|---|---|---|
| image_gen_01_strukturformeln | GLM-5.3-Flash | noimg | r1 | 0.0 / 0.0 / 99.3 |
| image_gen_01_strukturformeln | GLM-5.3-Flash | noimg | r2 | 0.0 / 0.0 / 96.5 |
| image_gen_08_mo_diagramme | Kimi-K3.1-Pro | noimg | r1 | 99.0 / 20.8 / 91.5 |
| image_gen_07_resonanz_aromatizitaet | GLM-5.3-Flash | noimg | r2 | 19.3 / 19.9 / 77.6 |
| image_gen_04_symmetrie_topizitaet | GLM-5.3-Flash | noimg | r1 | 57.9 / 4.8 / 52.4 |
| image_gen_05_konformation_offenkettig | GLM-5.3-Flash | noimg | r1 | 21.2 / 65.7 / 31.1 |
| image_gen_04_symmetrie_topizitaet | Kimi-K3.1-Pro | noimg | r1 | 12.7 / 31.7 / 55.6 |
| image_gen_07_resonanz_aromatizitaet | Kimi-K3.1-Pro | noimg | r2 | 25.5 / 20.5 / 62.7 |
| image_gen_03_stereochemie | GLM-5.3-Flash | noimg | r1 | 36.6 / 78.6 / 37.3 |
| image_gen_08_mo_diagramme | GLM-5.3-Flash | noimg | r1 | 20.8 / 17.2 / 53.8 |
| image_gen_03_stereochemie | Kimi-K3.1-Pro | noimg | r1 | 71.7 / 84.8 / 48.1 |
| image_gen_02_isomere_funktionelle_gruppen | Kimi-K3.1-Pro | noimg | r2 | 94.1 / 61.2 / 63.2 |
| image_gen_04_symmetrie_topizitaet | Kimi-K3.1-Pro | imggen | r1 | 68.3 / 68.3 / 98.4 |
| image_gen_02_isomere_funktionelle_gruppen | GLM-5.3-Flash | noimg | r1 | 79.6 / 61.5 / 51.3 |
| image_gen_04_symmetrie_topizitaet | Kimi-K3.1-Pro | noimg | r2 | 32.5 / 6.3 / 6.3 |
| image_gen_06_konformation_ringe | Kimi-K3.1-Pro | imggen | r1 | 48.7 / 72.9 / 49.4 |
| image_gen_08_mo_diagramme | Kimi-K3.1-Pro | noimg | r2 | 17.7 / 23.8 / 41.8 |
| image_gen_04_symmetrie_topizitaet | GLM-5.3-Flash | noimg | r2 | 61.1 / 81.0 / 60.3 |
| image_gen_02_isomere_funktionelle_gruppen | Kimi-K3.1-Pro | imggen | r1 | 95.4 / 78.3 / 97.4 |
| image_gen_07_resonanz_aromatizitaet | Kimi-K3.1-Pro | chem | r1 | 64.6 / 74.5 / 78.3 |
| image_gen_05_konformation_offenkettig | Kimi-K3.1-Pro | noimg | r1 | 37.8 / 24.7 / 24.4 |
| image_gen_06_konformation_ringe | GLM-5.3-Flash | imggen | r1 | 70.3 / 83.5 / 70.1 |
| image_gen_07_resonanz_aromatizitaet | Kimi-K3.1-Pro | noimg | r1 | 26.7 / 20.5 / 14.3 |
| image_gen_05_konformation_offenkettig | GLM-5.3-Flash | noimg | r2 | 67.6 / 56.4 / 63.1 |
| image_gen_07_resonanz_aromatizitaet | Kimi-K3.1-Pro | imggen | r1 | 85.1 / 76.4 / 73.9 |
