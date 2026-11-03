# Key Deliverables

## Automatic Rubric Generation
- Aside of the rubric, should extract info cards on exams
  - e.g. give different tasks in exam labels (graphical task, computational task, or even more finetuned)
  - should create "datasets" for different categories (e.g. an index of which exams / tasks from that exam have graphical content)

## Automated Evaluation Pipeline
- Should allow batch calling (with retry logic and with some sort of scheduling that respects the <15 calls per minute)
- should allow evaluation on specific "datasets" (e.g. evaluate answers on "Graphical Tasks" only)
    - I think it's easiest for us if we do both exam solving and exam scoring on full exams, always
    - The "evaluation on specific datasets" can mean to simply restrict a metric to the exam/task results of the specific "dataset" as a sort of postprocessing (e.g. just reading the specific scores from the output generated from full exam scoring)
- Key Metrics:
    - Robustness (requires the exam solving algorithm to generate multiple samples per exam)
    - Score per domain
    - Exam Scoring

## General Fixes
- Check how models currently can and cannot handle image input

## Full Baseline Results
- Requires batch processing (with retry logic and some sort of scheduling that respects the call limit)
- pure baseline: single-shot full pdf to full pdf
- tweaked baseline: our current split-by-tasks, individual pdf generation for split tasks then fuse pdf logic

## Initial Harness - Code Execution and Graphics Handling
- ToDo: Think on how to do that :)
