from dataclasses import dataclass


@dataclass
class Prompt:
    system: str
    user: str
    additional: dict[str|str] = None

    def messages(self, user_content=None, **kwargs):
        if user_content is not None:
            user_content = user_content + [{"type": "text", "text": self.user.format(**kwargs)}]
        else:
            user_content = self.user.format(**kwargs)

        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": user_content}
        ]


class Prompts:
    TOC_EXTRACTION = Prompt(
        system="You are extracting structural information from an exam.",
        user="""List all top-level tasks and the pages they appear on.

Definition Top-Level Task: A numbered task (e.g. 1, 2, ... or Aufgabe 1, ... or Task 1, ...). Lettered subparts (e.g. 1a), 1b), ...) should NOT be considered separate tasks.

The "pages" attribute needs to contain all pages that contain information required for the task.
The pages you select need to contain all information required for the task.
Additionally, choose a name for each task. That name should allow an agent to find the task, and make it clear to a grader which task is being worked on. The name should include the task identifier (e.g. Task 1: ...)
""")

    TOC_FORMATTING = Prompt(
        system="You reformat information on the structure of an exam into valid json. Do not introduce new information that is not in the prompt.",
        user="""
Convert the exam information into valid json. Your output should be a json object of this structure:
```json
[
  {{
      "task_name": "task_number_and_name_1",
      "pages": [1, 2, 3]
  }},
  {{
      "task_name": "task_number_and_name_2",
      "pages": [3, 4]
  }},
  ...
]
```
""")

    TOC_EXTRACTION_AND_FORMATTING = Prompt(
        system="You are extracting structural information from an exam and create json output.",
        user="""
List all top-level tasks and the pages they appear on.

Definition Top-Level Task: A numbered task (e.g. 1, 2, ... or Aufgabe 1, ... or Task 1, ...). Lettered subparts (e.g. 1a), 1b), ...) should NOT be considered separate tasks.

The "pages" attribute needs to contain all pages that contain information required for the task.
The pages you select need to contain all information required for the task.
Additionally, choose a name for each task. That name should allow an agent to find the task, and make it clear to a grader which task is being worked on. The name should include the task identifier (e.g. Task 1: ...)

Your output should end with a json object of this structure:
```json
[
  {{
      "task_name": "task_number_and_name_1",
      "pages": [1, 2, 3]
  }},
  {{
      "task_name": "task_number_and_name_2",
      "pages": [3, 4]
  }},
  ...
]
```
"""
    )

    SINGLE_TASK_SOLUTION_REASONING = Prompt(
        system="You are an expert student taking a university chemistry exam.",
        user="""
Solve the task {task_name}. Only solve this task! Other tasks may appear on the same page, ignore them. You must attempt all calculations. Do not only describe how to solve it  - solve it. Reason through the questions first. 
""")


    # Per-subpart solving (RunConfig.solve_per_subpart): appended after the problem pages. A plain
    # string with {label} and {text}, not a Prompt (it is one content item, not a message).
    SUBPART_FOCUS = """The subpart you have to answer now, as printed in the exam (the pages above give the \
problem's introduction, data and figures):

{label}) {text}

Answer only this subpart; other subparts of the problem are answered separately."""

    # Per-subpart solving: appended to the formatting request of one subpart's answer.
    SUBPART_FORMATTING_NOTE = """
The solution above answers ONLY subpart {label}) of the problem. Under the task heading, write exactly one \
answer block that starts with **{label})**. Do not use any other subpart labels (a), b), c), ...) inside it: \
number internal items as (i), (ii), (iii) or use bullet points."""

    TASK_SOLUTION_FORMATTING = Prompt(
        system="You extract final answers (including derivations) from exam solutions. You never correct or calculate anything.",
        user="""
Exam solutions that you should format:
{solution}

Do NOT correct or calculate anything, even if something is missing in the solution. If the output contained content of the format ![...](file.png), keep them unchanged. These are image artifacts that were generated for the final markdown.

Write the final answers (including derivations) under a "## Final answers" heading, using this structure.
Text in <angle brackets> is a placeholder: replace it, and do not write the brackets or the placeholder words.

## Final answers

### <task number and name, e.g. "Aufgabe 2: Säure-Base-Gleichgewichte">

**<subtask label exactly as in the exam, e.g. "a)">** <answer with derivation>

**<next subtask label>** <answer with derivation>

Use the subtask labels from the exam. If the task has no subtasks, write the answer directly under the task heading, without labels.
This section should only contain valid markdown (PyPandoc, XeLatex, $ as math delimiters).
""")

    SOLVE_AND_FORMAT_ONESHOT = Prompt(
        system="You are an expert student taking a university chemistry exam.",
        user="""
Solve the provided exam. You must attempt all calculations. Do not only describe how to solve it  - solve it. Reason through the questions first. 

After you solved the tasks, write down the final answers (including derivations) in this format:

## Final answers

task_number_and_name_1

subtask_identifier: 
solution

subtask_identifier: 
solution
...

task_number_and_name_2
...

This section should only contain valid markdown (PyPandoc, XeLatex, $ as math delimiters). Correctly formatting the "## Final answers" is a prerequisite for getting any points on the exam.
""")


    GENERIC_RETRY_LOOP = Prompt(
        system="You are fixing LLM output so that it doesn't raise errors (such as compilation errors) when fed into a specified method.",
        user="""
I tried using your text for the following method:

{method_description}

All previous generated texts failed on the task with the errors shown above.
Reason about the problem first. Then, regenerate the text to fix the error. 
Your output should end on

## Retry
... your generated new text ...

so that the new text leads to a succesful method call.
""",
    additional={
        "retry_summary": """
=== Text Used {i}     ===
{text}
=== End Text Used {i} ===
=== Result of {i}     ===
{error}
=== End Result of {i} ===
"""}

    )


PROMPTS = Prompts()