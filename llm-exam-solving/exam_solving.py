import base64
import json
from multiprocessing.pool import ThreadPool
import os
from pathlib import Path
import re
import tempfile
import time
import traceback

from dotenv import load_dotenv
import openai
import pymupdf
import pypandoc

from think_splitter import ThinkSplitter

time_limit_suffix = '\n\n----------------\n Time Limit Exceeded. Interrupting task \n----------------\n\n'

def preprocess_pdf(pdf_path, out_dir, dpi=130):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pages = []
    with pymupdf.open(pdf_path) as doc:
        for i, page in enumerate(doc, 1):
            text = page.get_text("text", sort=True)
            img_path = out_dir / f"page_{i:03d}.png"
            page.get_pixmap(dpi=dpi).save(img_path)
            pages.append({"text": text, "image": str(img_path)})

    return pages

def build_pdf_content(pdf_pages, use_images=False, pages_subset=None):
    if pages_subset is None:
        pages_subset = [i for i in range(1, len(pdf_pages)+1)]
    content = []
    for i, page in enumerate(pdf_pages, 1):
        if i not in pages_subset:
            continue
        content.append({"type": "text", "text": f"--- Start of Page {i} ---\n {page['text']}"})
        if use_images:
            with open(page['image'], 'rb') as f:
                b64 = base64.b64encode(f.read()).decode()
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})

        content.append({"type": "text", "text": f"--- End of Page {i} ---\n {page['text']}"})

    return content

def stream_query(client, query, model, thinking_stream=None, response_stream=None, timeout=1e9, **kwargs):
    stream = client.chat.completions.create(
        messages=query,
        stream=True,
        model=model,
        **kwargs
    )

    response = ''
    splitter = ThinkSplitter()
    thinking_text, response = '', ''

    def emit(th, ct):
        nonlocal thinking_text, response
        if th:
            thinking_text += th
            if thinking_stream is not None:
                thinking_stream.write(th); thinking_stream.flush()
        if ct:
            response += ct
            if response_stream is not None:
                response_stream.write(ct); response_stream.flush()

    t0 = time.time()

    try:
        for chunk in stream:
            t = time.time()
            if t-t0 > timeout:
                response += time_limit_suffix
                break
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            thinking = getattr(delta, 'reasoning', None) or getattr(delta, 'reasoning_content', None)
            if thinking:
                emit(thinking, "")
                
            if delta.content:
                emit(*splitter.feed(delta.content))
    finally:
        emit(*splitter.flush())
        stream.close()

    return response


def extract_info(pdf_pages, client, model_id, out_dir):
    pdf_content = build_pdf_content(pdf_pages, use_images=False)
    system_prompt = f"""
You are extracting structural information from an exam.
"""
    user_prompt = f"""
List all top-level tasks and the pages they appear on.

Definition Top-Level Task: A numbered task (e.g. 1, 2, ... or Aufgabe 1, ... or Task 1, ...). Lettered subparts (e.g. 1a), 1b), ...) should NOT be considered separate tasks.

The "pages" attribute needs to contain all pages that contain information required for the task.
The pages you select need to contain all information required for the task.
Additionally, choose a name for each task. That name should allow an agent to find the task, and make it clear to a grader which task is being worked on. The name should include the task identifier (e.g. Task 1: ...)
"""

    system_prompt_formatting = "You reformat information on the structure of an exam into valid json. Do not introduce new information that is not in the prompt."
    user_prompt_formatting = f"""
Convert the exam information into valid json. Your output should be a json object of this structure:
```json
[
  {{
      "task_name": "task_name_1",
      "pages": [1, 2, 3]
  }},
  {{
      "task_name": "task_name_2",
      "pages": [3, 4]
  }},
  ...
]
```
"""
    user_content = pdf_content + [{"type": "text", "text": user_prompt}]

    query = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content}
    ] 

    with open(f'{out_dir}/info_extraction_thinking.txt', 'w') as f_thinking, open(f'{out_dir}/info_extraction_response.txt', 'w') as f_response:
        out = stream_query(client, query, model_id, thinking_stream=f_thinking, response_stream=f_response)

    query = [
        {"role": "system", "content": system_prompt_formatting},
        {"role": "user", "content": [
            {"type": "text", "text": f"------ Exam Information ----\n{out}\n"},
            {"type": "text", "text": user_prompt_formatting}
        ]}
    ]

    with open(f'{out_dir}/info_extraction_format_thinking.txt', 'w') as f_thinking, open(f'{out_dir}/info_extraction_format_response.txt', 'w') as f_response:
        out = stream_query(client, query, model_id, thinking_stream=f_thinking, response_stream=f_response)

    pattern = re.compile(r'(?:.*?)```(?:json)?\s*(.*?)\n?```$', re.DOTALL)
    m = pattern.match(out)
    if m:
        out = m.group(1)

    info = json.loads(out)

    return info

def solve_single_task(pdf_pages, task_info, task_idx, client, model_id, out_dir, timeout=360):
    system_prompt = f"""
You are an expert student taking a university chemistry exam.
"""

    task_name = task_info['task_name']
    task_pages = task_info['pages']

    task = f"""
Solve the task {task_name}. You must attempt all calculations. Do not only describe how to solve it  - solve it. Reason through the questions first, but briefly. 
"""

    output_formatting_task = f"""
Write down the final answers in this form:

## Final answers
- subpart-identifier-1: ...
- subpart-identifier-2: ...
...

This section should only contain valid markdown (PyPandoc, XeLatex, $ as math delimiters).
"""

    pdf_content = build_pdf_content(pdf_pages, use_images=False, pages_subset=task_pages)

    user_content = pdf_content + [{"type": "text", "text": task}]

    query = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content}
    ] 

    thinking_file = f'{out_dir}/task_{task_idx:02d}_solving_thinking.txt'
    response_file = f'{out_dir}/task_{task_idx:02d}_solving_response.txt'
    t0 = time.time()
    with open(thinking_file, 'w') as f_thinking, open(response_file, 'w') as f_response:
        out = stream_query(client, query, model_id, thinking_stream=f_thinking, response_stream=f_response, timeout=timeout, reasoning_effort='low')

    if len(out)==0 or 'Time Limit Exceeded' in out:
        print(f'Model did not finalize task {task_idx}, passing thinking trace to formatting model.')
        with open(thinking_file, 'r') as f:
            out = f'''
=== Thinking Trace ===\n {f.read()}\n === End of Thinking Trace === \n\n
=== Model Output (Potentially Missing or Incomplete) ===\n{out}\n === End of Model Output === \n\n'''

    thinking_file = f'{out_dir}/task_{task_idx:02d}_formatting_thinking.txt'
    response_file = f'{out_dir}/task_{task_idx:02d}_formatting_response.txt'

    query = [
        {"role": "system", "content": "You extract final answers (including derivations) from exam solutions. You never correct or calculate anything."},
        {"role": "user", "content": [
            {"type": "text", "text": f"This is the exam solution:\n{out}"},
            {"type": "text", "text": output_formatting_task}
        ]}
    ]


    with open(thinking_file, 'w') as f_thinking, open(response_file, 'w') as f_response:
        out = stream_query(client, query, model_id, thinking_stream=f_thinking, response_stream=f_response, timeout=timeout, reasoning_effort='low')


    dt =  time.time() - t0
    
    if 'Time Limit Exceeded' in out:
        print(f'Task {task_idx} failed due to time limit after {dt:.1f} s')
    else:
        print(f'Task {task_idx} completed after {dt:.1f} s')
    out_results = out.split('## Final answers')[-1]

    return out_results



def solve_full_exam(exam_pdf, client, model_id, out_dir):
    pdf_pages = preprocess_pdf(exam_pdf, out_dir)
    exam_info = extract_info(pdf_pages, client, model_id, out_dir)

    task_results = [None for _ in range(len(exam_info))]

    def do_task(args):
        task_idx, task = args
        task_results[task_idx] = solve_single_task(pdf_pages, task, task_idx, client, model_id, out_dir)

    with ThreadPool(8) as pool:
        pool.map(
            do_task,
            enumerate(exam_info)
        )


    task_results = [f'\n\n## {task["task_name"]}:\n{result}' for task, result in zip(exam_info, task_results)]

    full_results = '\n'.join(task_results)

    with open(f'{out_dir}/full_result.md', 'w') as f:
        f.write(full_results)

    # with open(f'{out_dir}/full_result.md', 'r') as f:
    #     full_results = f.read()

    cb = lambda text: markdown_to_pdf(text, f'{out_dir}/full_result.pdf')

    pdf_conversion_folder = Path(f'{out_dir}/pdf_conversion')
    pdf_conversion_folder.mkdir(exist_ok=True)
    retry_on_exception(cb, 'Markdown to PDF conversion with pypandoc.convert_text', full_results, client, model_id, pdf_conversion_folder)

    # markdown_to_pdf(full_results, f'{out_dir}/full_result.pdf')
    

def retry_on_exception(method, method_description, text, client, model_id, out_dir, n_retries=5):

    system_prompt = f'''
You are fixing LLM output so that it doesn't raise errors (such as compilation errors) when fed into a specified method.
'''

    user_prompt = f'''
I tried using your text for the following method:

{method_description}

All previous generated texts failed on the task with the errors shown above.
Reason about the problem first. Then, regenerate the text to fix the error. 
Your output should end on

## Retry
... new text ...

so that the new text leads to a succesful method call.
'''

    output_history = []

    for i in range(n_retries+1):
        try:
            method(text)
            break
        except Exception as exc:
            if i==n_retries:
                raise RuntimeError(f'Executing {method_description} failed on last retry') from exc

            output_history.append(
                {
                    "type": "text", "text": f"""
=== Text Used {i}     ===
{text}
=== End Text Used {i} ===
=== Result of {i}     ===
{traceback.format_exc()}
=== End Result of {i} ===
"""
                }
            )

        user_content = output_history + [
            {'type': 'text', 'text': user_prompt}
        ]

        query = [
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_content}
        ]

        thinking_file = Path(out_dir) / f'retry_{i:02d}_thinking.txt'
        response_file = Path(out_dir) / f'retry_{i:02d}_response.txt'

        print(f'Executing "{method_description}" failed, retrying...')
        with open(thinking_file, 'w') as f_thinking, open(response_file, 'w') as f_response:
            answer = stream_query(client, query, model_id, thinking_stream=f_thinking, response_stream=f_response, timeout=300)

        

        text = answer.split('## Retry')[-1].strip()




def markdown_to_pdf(md_text, out_file):
    LATEX_HEADER = r'''
\usepackage[version=4]{mhchem}
\usepackage{siunitx}
''' 
    with tempfile.NamedTemporaryFile('w', suffix='.tex', delete=False) as f:
        f.write(LATEX_HEADER)
    pypandoc.convert_text(
        md_text, to='pdf', format='markdown+tex_math_single_backslash',
        outputfile=out_file,
        extra_args=['--pdf-engine=xelatex', '-V', 'geometry:margin=2cm',
                    f'--include-in-header={f.name}'],
    )




def main():
    load_dotenv()
    client = openai.Client(
        api_key=os.environ["SWISSAI_RESEARCH_API_KEY"],
        base_url = "https://api.swissai.svc.cscs.ch/v1"
    )

    model_ids = {
        'kimi': 'CSCS-Inference/moonshotai/Kimi-K2.7-Code',
        'apertus': 'CSCS-Inference/swiss-ai/Apertus-v1.5-70B-thinking',
        'gemma': 'CSCS-Inference/google/gemma-4-31B-it',
        'nemotron': 'CSCS-Inference/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16',
        'glm': 'CSCS-Inference/zai-org/GLM-5.2',

    }

    model_name = 'apertus'
    model_id = model_ids[model_name]
    output_dir = f'out/{model_name}'
    solve_full_exam('exam_ac_praktikum.pdf', client, model_id, output_dir)

if __name__=='__main__':
    main()
    

    