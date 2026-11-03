import base64
import json
from multiprocessing.pool import ThreadPool
from pathlib import Path
import re
import tempfile
import traceback

import pymupdf
import pypandoc

from prompts.prompts import PROMPTS
from streaming_client import StreamingClient
from utils import RunConfig, RunLog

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

        content.append({"type": "text", "text": f"--- End of Page {i} ---\n"})

    return content

def retry_loop(method, method_explanation, text, client: StreamingClient, config: RunConfig, n_retries=3, run_log: RunLog=None, stage_name=None):

    output_history = []

    for i in range(n_retries+1):
        try:
            return method(text)
        except Exception as exc:
            if i==n_retries:
                raise RuntimeError(f'Executing method failed on last retry') from exc

            output_history.append({"type": "text", "text": PROMPTS.GENERIC_RETRY_LOOP.additional['retry_summary'].format(i=i,text=text,error=traceback.format_exc())})

        messages = PROMPTS.GENERIC_RETRY_LOOP.messages(user_content=output_history, method_description=method_explanation)

        client_response = client.stream_query(config.model, messages, timeout=300, run_log=run_log, stage_name=f'{stage_name}_retry_{i+1}')
        answer = client_response.response
        text = answer.split('## Retry')[-1].strip()





def parse_json(initial_gen: str, client: StreamingClient, config: RunConfig, run_log: RunLog, stage_name: str):
    json_regex = r'(?:.*?)```(?:json)?\s*(.*?)\n?```$'
    def parse_callback(json_str: str):
        pattern = re.compile(json_regex, re.DOTALL)
        m = pattern.match(json_str)
        if m:
            json_str = m.group(1)

        json_obj = json.loads(json_str)

        return json_obj

    return retry_loop(parse_callback, f"Parse json using the regex {json_regex}",
               initial_gen, client, config, run_log=run_log, stage_name=stage_name)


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
    



def toc_extraction(pdf_pages, client: StreamingClient, config: RunConfig, run_log: RunLog):
    pdf_content = build_pdf_content(pdf_pages, use_images=False)

    messages = PROMPTS.TOC_EXTRACTION.messages(user_content=pdf_content)
    stage_name = 'toc_extraction'

    client_response = client.stream_query(config.model, messages, stage_name=stage_name, run_log=run_log)

    out = client_response.response

    return out


def toc_formatting(toc_raw: str, client: StreamingClient, config: RunConfig, run_log: RunLog):
    toc_content = [{"type": "text", "text": f"------ Exam Information ----\n{toc_raw}\n"}]

    messages = PROMPTS.TOC_FORMATTING.messages(user_content=toc_content)
    client_response = client.stream_query(config.model, messages, run_log=run_log, stage_name='toc_formatting')

    return parse_json(client_response.response, client, config, run_log=run_log, stage_name='toc_formatting')
    

def solve(pages, task, task_idx: int, client: StreamingClient, config: RunConfig, run_log: RunLog):
    task_name = task['task_name']
    task_page_numbers = task['pages']
    task_pages = build_pdf_content(pages, use_images=config.use_images, pages_subset=task_page_numbers)

    messages = PROMPTS.SINGLE_TASK_SOLUTION_REASONING.messages(task_pages, task_name=task_name)

    client_response = client.stream_query(config.model, messages, timeout=360, run_log=run_log, stage_name=f'task_solving_{task_idx:02d}')

    out = client_response.response

    if len(out)==0 or client_response.finish_reason=='timeout':
        out = f'Thinking Trace:\n {client_response.thinking}\n\n Model output (might be missing or incomplete):\n {client_response.response}'

    return out


def format_answers(solution, task_idx: int, client: StreamingClient, config: RunConfig, run_log: RunLog):
    messages = PROMPTS.TASK_SOLUTION_FORMATTING.messages(solution=solution)
    client_response = client.stream_query(config.model, messages, timeout=300, run_log=run_log, stage_name=f'solution_formatting_{task_idx:02d}')

    out_results = client_response.response.split('## Final answers')[-1]

    return out_results

def solve_and_format(pages, client: StreamingClient, config: RunConfig, run_log: RunLog):
    pages_content = build_pdf_content(pages, use_images=config.use_images)

    messages = PROMPTS.SOLVE_AND_FORMAT_ONESHOT.messages(user_content=pages_content)

    client_response = client.stream_query(config.model, messages, timeout=600, run_log=run_log, stage_name='solving_and_formatting')

    out_results = client_response.response.split('## Final answers')[-1]
    return out_results

def pdf_formatting(solution, out_file, task_idx, client: StreamingClient, config: RunConfig, run_log: RunLog):
    def pdf_formatting_callback(text):
        markdown_to_pdf(text, out_file)
        return out_file

    if task_idx is not None:
        stage_name = f'pdf_formatting_{task_idx:02d}'
    else:
        stage_name = 'pdf_formatting'
    return retry_loop(pdf_formatting_callback, 'Markdown to PDF conversion with pypandoc.convert_text', solution, client, config, run_log=run_log, stage_name=stage_name)


def merge_pdfs(single_pdfs, out_file):
    out = pymupdf.open()

    for pdf in single_pdfs:
        if pdf is None:
            continue
        with pymupdf.open(pdf) as doc:
            out.insert_pdf(doc)
    out.save(out_file)



def basic_pipeline(exam_pdf):
    pages = preprocess_pdf(exam_pdf)
    solution = solve_and_format(pages)
    pdf_out = pdf_formatting(solution)

    return pdf_out

def split_tasks_pipeline(exam_pdf, out_dir, client: StreamingClient, config: RunConfig, run_log: RunLog):
    pages = preprocess_pdf(exam_pdf, f'{out_dir}/images')

    toc_raw = toc_extraction(pages, client, config, run_log)
    toc = toc_formatting(toc_raw, client, config, run_log)

    def solve_single(args):
        task_idx, task = args
        try:
            solution = solve(pages, task, task_idx, client, config, run_log)
            answers = format_answers(solution, task_idx, client, config, run_log)
            pdf = pdf_formatting(answers, f'{out_dir}/subtask_pdfs/task_{task_idx:02d}.pdf', task_idx, client, config, run_log)
            return pdf

        except Exception as e:
            run_log.event(kind='task_failed', stage_name=f'task_solving_{task_idx:02d}', error=f'{e}')
            return None


    with ThreadPool(5) as pool:
        single_pdfs = pool.map(solve_single, enumerate(toc))

    pdf_out = merge_pdfs(single_pdfs, f'{out_dir}/final_solution.pdf')

    return pdf_out
