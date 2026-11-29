import base64
import json
import mimetypes
from multiprocessing.pool import ThreadPool
from pathlib import Path
import re
import tempfile
import threading
import traceback

import pymupdf
import pypandoc
from pdf_rendering import markdown_to_pdf_chromium

from code_execution import ALL_TOOLS, query_with_tool_calls_loop, stream_with_recovery
from prompts.prompts import PROMPTS
from streaming_client import CallResult, StreamingClient
from utils import RunConfig, RunLog
# BEGIN past-exams feature: RAG context helpers.
# Legacy "task" here means a whole problem (1); our task means a subpart (1a).
from past_exams_rag import load_rag_pack, problem_reference_content
# END past-exams feature.

from playwright.sync_api import sync_playwright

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

        client_response = stream_with_recovery(client, config, messages, stage_name=f'{stage_name}_retry_{i+1}', run_log=run_log, timeout=1200)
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
    pdf_content = build_pdf_content(pdf_pages, use_images=config.use_images)

    messages = PROMPTS.TOC_EXTRACTION.messages(user_content=pdf_content)
    stage_name = 'toc_extraction'

    client_response = stream_with_recovery(client, config, messages, stage_name, run_log, timeout=600)
    out = client_response.response

    return out


def toc_formatting(toc_raw: str, client: StreamingClient, config: RunConfig, run_log: RunLog):
    toc_content = [{"type": "text", "text": f"------ Exam Information ----\n{toc_raw}\n"}]

    messages = PROMPTS.TOC_FORMATTING.messages(user_content=toc_content)
    client_response = stream_with_recovery(client, config, messages, stage_name='toc_formatting', run_log=run_log, timeout=600)

    toc_json = parse_json(client_response.response, client, config, run_log=run_log, stage_name='toc_formatting')
    run_log.event('log', stage_name='toc_result', toc=toc_json)

    return toc_json

def toc_extraction_and_formatting(pdf_pages, client: StreamingClient, config: RunConfig, run_log: RunLog):
    pdf_content = build_pdf_content(pdf_pages, use_images=config.use_images)

    messages = PROMPTS.TOC_EXTRACTION_AND_FORMATTING.messages(user_content=pdf_content)
    stage_name = 'toc_extraction_formatting'

    client_response = stream_with_recovery(client, config, messages, stage_name, run_log, timeout=600)

    toc_json = parse_json(client_response.response, client, config, run_log=run_log, stage_name='toc_formatting')

    run_log.event('log', stage_name='toc_result', toc=toc_json)

    return toc_json




    

def solve(pages, task, task_idx: int, client: StreamingClient, config: RunConfig, run_log: RunLog, out_dir):
    task_name = task['task_name']
    task_page_numbers = task['pages']
    task_pages = build_pdf_content(pages, use_images=config.use_images, pages_subset=task_page_numbers)

    # BEGIN past-exams feature: retrieve older examples for the current problem.
    if config.past_exam_reference_file:
        query = task_name + '\n' + '\n'.join(item['text'] for item in task_pages if item['type'] == 'text')
        reference, metadata = problem_reference_content(
            config.past_exam_reference_file, config.past_exam_reference_sha256,
            query, config.past_exam_top_k)
        if reference is not None:
            task_pages = [reference] + task_pages
        if run_log is not None:
            run_log.event('past_exam_rag', stage_name=f'task_solving_{task_idx:02d}', **metadata)

    # END past-exams feature.
    messages = PROMPTS.SINGLE_TASK_SOLUTION_REASONING.messages(task_pages, task_name=task_name)
    stage_name = f'task_solving_{task_idx:02d}'

    available_tools = []
    if config.use_coding:
        available_tools.append(ALL_TOOLS["run_python"])
    if config.image_generation:
        available_tools.append(ALL_TOOLS["generate_graphics"])

    out = query_with_tool_calls_loop(client, config.model, messages, config, available_tools, out_dir, timeout=1200, run_log=run_log, stage_name=stage_name)

    if len(out)==0:
        raise RuntimeError('Task-solving generated empty output.')

    return out


def format_answers(solution, task_idx: int, client: StreamingClient, config: RunConfig, run_log: RunLog):
    messages = PROMPTS.TASK_SOLUTION_FORMATTING.messages(solution=solution)
    client_response = stream_with_recovery(client, config, messages, f'solution_formatting_{task_idx:02d}', run_log, timeout=1200)

    out_results = client_response.response.split('## Final answers')[-1].strip()

    if len(out_results)==0:
        raise RuntimeError('Task formatting generated empty output.')

    return out_results

def solve_and_format(pages, client: StreamingClient, config: RunConfig, run_log: RunLog):
    pages_content = build_pdf_content(pages, use_images=config.use_images)

    messages = PROMPTS.SOLVE_AND_FORMAT_ONESHOT.messages(user_content=pages_content)

    # Does not use recovery, this is supposed to be a kind of pure benchmark
    client_response = client.stream_query(config, messages, timeout=1200, run_log=run_log, stage_name='solving_and_formatting')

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





def pdf_formatting_chromium(solution, out_file, task_idx, client: StreamingClient, config: RunConfig, run_log: RunLog, artifacts_dir=None):
    n_errors = markdown_to_pdf_chromium(solution, out_file, artifacts_dir)

    if task_idx is not None:
        stage_name = f'pdf_formatting_{task_idx:02d}'
    else:
        stage_name = 'pdf_formatting'

    run_log.event('log', stage_name=stage_name, n_errors=n_errors)

    return out_file


def merge_pdfs(single_pdfs, out_file, run_log: RunLog):
    if all(pdf is None for pdf in single_pdfs):
        run_log.event('warn', stage_name='pdf_merging', message='Zero valid pdfs generated.')
        return None

    out = pymupdf.open()

    for pdf in single_pdfs:
        if pdf is None:
            continue
        with pymupdf.open(pdf) as doc:
            out.insert_pdf(doc)
    out.save(out_file)
    return out_file



def basic_pipeline(pdf_path, out_dir, client, config, run_log):
    # BEGIN past-exams feature: RAG uses the existing problem-splitting pipeline.
    if config.past_exam_reference_file:
        raise ValueError('Past-exam RAG requires use_task_splitting=True.')
    # END past-exams feature.
    pages = preprocess_pdf(pdf_path, f'{out_dir}/images')
    solution = solve_and_format(pages, client, config, run_log)
    pdf_out = pdf_formatting_chromium(solution, f'{out_dir}/final_solution.pdf', None, client, config, run_log)

    return pdf_out

def normalize_toc(toc):
    """TOC as a list of {'task_name', 'pages'} dicts, whatever shape the model produced:
    a list, {'tasks': [...]}, a single task dict, or {'Task 1: ...': [pages], ...}."""
    if isinstance(toc, dict):
        lists = [v for v in toc.values() if isinstance(v, list) and v and all(isinstance(x, dict) for x in v)]
        if lists:
            toc = lists[0]
        elif 'task_name' in toc or 'task' in toc:
            toc = [toc]
        else:
            toc = [{'task_name': str(k), 'pages': v} for k, v in toc.items()]
    if not isinstance(toc, list):
        return []
    out = []
    for t in toc:
        if isinstance(t, dict):
            out.append({'task_name': str(t.get('task_name') or t.get('task') or t.get('name') or '?'),
                        'pages': t.get('pages')})
        else:
            out.append({'task_name': str(t), 'pages': None})
    return out

def split_tasks_pipeline(exam_pdf, out_dir, client: StreamingClient, config: RunConfig, run_log: RunLog):
    # BEGIN past-exams feature: verify the input and reject a reference exam as target.
    if config.past_exam_reference_file:
        pack = load_rag_pack(config.past_exam_reference_file, config.past_exam_reference_sha256)
        if Path(exam_pdf).stem.removesuffix('_solution') in pack['exam_ids']:
            raise ValueError('The current exam must not appear in the past-exam reference pack.')
    # END past-exams feature.
    pages = preprocess_pdf(exam_pdf, f'{out_dir}/images')

    toc = toc_extraction_and_formatting(pages, client, config, run_log)
    toc = normalize_toc(toc)

    def solve_single(args):
        task_idx, task = args
        try:
            out_dir_task = f'{out_dir}/task_{task_idx:02d}'
            solution = solve(pages, task, task_idx, client, config, run_log, out_dir=out_dir_task)
            answers = format_answers(solution, task_idx, client, config, run_log)
            pdf = pdf_formatting_chromium(answers, f'{out_dir}/subtask_pdfs/task_{task_idx:02d}.pdf', task_idx, client, config, run_log, f'{out_dir_task}/artifacts')
            return pdf

        except Exception as e:
            run_log.event(kind='task_failed', stage_name=f'task_solving_{task_idx:02d}', error=f'{traceback.format_exc()}')
            return None


    with ThreadPool(5) as pool:
        single_pdfs = pool.map(solve_single, enumerate(toc))

    pdf_out = merge_pdfs(single_pdfs, f'{out_dir}/final_solution.pdf', run_log)

    return pdf_out
