import copy
from dataclasses import dataclass
import dataclasses
import json
from multiprocessing.pool import ThreadPool
import os
from pathlib import Path
import shutil
import threading
import time
import traceback

from dotenv import load_dotenv
import openai

from pipeline import basic_pipeline, split_tasks_pipeline
from streaming_client import StreamingClient
from utils import ProgressChecker, RunConfig, RunLog


NATIVE_REASONING_MODELS = [
    'CSCS-Inference/moonshotai/Kimi-K2.7-Code',
    'CSCS-Inference/swiss-ai/Apertus-v1.5-70B-thinking',
    'CSCS-Inference/google/gemma-4-31B-it',
    'CSCS-Inference/zai-org/GLM-5.3-Flash',
]


def solve_all(client: StreamingClient, model_pdf_name_pairs: list[tuple[str, str, str]], base_config: RunConfig):
    progress_checker = ProgressChecker()

    def solve_single(model_pdf_name_pair):
        model_id, pdf_path, name = model_pdf_name_pair
        output_dir = f'out/{name}'

        if Path(f'{output_dir}/final_solution.pdf').exists():
            print(f'Run {name} already exists, skipping...')
            return

        if Path(output_dir).exists():
            print(f'Repeating partial run {name}...')
            shutil.rmtree(output_dir)

        Path(output_dir).mkdir(exist_ok=True, parents=True)

        config = copy.deepcopy(base_config)
        config.model = model_id

        config.history_reasoning = model_id in NATIVE_REASONING_MODELS
        
        run_log = RunLog(f'{output_dir}/run_log.jsonl', name)
        run_log.event('config', stage_name='global', config=dataclasses.asdict(config), pdf=pdf_path)
        progress_checker.subscribe_to_runlog(run_log)

        try:
            if config.use_task_splitting:
                split_tasks_pipeline(pdf_path, output_dir, client, config, run_log)
            else:
                basic_pipeline(pdf_path, output_dir, client, config, run_log)
        except Exception as e:
            print(f'[{name}] run crashed:\n{traceback.format_exc()}')
            run_log.event('fatal', stage_name='global', message=f'Run crashed: \n{traceback.format_exc()}')
        finally:
            run_log.event('finished')


    with progress_checker.live():
        with ThreadPool(8) as pool:
            for _ in pool.imap_unordered(solve_single, model_pdf_name_pairs, chunksize=1):
                pass


def main():
    load_dotenv()

    internal_client = openai.Client(
        api_key=os.environ["SWISSAI_RESEARCH_API_KEY"],
        base_url = "https://api.swissai.svc.cscs.ch/v1",
        max_retries=0,
    )

    client = StreamingClient(internal_client)

    model_ids = {
        # 'kimi': 'CSCS-Inference/moonshotai/Kimi-K2.7-Code',
        # 'apertus': 'CSCS-Inference/swiss-ai/Apertus-v1.5-70B-thinking',
        # 'gemma': 'CSCS-Inference/google/gemma-4-31B-it',
        'glm': 'CSCS-Inference/zai-org/GLM-5.3-Flash',
        # 'nemotron': 'CSCS-Inference/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16',

    }

    pairs = []

    exams = []

    # folders = ['exams/ac_praktikum', 'exams/allg_chem_1_ac']
    # folders = ['exams/allg_chem_1_oc', 'exams/allg_chem_1_pc']
    folders = ['exams/ac_praktikum']
    # folders = ['exams/allg_chem_1_ac']

    assert all(Path(p).exists() for p in folders)

    for folder in folders:
        print(f'Adding folder {folder} with {len(list(Path(folder).glob('*.pdf')))} exams.')
        for exam_path in Path(folder).glob('*.pdf'):
            exams.append((exam_path, exam_path.stem))
        

    for exam_path, exam_name in exams:
        for model_name, model_id in model_ids.items():
            pairs.append(
                (model_id, exam_path, f'coding/{model_name}/{exam_name}')
            )


    # pairs = [(model_ids['glm'], 'exams/ac_praktikum/ac_praktikum_2023_W.pdf', 'coding_test')]
    base_config = RunConfig(use_coding=True)

    solve_all(client, pairs, base_config)
        

if __name__=='__main__':
    main()
    

