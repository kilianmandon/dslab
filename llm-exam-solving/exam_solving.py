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
    'RCP-AIaaS/moonshotai/Kimi-K3.1-Pro',
    'CSCS-Inference/google/gemma-4-31B-it',
    'CSCS-Inference/zai-org/GLM-5.3-Flash',
    'RCP-AIaaS/openai/gpt-oss-120b',
]

NATIVE_TOOL_MODELS = [
    'CSCS-Inference/moonshotai/Kimi-K2.7-Code',
    'RCP-AIaaS/moonshotai/Kimi-K3.1-Pro',
    'CSCS-Inference/google/gemma-4-31B-it',
    'CSCS-Inference/zai-org/GLM-5.3-Flash',
    'RCP-AIaaS/openai/gpt-oss-120b',
]

def solve_all(client: StreamingClient, models: list[str], pdf_paths: list[str], names: list[str], configs: list[RunConfig], tocs=None):
    if tocs is None:
        tocs = [None] * len(configs)
    progress_checker = ProgressChecker()

    def solve_single(args):
        model_id, pdf_path, name, config, toc = args
        output_dir = f'out/{name}'

        if Path(f'{output_dir}/final_solution.pdf').exists():
            print(f'Run {name} already exists, skipping...')
            return

        if Path(output_dir).exists():
            print(f'Repeating partial run {name}...')
            shutil.rmtree(output_dir)

        Path(output_dir).mkdir(exist_ok=True, parents=True)

        
        
        run_log = RunLog(f'{output_dir}/run_log.jsonl', name)
        run_log.event('config', stage_name='global', config=dataclasses.asdict(config), pdf=pdf_path)
        progress_checker.subscribe_to_runlog(run_log)

        try:
            if config.use_task_splitting:
                split_tasks_pipeline(pdf_path, output_dir, client, config, run_log, toc)
            else:
                basic_pipeline(pdf_path, output_dir, client, config, run_log)
        except Exception as e:
            print(f'[{name}] run crashed:\n{traceback.format_exc()}')
            run_log.event('fatal', stage_name='global', message=f'Run crashed: \n{traceback.format_exc()}')
        finally:
            run_log.event('finished')


    with progress_checker.live():
        with ThreadPool(8) as pool:
            for _ in pool.imap_unordered(solve_single, zip(models, pdf_paths, names, configs, tocs), chunksize=1):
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
        'kimi-3.1-pro': 'RCP-AIaaS/moonshotai/Kimi-K3.1-Pro',
        # 'kimi': 'CSCS-Inference/moonshotai/Kimi-K2.7-Code',
        'apertus': 'CSCS-Inference/swiss-ai/Apertus-v1.5-70B-thinking',
        'gemma': 'CSCS-Inference/google/gemma-4-31B-it',
        'glm': 'CSCS-Inference/zai-org/GLM-5.3-Flash',
        # 'nemotron': 'CSCS-Inference/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16',

    }


    exams = []

    folders = ['exams/allg_chem_1_oc_image_gen']

    assert all(Path(p).exists() for p in folders)

    # TODO: Rerun  these 4 and coding apertus on ac_praktikum
    # configs = [RunConfig()]
    # config_names = ['basic_oc']
    # configs = [RunConfig(use_images=True)]
    # config_names = ['using_images_oc']
    # configs = [RunConfig(), RunConfig(use_images=True)]
    # config_names = ['basic_oc', 'using_images_oc']

    configs = [RunConfig(use_images=True), RunConfig(use_images=True, image_generation=True), RunConfig(use_images=True, use_chem_image_generation=True)]
    config_names = ['image_gen_test_wo_image_gen', 'image_gen_test_default_image_gen', 'image_gen_test_specialized_image_gen']
    configs = configs[::-1]
    config_names = config_names[::-1]

    # configs = [RunConfig(use_coding=True)]
    # config_names = ['coding']

    for folder in folders:
        print(f'Adding folder {folder} with {len(list(Path(folder).glob('*.pdf')))} exams.')
        for exam_path in Path(folder).glob('*.pdf'):
            toc_path = exam_path.parent / f'tocs/{exam_path.stem}_toc.json'
            if toc_path.exists():
                with open(toc_path, 'r') as f:
                    toc = json.load(f)
            else:
                print(f'Warning: TOC path not found: {toc_path}')
                toc = None

            # if not 'image_gen_01_strukturformeln' in str(exam_path):
            #     continue
            exams.append((exam_path, exam_path.stem, toc))
        

    models = []
    pdf_paths = []
    run_names = []
    run_configs = []
    tocs = []

    for config, config_name in zip(configs, config_names):
        for exam_path, exam_name, toc in exams:
            for model_name, model_id in model_ids.items():
                config = copy.deepcopy(config)
                config.model = model_id
                config.history_reasoning = 'native' if model_id in NATIVE_REASONING_MODELS else 'content'
                config.native_tool_calls = model_id in NATIVE_TOOL_MODELS
                models.append(model_id)
                pdf_paths.append(exam_path)
                tocs.append(toc)
                run_names.append(f'{config_name}/{model_name}/{exam_name}')
                run_configs.append(config)

    # pairs = [(model_ids['glm'], 'exams/ac_praktikum/ac_praktikum_2023_W.pdf', 'coding_test')]

    solve_all(client, models, pdf_paths, run_names, run_configs, tocs)
        

if __name__=='__main__':
    main()
    

