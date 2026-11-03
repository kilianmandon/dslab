import copy
from dataclasses import dataclass
import json
from multiprocessing.pool import ThreadPool
import os
from pathlib import Path
import threading
import time
import traceback

from dotenv import load_dotenv
import openai

from pipeline import split_tasks_pipeline
from streaming_client import StreamingClient
from utils import ProgressChecker, RunConfig, RunLog





def solve_all(client: StreamingClient, model_pdf_name_pairs: list[tuple[str, str, str]], base_config: RunConfig):
    progress_checker = ProgressChecker()

    def solve_single(model_pdf_name_pair):
        model_id, pdf_path, name = model_pdf_name_pair
        output_dir = f'out/{name}'
        Path(output_dir).mkdir(exist_ok=True, parents=True)

        config = copy.copy(base_config)
        config.model = model_id
        run_log = RunLog(f'{output_dir}/run_log.jsonl', name)
        progress_checker.subscribe_to_runlog(run_log)

        try:
            split_tasks_pipeline(pdf_path, output_dir, client, config, run_log)
        except Exception as e:
            print(f'[{name}] run crashed:\n{traceback.format_exc()}')
        finally:
            run_log.event('finished')




    with progress_checker.live():
        with ThreadPool(8) as pool:
            pool.map(solve_single, model_pdf_name_pairs)


def main():
    load_dotenv()

    internal_client = openai.Client(
        api_key=os.environ["SWISSAI_RESEARCH_API_KEY"],
        base_url = "https://api.swissai.svc.cscs.ch/v1",
        max_retries=0,
    )

    client = StreamingClient(internal_client)

    model_ids = {
        'kimi': 'CSCS-Inference/moonshotai/Kimi-K2.7-Code',
        'apertus': 'CSCS-Inference/swiss-ai/Apertus-v1.5-70B-thinking',
        'gemma': 'CSCS-Inference/google/gemma-4-31B-it',
        'nemotron': 'CSCS-Inference/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16',
        'glm': 'CSCS-Inference/zai-org/GLM-5.2',

    }

    pairs = []

    exams = [('exam_ac_praktikum.pdf', 'ac_praktikum'), ('exam_oc.pdf', 'oc')]

    for exam_path, exam_name in exams:
        for model_name, model_id in model_ids.items():
            pairs.append(
                (model_id, exam_path, f'{model_name}/{exam_name}')
            )


    base_config = RunConfig()
    solve_all(client, pairs, base_config)
        

if __name__=='__main__':
    main()
    

