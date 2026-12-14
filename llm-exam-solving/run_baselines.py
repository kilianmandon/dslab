"""Baseline runs (problem-based, no retrieval) for repeats, with the current pipeline.

  python run_baselines.py --course ac   --repeat 1 --exam ac_praktikum_2016_S ...
  python run_baselines.py --course igen --repeat 2 --variants chem imggen --models glm

Output: out/<prefix>_r<repeat>_<variant>/<model>/<exam>/ (prefix 'base' for the AC Praktikum exams,
'igen' for the image-generation exams). Complete runs are skipped, partial ones are redone (solve_all).
Model ids and the per-model reasoning/tool settings are the same as in exam_solving.py. The API key
comes from SWISSAI_RESEARCH_API_KEY (the queue exports one key per lane).
"""
import argparse
import copy
import json
import os
from pathlib import Path

from dotenv import load_dotenv
import openai

from exam_solving import NATIVE_REASONING_MODELS, NATIVE_TOOL_MODELS, solve_all
from streaming_client import StreamingClient
from utils import RunConfig

MODELS = {
    'kimi': 'RCP-AIaaS/moonshotai/Kimi-K3.1-Pro',
    'apertus': 'CSCS-Inference/swiss-ai/Apertus-v1.5-70B-thinking',
    'gemma': 'CSCS-Inference/google/gemma-4-31B-it',   # not in the default set (garbling under load)
    'glm': 'CSCS-Inference/zai-org/GLM-5.3-Flash',
    'gptoss': 'RCP-AIaaS/openai/gpt-oss-120b',           # text-only: AC without page images only
}
DEFAULT_MODELS = ['kimi', 'apertus', 'glm', 'gptoss']
# (model, course) -> variants it runs; models not listed run every variant
ONLY_VARIANTS = {('gptoss', 'ac'): {'superbasic', 'basic', 'coding'}, ('gptoss', 'igen'): set()}
COURSES = {
    'ac': ('exams/ac_praktikum', 'base', {
        'superbasic': RunConfig(use_task_splitting=False),     # whole exam in one call
        'basic': RunConfig(),                                  # split by problem
        'images': RunConfig(use_images=True),                  # + page images
        'coding': RunConfig(use_coding=True),                  # + code execution
    }),
    'igen': ('exams/allg_chem_1_oc_image_gen', 'igen', {
        'noimg': RunConfig(use_images=True),                                  # no image tool
        'imggen': RunConfig(use_images=True, image_generation=True),          # general image generation
        'chem': RunConfig(use_images=True, use_chem_image_generation=True),   # chem drawing tool (ocdraw)
    }),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--course', choices=COURSES, required=True)
    ap.add_argument('--repeat', type=int, required=True)
    ap.add_argument('--exam', action='append', help='exam stem (repeatable); default: all exams of the course')
    ap.add_argument('--variants', nargs='*')
    ap.add_argument('--models', nargs='*', choices=MODELS)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    load_dotenv()

    folder, prefix, variants = COURSES[args.course]
    exams = sorted(Path(folder).glob('*.pdf'))
    if args.exam:
        exams = [p for p in exams if p.stem in set(args.exam)]
    names = args.variants or list(variants)
    models = args.models or DEFAULT_MODELS

    jobs = []
    for variant in names:
        for exam in exams:
            toc_path = exam.parent / 'tocs' / f'{exam.stem}_toc.json'
            toc = json.loads(toc_path.read_text(encoding='utf-8')) if toc_path.exists() else None
            for m in models:
                allowed = ONLY_VARIANTS.get((m, args.course))
                if allowed is not None and variant not in allowed:
                    continue
                config = copy.deepcopy(variants[variant])
                config.model = MODELS[m]
                config.history_reasoning = 'native' if config.model in NATIVE_REASONING_MODELS else 'content'
                config.native_tool_calls = config.model in NATIVE_TOOL_MODELS
                jobs.append((config.model, str(exam), f'{prefix}_r{args.repeat}_{variant}/{m}/{exam.stem}', config, toc))
    print(f'{len(jobs)} runs: {args.course}, repeat {args.repeat}, variants {names}, models {models}, {len(exams)} exams')
    if args.dry_run:
        return
    client = StreamingClient(openai.Client(api_key=os.environ['SWISSAI_RESEARCH_API_KEY'],
                                           base_url='https://api.swissai.svc.cscs.ch/v1', max_retries=0))
    solve_all(client, *[list(x) for x in zip(*jobs)])


if __name__ == '__main__':
    main()
