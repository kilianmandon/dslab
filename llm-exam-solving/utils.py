
from dataclasses import dataclass
import json
import threading
import time
from typing import Text

from rich.live import Live


@dataclass
class RunConfig:
    temperature: float | None = None  # None: server default
    seed: int | None = None           # None: no seed sent
    reasoning_effort: str = 'high' # this seems to be ignored by the models apart from glm
    use_task_splitting: bool = True
    model: str = None
    use_images: bool = False
    use_coding: bool = False
    use_chem_image_generation: bool = False
    max_tool_turns: int=7
    native_tool_calls: bool = True
    history_reasoning: str = "native" # "native" for models that support reading the reasoning_content field, else "content"
    image_generation: bool = False
    # BEGIN past-exams feature: optional RAG input and number of retrieved problems.
    # Legacy use_task_splitting above splits problems (1), not our tasks (1a).
    past_exam_reference_file: str | None = None
    past_exam_reference_sha256: str | None = None
    past_exam_top_k: int = 3          # total past subparts per problem (round-robin over subpart queries)
    past_exam_per_query: int = 1
    past_exam_retriever: str = "bm25"  # "bm25", "qwen" (embedding + reranker gate) or "hybrid" (qwen problem, bm25 subpart)
    past_exam_threshold: float = 0.5
    # END past-exams feature.
    # Cheat-sheet feature (cheatsheet.py): optional sheet file and number of retrieved entries.
    cheatsheet_file: str | None = None
    cheatsheet_top_k: int = 8         # total entries per problem (round-robin over subpart queries)
    cheatsheet_per_query: int = 2
    cheatsheet_retriever: str = "bm25"   # "bm25" or "qwen" (embedding + reranker gate, like the past exams)
    cheatsheet_threshold: float = 0.5

    # Solve every subpart (a), b), ...) of a problem in its own call, each with the retrieval for that
    # subpart only; the answers are joined per problem and formatted as before. Subparts come from the
    # TOC's "subparts" (rubric labels, assisted) when present, else from subtask_splitter alone.
    solve_per_subpart: bool = False


class RunLog:
    def __init__(self, path, name, listeners=None):
        self.listeners = list(listeners) if listeners else []
        self.f = open(path, "a"); self.lock = threading.Lock()
        self.name = name

    def event(self, kind, **fields):
        rec = {'ts': time.time(), 'kind': kind, **fields}
        for listener in self.listeners:
            try:
                listener(rec)
            except Exception as e:
                print(f'[RunLog {self.name}] Listener Error: {e!r}')

        with self.lock:
            self.f.write(json.dumps(rec, default=str) + '\n'); self.f.flush()

class ProgressChecker:
    def __init__(self):
        self.lock = threading.Lock()
        self.finished_runlogs = []
        self.active = {}
        self.finished = []

    def subscribe_to_runlog(self, run_log: RunLog):
        name = run_log.name
        with self.lock:
            self.active[name] = {'stages': {}, 'finished_stages': []}

        def on_event(rec):
            kind = rec['kind']
            stage = rec.get('stage_name')
            with self.lock:
                if name not in self.active:
                    return
                stages = self.active[name]['stages']
                finished_stages = self.active[name]['finished_stages']

                if kind=='llm_call_progress' and stage is not None:
                    stages[stage] = rec
                elif kind=='llm_call' and stage is not None:
                    stages.pop(stage, None)
                    finished_stages.append(stage)
                elif kind=='finished':
                    self.active.pop(name)
                    self.finished.append(name)
            if kind=='finished':
                run_log.listeners.remove(on_event)

        run_log.listeners.append(on_event)

    def overview(self):
        now = time.time()
        with self.lock:
            lines = [f"=== {len(self.active)} active, {len(self.finished)} finished ==="]
            for run, sub in sorted(self.active.items()):
                stages = sub['stages']
                finished_stages = sub['finished_stages']

                lines.append(f'{run}:')
                lines.append(f'    Finished stages: {finished_stages}')

                if not stages:
                    lines.append(f"    (no LLM call in progress)")
                    continue
                for stage, rec in sorted(stages.items()):
                    lines.append(
                        f"    {stage:<35} think={rec.get('think_chunks',0):>5} "
                        f"resp={rec.get('response_chunks', 0):>5} "
                        f"{rec.get('chunks_per_second', 0):>5.0f} ch/s "
                        f"last update {now - rec['ts']:>4.0f}s ago"
                    )

        return "\n".join(lines)

    def print_periodically(self, interval=3):
        def loop():
            while True:
                time.sleep(interval)
                print(self.overview(), flush=True)
        threading.Thread(target=loop, daemon=True).start()

    def live(self, refresh_per_second=1):
        return Live(get_renderable=lambda: Text(self.overview()), refresh_per_second=refresh_per_second)
