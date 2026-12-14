Install uv and run `uv sync` to install the dependencies. Put `SWISSAI_RESEARCH_API_KEY=...` into a .env file. Then run `python query_model.py`

For initial setup:

```bash
sudo apt update
sudo apt install -y pandoc fonts-lmodern nodejs npm tmux bubblewrap
```

then uv installs, then

```bash
playwright install chromium
playwright install-deps chromium    # system libraries Chromium needs; uses sudo
npm i mathjax@3
```

If using Latex rendering
```bash
sudo apt install -y texlive-xetex texlive-science texlive-latex-extra
```
## What the solver does

- `exam_solving.py` / `pipeline.py`: whole exam in one call (`use_task_splitting=False`), one call per problem
  (default, TOCs in `exams/<course>/tocs/`) or one call per subpart (`solve_per_subpart`); optional page images,
  Python tool (`use_coding`), generic drawing tool (`image_generation`) and the chemistry drawing tool
  `ocdraw` (`use_chem_image_generation`, see `ocdraw/` and `ocdraw_tool.py`).
- `streaming_client.py`: rate limiting per key, retries for streams the server cuts off (except Apertus, fixed
  ~301 s cap) and for degenerate output (`garble.py`); `GEMMA_MAX_CONCURRENT` caps parallel Gemma calls (default 4).
- Past-exam retrieval (`past_exams_rag.py`, `gated_retrieval.py`, `subpart_retrieval.py`) and cheat sheets
  (`cheatsheet_miner.py`, `cheatsheet_designer.py`, `cheatsheet.py`).
- `run_baselines.py`: the baseline variants per course (`ac`, `igen`) and models; used by the job queue.

## Running many experiments: the job queue

`utils/jobq.py` keeps a job list in `jobq.db` (repository root). One worker per API key (named keys in
`api_keys.json`, not in git) takes the next job whenever it has a free slot; score jobs are queued automatically when
all solve jobs of an exam/repeat are done, and report jobs run last.

```bash
llm-exam-solving/.venv/bin/python utils/jobq.py plan "ac:1 ac:2:kimi,gptoss igen:1"   # course:repeat[:models]
utils/jobq_start.sh                       # one systemd user unit per key (14 slots each)
python3 utils/jobq.py status              # also: list, cancel, requeue, prio
python3 utils/apikey_ctl.py stop peer     # pause one key (its owner needs it); resume peer to continue
```

Solved runs are collected into `dataset_base/` (AC) or `dataset_igen/` (image-gen); `./utils/data.sh push|pull`
syncs datasets, run outputs and scoring bundles with DigitalOcean Spaces.
