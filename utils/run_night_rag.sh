#!/usr/bin/env bash
# Superseded by utils/jobq.py (shared job queue); kept as a record of how the earlier runs were made.
# Night queue (2026-12-10), strictly sequential (one API consumer at a time):
#   0. wait for the running cheat-sheet effect test
#   1. score the image-gen submissions with the visual rubrics (command_line_scoring/runs_visual)
#   2. past-exam RAG on the AC target exams 2016-2023, repeat 1:
#        4 models x {no RAG, BM25, Qwen embedding+reranker} -> llm-exam-solving/out/ragn_r1_<cfg>_<model>
#   3. score repeat 1 (own dataset llm-exam-solving/dataset_rag, own work dir command_line_scoring/runs_rag_r1)
#   4. repeat 2 solving, 5. score repeat 2, report over both repeats
# Log: /root/dslab/night_rag.log. Re-running skips finished solver runs (output folder exists).
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
LOG="$ROOT/night_rag.log"
PY="$ROOT/rubric-generation/.venv/bin/python"          # scoring dependencies
SPY="$ROOT/llm-exam-solving/.venv/bin/python"          # solver
SCORING_MODEL=RCP-AIaaS/zai-org/GLM-5.3-Flash
THRESHOLD_FILE="$ROOT/llm-exam-solving/out/ac_praktikum/qwen_threshold.txt"   # read when each qwen run starts
REPEATS=${REPEATS:-2}
EXAMS=(ac_praktikum_2016_S ac_praktikum_2016_W ac_praktikum_2017_S ac_praktikum_2017_W ac_praktikum_2018_S
       ac_praktikum_2018_W ac_praktikum_2019_S ac_praktikum_2019_W ac_praktikum_2021_S ac_praktikum_2022_S
       ac_praktikum_2023_W)
declare -A MODELS=(
  [apertus]=CSCS-Inference/swiss-ai/Apertus-v1.5-70B-thinking
  [glm]=CSCS-Inference/zai-org/GLM-5.3-Flash
  [gemma]=CSCS-Inference/google/gemma-4-31B-it
  [kimi]=RCP-AIaaS/moonshotai/Kimi-K3.1-Pro
)
MODEL_ORDER=(apertus glm gemma kimi)
CONFIGS=(norag bm25 qwen)
PACK=out/ac_praktikum/rag-12-subparts.json
EMPTY_SHEET=out/cheatsheet_mining/mine-v2-subpart/sheet_r01_start.json

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
filter() { grep -v --line-buffered "fitz\|rate limit error" ; }

score_dir() {   # $1 = work dir under command_line_scoring, $2 = dataset, $3 = rubric root, $4 = report name
  local runs="$ROOT/command_line_scoring/$1"
  python3 utils/strip_pdf_links.py "$runs/" >>"$LOG" 2>&1 || log "strip_pdf_links failed ($1)"
  "$PY" command_line_scoring/score_all.py --runs "$runs" --model "$SCORING_MODEL" --check >>"$LOG" 2>&1 \
    || log "score_all --check reported problems ($1); scoring anyway"
  local ok=0
  for attempt in 1 2 3; do
    log "scoring $1, attempt $attempt"
    if "$PY" command_line_scoring/score_all.py --runs "$runs" --model "$SCORING_MODEL" $([ $attempt -gt 1 ] && echo --no-compile) 2>&1 | filter >>"$LOG"; then
      ok=1; break
    fi
  done
  [ $ok = 1 ] && log "scoring $1 finished" || log "scoring $1 still incomplete after 3 attempts"
  "$PY" utils/collect_scores.py --work "$runs/" --dataset "$2/" >>"$LOG" 2>&1 || log "collect_scores failed ($1)"
  local report="evaluation/reports/$4_$(date +%Y%m%d-%H%M%S)"
  python3 -B -m evaluation --dataset "$2" --rubrics "$3" --available-exams --output "$report" >>"$LOG" 2>&1
  log "evaluation report ($1): $report/report.md (exit $?)"
}

solve_repeat() {  # $1 = repeat number
  local r=$1
  cd "$ROOT/llm-exam-solving"
  for m in "${MODEL_ORDER[@]}"; do
    for cfg in "${CONFIGS[@]}"; do
      local name="ragn_r${r}_${cfg}_${m}"
      if [ -d "out/$name" ]; then log "skip $name (exists)"; continue; fi
      local exam_args=()
      for e in "${EXAMS[@]}"; do exam_args+=(--exam "$e"); done
      log "solve $name"
      case $cfg in
        norag) "$SPY" -B cheatsheet_miner.py run --sheet "$EMPTY_SHEET" --no-sheet --model "${MODELS[$m]}" \
                 "${exam_args[@]}" --name "$name" 2>&1 | filter >>"$LOG" ;;
        bm25)  "$SPY" -B past_exams_rag.py run --model "${MODELS[$m]}" --pack "$PACK" --retriever bm25 \
                 "${exam_args[@]}" --name "$name" 2>&1 | filter >>"$LOG" ;;
        qwen)  "$SPY" -B past_exams_rag.py run --model "${MODELS[$m]}" --pack "$PACK" --retriever qwen \
                 --threshold "$(cat "$THRESHOLD_FILE" 2>/dev/null || echo 0.5)" "${exam_args[@]}" --name "$name" 2>&1 | filter >>"$LOG" ;;
      esac
      log "done $name: $(ls out/$name/*/final_solution.pdf 2>/dev/null | wc -l)/${#EXAMS[@]} PDFs"
      python3 collect_runs.py "out/$name" --dataset dataset_rag/ --batch "$name" >>"$LOG" 2>&1 \
        || log "collect_runs failed for $name"
    done
  done
  cd "$ROOT"
}

log "=== night queue start"
while pgrep -f "cheatsheet_designer.py effect" >/dev/null; do sleep 60; done
log "effect test finished"

log "=== 1. image-gen scoring with visual rubrics"
score_dir runs_visual llm-exam-solving/dataset_visual rubric-generation/out/rubrics_visual image_gen_visual

for r in $(seq 1 "$REPEATS"); do
  log "=== RAG repeat $r: solving"
  solve_repeat "$r"
  log "=== RAG repeat $r: scoring"
  "$PY" utils/prepare_scoring.py --dataset llm-exam-solving/dataset_rag/ --rubricgen rubric-generation/out/rubrics/ac_praktikum \
      --out "command_line_scoring/runs_rag_r$r/" --exams "${EXAMS[@]}" >>"$LOG" 2>&1 || log "prepare_scoring failed (r$r)"
  score_dir "runs_rag_r$r" llm-exam-solving/dataset_rag rubric-generation/out/rubrics/ac_praktikum "rag_night_r$r"
done
log "=== night queue done"
