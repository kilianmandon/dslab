#!/usr/bin/env bash
# Superseded by utils/jobq.py (shared job queue); kept as a record of how the earlier runs were made.
# Per-subpart solving (RunConfig.solve_per_subpart, assisted by the rubric subpart labels in the TOCs),
# Apertus only, on the 11 AC target exams used for the RAG comparison (2026-12-10/11 night runs):
#   sp_norag      no retrieval
#   sp_bm25       past-exam pool (rag-12-subparts.json), BM25
#   sp_qwen       past-exam pool, Qwen embedding + reranker (gate 0.5)
#   sp_sheetbm25  designed cheat sheet (design-v1), BM25
#   sp_sheetqwen  designed cheat sheet, Qwen embedding + reranker (gate 0.5)
#   sp_hybrid     past-exam pool, Qwen (gate 0.5) picks the problem, BM25 the subpart
# Other model: MODEL=CSCS-Inference/google/gemma-4-31B-it MTAG=gemma.
# Select with CONFIGS="sp_hybrid" REPEATS=2 TAG=hybrid utils/run_subpart_rag.sh (TAG names the scoring folders;
# only the batches of the selected configs and repeats are scored).
#
# Keys: by name from /root/dslab/api_keys.json (KEYS="kilian manuel peer"). A key paused with
# `python3 utils/apikey_ctl.py stop NAME` gets no lane at the start, and a running lane stops before
# its next run once its key is paused (its remaining exams are then left for a later re-run, which
# skips everything that is complete).
#
# API keys: one lane per active key (see above). The exams are split between the lanes (balanced by
# the number of subparts in the TOCs); every lane runs all configs and repeats for its own exams with
# its own key (exported as SWISSAI_RESEARCH_API_KEY, which all .env loaders keep), so a single
# repeat also uses every key. Within a lane: repeat 1 (all configs), then repeat 2, ...; then the
# lane scores its exams with its key. Output folders get the lane suffix (rags_r1_sp_bm25_apertus_k2),
# the dataset batch label does not (rags_r1_sp_bm25_apertus), so both halves form one batch.
# Finally one evaluation report over dataset_rag, which also holds the whole-problem runs of the
# night queue (separate rows: different solver settings). Writes to dataset_rag go through flock.
# Re-running skips complete solver runs; an interrupted (partial) run folder is moved to out/_partial/ and redone. Log: /root/dslab/subpart_rag.log
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
LOG="$ROOT/subpart_rag.log"
LOGDIR="$ROOT/subpart_rag_logs"
LOCK="$LOGDIR/dataset_rag.lock"
PY="$ROOT/rubric-generation/.venv/bin/python"          # scoring dependencies
SPY="$ROOT/llm-exam-solving/.venv/bin/python"          # solver
SCORING_MODEL=RCP-AIaaS/zai-org/GLM-5.3-Flash
MODEL=${MODEL:-CSCS-Inference/swiss-ai/Apertus-v1.5-70B-thinking}
MTAG=${MTAG:-apertus}        # model tag in run and batch names (rags_r1_sp_norag_<MTAG>)
REPEATS=${REPEATS:-2}
TAG=${TAG:-sp}
read -r -a KEY_NAMES <<< "${KEYS:-kilian manuel peer}"
KEYS_JSON="$ROOT/api_keys.json"
PAUSE_DIR="$ROOT/.key_pause"
EXAMS=(ac_praktikum_2016_S ac_praktikum_2016_W ac_praktikum_2017_S ac_praktikum_2017_W ac_praktikum_2018_S
       ac_praktikum_2018_W ac_praktikum_2019_S ac_praktikum_2019_W ac_praktikum_2021_S ac_praktikum_2022_S
       ac_praktikum_2023_W)
read -r -a CONFIGS <<< "${CONFIGS:-sp_norag sp_bm25 sp_qwen sp_sheetbm25 sp_sheetqwen}"
PACK=out/ac_praktikum/rag-12-subparts.json
SHEET=out/cheatsheet_mining/design/design-v1/sheet.json
TOCS="$ROOT/llm-exam-solving/exams/ac_praktikum/tocs"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
key_from() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get(sys.argv[2], ""))' "$KEYS_JSON" "$1"; }
paused() { [ -e "$PAUSE_DIR/$1" ]; }

split_exams() {  # $1 = number of lanes -> one line of space-separated exams per lane
  python3 - "$1" "$TOCS" "${EXAMS[@]}" <<'EOF'
import json, sys
from pathlib import Path
n, tocs, exams = int(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
def work(exam):    # subparts in the TOC (1 for a problem without them)
    toc = json.loads((tocs / f"{exam}_toc.json").read_text(encoding="utf-8"))
    return sum(max(1, len(t.get("subparts", []))) for t in toc)
lanes, load = [[] for _ in range(n)], [0] * n
for exam in sorted(exams, key=work, reverse=True):
    i = load.index(min(load))
    lanes[i].append(exam)
    load[i] += work(exam)
for lane in lanes:
    print(" ".join(sorted(lane)))
EOF
}

solve_lane() {  # $1 = lane number, $2 = key name, rest = exams
  local k=$1 kname=$2; shift 2
  local exam_args=()
  for e in "$@"; do exam_args+=(--exam "$e"); done
  cd "$ROOT/llm-exam-solving"
  for r in $(seq 1 "$REPEATS"); do
    for cfg in "${CONFIGS[@]}"; do
      if paused "$kname"; then log "lane $k: key $kname is paused, lane stops before $cfg (repeat $r)"; cd "$ROOT"; return 1; fi
      local batch="rags_r${r}_${cfg}_${MTAG}" name="rags_r${r}_${cfg}_${MTAG}_k${k}"
      if [ -d "out/$name" ]; then
        if [ "$(ls out/$name/*/final_solution.pdf 2>/dev/null | wc -l)" -ge $# ]; then
          log "lane $k: skip $name (complete)"; continue
        fi
        mkdir -p out/_partial
        mv "out/$name" "out/_partial/${name}_$(date +%Y%m%d-%H%M%S)"
        log "lane $k: $name was incomplete (interrupted), moved to out/_partial/ and solved again"
      fi
      log "lane $k: solve $name ($# exams)"
      case $cfg in
        sp_norag)     "$SPY" -B cheatsheet_miner.py run --sheet "$SHEET" --no-sheet --per-subpart --model "$MODEL" \
                        "${exam_args[@]}" --name "$name" ;;
        sp_bm25)      "$SPY" -B past_exams_rag.py run --model "$MODEL" --pack "$PACK" --retriever bm25 --per-subpart \
                        "${exam_args[@]}" --name "$name" ;;
        sp_qwen)      "$SPY" -B past_exams_rag.py run --model "$MODEL" --pack "$PACK" --retriever qwen --threshold 0.5 \
                        --per-subpart "${exam_args[@]}" --name "$name" ;;
        sp_hybrid)    "$SPY" -B past_exams_rag.py run --model "$MODEL" --pack "$PACK" --retriever hybrid --threshold 0.5 \
                        --per-subpart "${exam_args[@]}" --name "$name" ;;
        sp_sheetbm25) "$SPY" -B cheatsheet_miner.py run --sheet "$SHEET" --sheet-retriever bm25 --per-subpart \
                        --model "$MODEL" "${exam_args[@]}" --name "$name" ;;
        sp_sheetqwen) "$SPY" -B cheatsheet_miner.py run --sheet "$SHEET" --sheet-retriever qwen --sheet-threshold 0.5 \
                        --per-subpart --model "$MODEL" "${exam_args[@]}" --name "$name" ;;
      esac > "$LOGDIR/$name.log" 2>&1
      log "lane $k: done $name (exit $?): $(ls out/$name/*/final_solution.pdf 2>/dev/null | wc -l)/$# PDFs"
      flock "$LOCK" python3 collect_runs.py "out/$name" --dataset dataset_rag/ --batch "$batch" >>"$LOG" 2>&1 \
        || log "lane $k: collect_runs failed for $name"
    done
  done
  cd "$ROOT"
}

score_lane() {  # $1 = lane number, rest = exams
  local k=$1; shift
  local runs="$ROOT/command_line_scoring/runs_rag_${TAG}_k$k" ok=0 prefixes=()
  for r in $(seq 1 "$REPEATS"); do for cfg in "${CONFIGS[@]}"; do prefixes+=("rags_r${r}_${cfg}_${MTAG}"); done; done
  flock "$LOCK" "$PY" utils/prepare_scoring.py --dataset llm-exam-solving/dataset_rag/ \
      --rubricgen rubric-generation/out/rubrics/ac_praktikum --out "$runs/" --exams "$@" --only-batches "${prefixes[@]}" \
      >>"$LOG" 2>&1 || log "lane $k: prepare_scoring failed"
  python3 utils/strip_pdf_links.py "$runs/" >>"$LOG" 2>&1 || log "lane $k: strip_pdf_links failed"
  for attempt in 1 2 3; do
    log "lane $k: scoring, attempt $attempt"
    # exit status of score_all itself (no pipe): retry only while something is still unscored
    if "$PY" command_line_scoring/score_all.py --runs "$runs" --model "$SCORING_MODEL" --no-compile \
         --exam-workers 3 --workers 1 >>"$LOGDIR/score_k${k}_a$attempt.log" 2>&1; then
      ok=1; break
    fi
  done
  [ $ok = 1 ] && log "lane $k: scoring complete" || log "lane $k: scoring still incomplete after 3 attempts"
  flock "$LOCK" "$PY" utils/collect_scores.py --work "$runs/" --dataset llm-exam-solving/dataset_rag/ >>"$LOG" 2>&1 \
    || log "lane $k: collect_scores failed"
}

lane() {  # $1 = lane number, $2 = key name, rest = exams
  local k=$1 kname=$2 key; shift 2
  key=$(key_from "$kname")
  [ -n "$key" ] || { log "lane $k: no API key named $kname in $KEYS_JSON, its exams are skipped: $*"; return; }
  export SWISSAI_RESEARCH_API_KEY="$key"
  log "=== lane $k (key $kname): $*"
  solve_lane "$k" "$kname" "$@" || { log "=== lane $k: stopped (key $kname paused), not scored"; return; }
  if paused "$kname"; then log "=== lane $k: key $kname paused, scoring skipped"; return; fi
  log "=== lane $k: scoring"
  score_lane "$k" "$@"
  log "=== lane $k: done"
}

mkdir -p "$LOGDIR"
ACTIVE=()
for n in "${KEY_NAMES[@]}"; do
  if paused "$n"; then log "key $n is paused: no lane"; else ACTIVE+=("$n"); fi
done
[ ${#ACTIVE[@]} -gt 0 ] || { log "all keys paused, nothing to do"; exit 1; }
log "=== subpart queue start: ${#ACTIVE[@]} lanes (keys ${ACTIVE[*]}), $REPEATS repeat(s), configs ${CONFIGS[*]}, tag $TAG"
mapfile -t LANE_EXAMS < <(split_exams "${#ACTIVE[@]}")
for i in "${!ACTIVE[@]}"; do
  # shellcheck disable=SC2086
  ( lane "$((i + 1))" "${ACTIVE[$i]}" ${LANE_EXAMS[$i]} ) &
done
wait
report="evaluation/reports/rag_subpart_$(date +%Y%m%d-%H%M%S)"
python3 -B -m evaluation --dataset llm-exam-solving/dataset_rag --rubrics rubric-generation/out/rubrics/ac_praktikum \
    --available-exams --output "$report" >>"$LOG" 2>&1
log "evaluation report: $report/report.md (exit $?)"
log "=== subpart queue done"
