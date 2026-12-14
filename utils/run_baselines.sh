#!/usr/bin/env bash
# Superseded by utils/jobq.py (shared job queue); kept as a record of how the earlier runs were made.
# Baseline repeats with the current pipeline (problem-based, no retrieval); models: run_baselines.py DEFAULT_MODELS
# (Kimi K3.1-Pro, Apertus, Gemma, GLM), via llm-exam-solving/run_baselines.py:
#   igen  9 image-generation exams x {noimg, imggen, chem}            -> dataset_igen  (visual rubrics)
#   ac   23 AC Praktikum exams     x {superbasic, basic, images, coding} -> dataset_base (AC rubrics)
# Per repeat: image-gen first (smaller; includes the Gemma rerun), then AC; each scored right after
# it is solved, so results arrive repeat by repeat.
#
# Keys by name from /root/dslab/api_keys.json (KEYS="kilian manuel peer"); one lane per active key,
# the exams of each course are split between the lanes; a key paused with
# `python3 utils/apikey_ctl.py stop NAME` gets no lane, and a running lane stops before its next step.
# Re-running continues: complete runs are skipped, partial ones redone (solve_all); samples already in
# a dataset are skipped by collect_runs. Gemma is capped at GEMMA_MAX_CONCURRENT requests per lane,
# and garbled answers are retried (streaming_client / garble.py). Log: /root/dslab/baselines.log
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
LOG="$ROOT/baselines.log"
LOGDIR="$ROOT/baselines_logs"
PY="$ROOT/rubric-generation/.venv/bin/python"
SPY="$ROOT/llm-exam-solving/.venv/bin/python"
SCORING_MODEL=RCP-AIaaS/zai-org/GLM-5.3-Flash
REPEATS=${REPEATS:-3}
read -r -a COURSES <<< "${COURSES:-igen ac}"
# PLAN: run order as course:repeat[:model,model] items, e.g. "ac:3:kimi,gptoss ac:1 igen:2"; default: every course for repeats 1..REPEATS
if [ -n "${PLAN:-}" ]; then read -r -a PLAN <<< "$PLAN"; else
  PLAN=(); for r in $(seq 1 "$REPEATS"); do for c in "${COURSES[@]}"; do PLAN+=("$c:$r"); done; done; fi
read -r -a KEY_NAMES <<< "${KEYS:-kilian manuel peer}"
KEYS_JSON="$ROOT/api_keys.json"
PAUSE_DIR="$ROOT/.key_pause"
export GEMMA_MAX_CONCURRENT=${GEMMA_MAX_CONCURRENT:-2}

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
key_from() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get(sys.argv[2], ""))' "$KEYS_JSON" "$1"; }
paused() { [ -e "$PAUSE_DIR/$1" ]; }

course_dir()   { case $1 in ac) echo exams/ac_praktikum ;; igen) echo exams/allg_chem_1_oc_image_gen ;; esac; }
course_pref()  { case $1 in ac) echo base ;; igen) echo igen ;; esac; }
course_vars()  { case $1 in ac) echo superbasic basic images coding ;; igen) echo noimg imggen chem ;; esac; }
course_data()  { case $1 in ac) echo dataset_base ;; igen) echo dataset_igen ;; esac; }
course_rubr()  { case $1 in ac) echo rubric-generation/out/rubrics/ac_praktikum ;;
                            igen) echo rubric-generation/out/rubrics_visual/allg_chem_1_oc_image_gen ;; esac; }
MODELS=(kimi apertus glm gptoss)   # keep in step with run_baselines.py DEFAULT_MODELS

split_exams() {  # $1 = course, $2 = number of lanes -> one line of exams per lane (round robin, by name)
  local i=0 lines=()
  for ((j = 0; j < $2; j++)); do lines[j]=""; done
  for f in $(ls "$ROOT/llm-exam-solving/$(course_dir "$1")"/*.pdf | sort); do
    lines[i % $2]+="$(basename "$f" .pdf) "; i=$((i + 1))
  done
  for ((j = 0; j < $2; j++)); do echo "${lines[j]}"; done
}

solve() {  # $1 lane, $2 course, $3 repeat, rest exams
  local k=$1 c=$2 r=$3; shift 3
  local exam_args=() pref; pref=$(course_pref "$c")
  for e in "$@"; do exam_args+=(--exam "$e"); done
  cd "$ROOT/llm-exam-solving"
  local model_args=(); [ -n "${ONLY_MODELS:-}" ] && model_args=(--models ${ONLY_MODELS//,/ })
  log "lane $k: solve $c repeat $r ($# exams${ONLY_MODELS:+, models $ONLY_MODELS})"
  "$SPY" -B run_baselines.py --course "$c" --repeat "$r" "${exam_args[@]}" "${model_args[@]}" > "$LOGDIR/solve_${c}_r${r}_k$k.log" 2>&1
  log "lane $k: solved $c repeat $r (exit $?)"
  local n=0 pdfs=0
  for v in $(course_vars "$c"); do
    for m in "${MODELS[@]}"; do
      for e in "$@"; do
        local d="out/${pref}_r${r}_$v/$m/$e"
        [ -d "$d" ] || continue
        n=$((n + 1)); [ -f "$d/final_solution.pdf" ] && pdfs=$((pdfs + 1))
        flock "$LOGDIR/$(course_data "$c").lock" python3 collect_runs.py "$d" --dataset "$(course_data "$c")/" \
          --batch "${pref}_r${r}_$v" >>"$LOGDIR/collect.log" 2>&1 || log "lane $k: collect failed for $d"
      done
    done
  done
  log "lane $k: $c repeat $r: $pdfs/$n runs with a PDF, collected"
  cd "$ROOT"
}

score() {  # $1 lane, $2 course, $3 repeat, rest exams
  local k=$1 c=$2 r=$3; shift 3
  local runs="$ROOT/command_line_scoring/runs_$(course_pref "$c")_r${r}_k$k" data="llm-exam-solving/$(course_data "$c")"
  local lock="$LOGDIR/$(course_data "$c").lock" ok=0
  flock "$lock" "$PY" utils/prepare_scoring.py --dataset "$data/" --rubricgen "$(course_rubr "$c")" --out "$runs/" \
      --exams "$@" --only-batches "$(course_pref "$c")_r${r}_" >>"$LOG" 2>&1 || log "lane $k: prepare_scoring failed ($c r$r)"
  "$PY" utils/strip_pdf_links.py "$runs/" >>"$LOG" 2>&1 || true
  local normal=() low=()
  for e in "$@"; do
    [ -d "$runs/$e" ] || continue
    # image_gen_06 is too large for the API at 120 dpi (HTTP 413); scored at 80 dpi as before
    if [ "$e" = image_gen_06_konformation_ringe ]; then low+=("$e"); else normal+=("$e"); fi
  done
  for attempt in 1 2 3; do
    log "lane $k: scoring $c repeat $r, attempt $attempt"
    local good=1
    if [ ${#normal[@]} -gt 0 ]; then
      "$PY" command_line_scoring/score_all.py --runs "$runs" --model "$SCORING_MODEL" --no-compile --exams "${normal[@]}" \
        --exam-workers 3 --workers 1 >>"$LOGDIR/score_${c}_r${r}_k${k}_a$attempt.log" 2>&1 || good=0
    fi
    if [ ${#low[@]} -gt 0 ]; then
      SWISSAI_PDF_DPI=80 "$PY" command_line_scoring/score_all.py --runs "$runs" --model "$SCORING_MODEL" --no-compile \
        --exams "${low[@]}" --exam-workers 1 --workers 1 >>"$LOGDIR/score_${c}_r${r}_k${k}_a$attempt.log" 2>&1 || good=0
    fi
    [ $good = 1 ] && { ok=1; break; }
  done
  [ $ok = 1 ] && log "lane $k: scoring $c repeat $r complete" || log "lane $k: scoring $c repeat $r incomplete after 3 attempts"
  flock "$lock" "$PY" utils/collect_scores.py --work "$runs/" --dataset "$data/" >>"$LOG" 2>&1 \
    || log "lane $k: collect_scores failed ($c r$r)"
}

lane() {  # $1 lane, $2 key name; exams per course in LANE_<course>_<lane>
  local k=$1 kname=$2 key
  key=$(key_from "$kname")
  [ -n "$key" ] || { log "lane $k: no key named $kname"; return; }
  export SWISSAI_RESEARCH_API_KEY="$key"
  log "=== lane $k (key $kname)"
  local item c r rest
  for item in "${PLAN[@]}"; do
      c=${item%%:*}; rest=${item#*:}; r=${rest%%:*}
      ONLY_MODELS=""; [ "$rest" != "$r" ] && ONLY_MODELS=${rest#*:}
      local var="LANE_${c}_$k"
      # shellcheck disable=SC2086
      local exams=(${!var})
      [ ${#exams[@]} -gt 0 ] || continue
      if paused "$kname"; then log "=== lane $k: key $kname paused, stops before $c repeat $r"; return; fi
      solve "$k" "$c" "$r" "${exams[@]}"
      if paused "$kname"; then log "=== lane $k: key $kname paused, stops before scoring $c repeat $r"; return; fi
      score "$k" "$c" "$r" "${exams[@]}"
  done
  log "=== lane $k: done"
}

mkdir -p "$LOGDIR"
ACTIVE=()
for n in "${KEY_NAMES[@]}"; do
  if paused "$n"; then log "key $n is paused: no lane"; else ACTIVE+=("$n"); fi
done
[ ${#ACTIVE[@]} -gt 0 ] || { log "all keys paused, nothing to do"; exit 1; }
for c in "${COURSES[@]}"; do
  mapfile -t lines < <(split_exams "$c" "${#ACTIVE[@]}")
  for i in "${!ACTIVE[@]}"; do declare "LANE_${c}_$((i + 1))=${lines[$i]}"; export "LANE_${c}_$((i + 1))"; done
done
log "=== baselines start: ${#ACTIVE[@]} lanes (keys ${ACTIVE[*]}), plan ${PLAN[*]}"
for i in "${!ACTIVE[@]}"; do
  ( lane "$((i + 1))" "${ACTIVE[$i]}" ) &
done
wait
for c in "${COURSES[@]}"; do
  report="evaluation/reports/baselines_${c}_$(date +%Y%m%d-%H%M%S)"
  python3 -B -m evaluation --dataset "llm-exam-solving/$(course_data "$c")" --rubrics "$(course_rubr "$c")" \
      --available-exams --output "$report" >>"$LOG" 2>&1
  log "evaluation report $c: $report/report.md (exit $?)"
done
log "=== baselines done"
