#!/usr/bin/env bash
# Superseded by utils/jobq.py (shared job queue); kept as a record of how the earlier runs were made.
# Overnight, non-interactive: rubrics -> dataset -> scoring workspaces -> scoring -> collect -> report
# for the allg_chem_1_oc_image_gen exams and the out/image_gen_test_* solver runs.
#
# Assumes (already done): rubric-generation/.venv, rubric-generation/.env with the Swiss AI key,
# solution PDFs in rubric-generation/exam_solutions/allg_chem_1_oc_image_gen_solutions/.
#
# Run from anywhere:
#   nohup bash utils/run_image_gen_overnight.sh > image_gen_overnight.log 2>&1 &
# Safe to re-run: every step skips or resumes what is already done.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="$ROOT/rubric-generation/.venv/bin/python"

RUBRIC_ATTEMPTS=${RUBRIC_ATTEMPTS:-6}
SCORING_ATTEMPTS=${SCORING_ATTEMPTS:-3}
SOL_DIR=exam_solutions/allg_chem_1_oc_image_gen_solutions     # relative to rubric-generation/
RUBRIC_OUT=out/rubrics/allg_chem_1_oc_image_gen               # relative to rubric-generation/
RUNS_DIR=command_line_scoring/runs
DATASET=llm-exam-solving/dataset
EXAMS=(image_gen_01_strukturformeln image_gen_02_isomere_funktionelle_gruppen image_gen_03_stereochemie
       image_gen_04_symmetrie_topizitaet image_gen_05_konformation_offenkettig image_gen_06_konformation_ringe
       image_gen_07_resonanz_aromatizitaet image_gen_08_mo_diagramme image_gen_09_thermochemie_kinetik)
# Same model as the existing allg_chem_1_oc rubrics. rubric-generation/.env only has the key, and
# generate refuses to run without a model. Must stay identical across --resume rounds.
RUBRIC_MODEL=${RUBRIC_MODEL:-RCP-AIaaS/zai-org/GLM-5.3-Flash}
SCORING_MODEL=${SCORING_MODEL:-RCP-AIaaS/zai-org/GLM-5.3-Flash}
SOLVER_RUNS=(image_gen_test_default_image_gen image_gen_test_specialized_image_gen image_gen_test_wo_image_gen)

log() { echo "[$(date '+%F %T')] $*"; }

# ---------------------------------------------------------------- preflight
[ -x "$PY" ] || { log "missing $PY"; exit 1; }
[ -f rubric-generation/.env ] || { log "missing rubric-generation/.env"; exit 1; }
n_sol=$(ls rubric-generation/$SOL_DIR/*.pdf 2>/dev/null | wc -l)
[ "$n_sol" -eq ${#EXAMS[@]} ] || { log "expected ${#EXAMS[@]} solution PDFs in rubric-generation/$SOL_DIR, found $n_sol"; exit 1; }
if [ -d "$RUNS_DIR" ]; then
    # prepare_scoring skips existing exam folders; leftovers from an older batch must be collected first.
    log "note: $RUNS_DIR already exists; existing exam folders are reused (scoring resumes there)"
fi

# ---------------------------------------------------------------- 1. rubrics
rubric_status() {   # prints: done missing stateless resumable  (counts)
    local d=0 m=0 s=0 r=0
    for e in "${EXAMS[@]}"; do
        local o="rubric-generation/$RUBRIC_OUT/${e}_solution"
        if   [ -f "$o/bundle/rubric_manifest.json" ]; then d=$((d+1))
        elif [ ! -e "$o" ]; then m=$((m+1))
        elif [ ! -f "$o/internal/state.json" ]; then s=$((s+1))
        else r=$((r+1)); fi
    done
    echo "$d $m $s $r"
}

for attempt in $(seq 1 "$RUBRIC_ATTEMPTS"); do
    # A run that died before writing internal/state.json can never be resumed: move it aside
    # (prepare_scoring.py ignores '<exam>_solution.failed-*' folders) so it starts fresh.
    for e in "${EXAMS[@]}"; do
        o="rubric-generation/$RUBRIC_OUT/${e}_solution"
        if [ -d "$o" ] && [ ! -f "$o/bundle/rubric_manifest.json" ] && [ ! -f "$o/internal/state.json" ]; then
            mv "$o" "$o.failed-$(date +%Y%m%d-%H%M%S)"; log "moved aside unresumable $o"
        fi
    done
    read -r done missing stateless resumable < <(rubric_status)
    log "rubrics attempt $attempt/$RUBRIC_ATTEMPTS: done=$done missing=$missing resumable=$resumable"
    [ "$done" -eq ${#EXAMS[@]} ] && break
    # Never-started exams need a plain run (it skips existing folders); once all exist, --resume
    # continues the incomplete ones and returns completed bundles without a model call.
    if [ "$missing" -gt 0 ]; then flag=(); else flag=(--resume); fi
    (cd rubric-generation && "$PY" batch_processing.py --exams-dir "$SOL_DIR" \
        --output-root "$RUBRIC_OUT" --workers ${#EXAMS[@]} "${flag[@]}" -- --model "$RUBRIC_MODEL")
done
read -r done missing stateless resumable < <(rubric_status)
log "rubrics finished: $done/${#EXAMS[@]} complete (logs: rubric-generation/$RUBRIC_OUT/logs/)"
[ "$done" -gt 0 ] || { log "no rubric completed, stopping"; exit 1; }

# ---------------------------------------------------------------- 2. collect solver runs into the dataset
for r in "${SOLVER_RUNS[@]}"; do
    (cd llm-exam-solving && python3 collect_runs.py "out/$r" --dataset dataset/ --batch "$r") \
        || { log "collect_runs failed for $r"; exit 1; }
done

# ---------------------------------------------------------------- 3. scoring workspaces
"$PY" utils/prepare_scoring.py --dataset "$DATASET/" --rubricgen rubric-generation/out/rubrics \
    --out "$RUNS_DIR/" --exams "${EXAMS[@]}" || { log "prepare_scoring failed"; exit 1; }
"$PY" utils/strip_pdf_links.py "$RUNS_DIR/" || { log "strip_pdf_links failed"; exit 1; }

SCORE_EXAMS=()
for e in "${EXAMS[@]}"; do [ -f "$RUNS_DIR/$e/bundle/exam_config.json" ] && SCORE_EXAMS+=("$e"); done
log "exams to score: ${#SCORE_EXAMS[@]} (${SCORE_EXAMS[*]})"
[ ${#SCORE_EXAMS[@]} -gt 0 ] || { log "nothing to score"; exit 1; }

# ---------------------------------------------------------------- 4. scoring
"$PY" command_line_scoring/score_all.py --exams "${SCORE_EXAMS[@]}" --model "$SCORING_MODEL" --check \
    || log "WARNING: --check reported problems (see $RUNS_DIR/<exam>/scoring.log); scoring the rest anyway"
for attempt in $(seq 1 "$SCORING_ATTEMPTS"); do
    log "scoring attempt $attempt/$SCORING_ATTEMPTS"
    # Valid scores with matching provenance are skipped on re-runs, so this only retries the missing ones.
    if "$PY" command_line_scoring/score_all.py --exams "${SCORE_EXAMS[@]}" --model "$SCORING_MODEL"; then
        log "scoring complete"; break
    fi
    log "some exams failed scoring (see $RUNS_DIR/scoring_summary.json)"
done

# ---------------------------------------------------------------- 5. collect scores + report
"$PY" utils/collect_scores.py --work "$RUNS_DIR/" --dataset "$DATASET/" || log "collect_scores failed"
REPORT="evaluation/reports/image_gen_test_$(date +%Y%m%d-%H%M%S)"
python3 -B -m evaluation --dataset "$DATASET" --rubrics rubric-generation/out/rubrics \
    --available-exams --output "$REPORT" && log "report: $REPORT/report.md" || log "evaluation failed"
log "all done"
