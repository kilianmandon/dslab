#!/usr/bin/env bash
set -euo pipefail

RUNS_DIR="command_line_scoring/runs"

python utils/collect_scores.py --work "$RUNS_DIR/" --dataset llm-exam-solving/dataset/

if [ -d "$RUNS_DIR" ]; then
    read -r -p "Delete $RUNS_DIR/ and start a fresh scoring run? [y/N] " reply
    case "$reply" in
        [yY]|[yY][eE][sS]) rm -r "$RUNS_DIR" ;;
        *) echo "Aborted, nothing deleted."; exit 1 ;;
    esac
fi

python utils/prepare_scoring.py --dataset llm-exam-solving/dataset/ \
    --rubricgen rubric-generation/out/rubrics --out "$RUNS_DIR/"

# Strip accidentally generated links from generated PDFs
python utils/strip_pdf_links.py "$RUNS_DIR/"

# Actually run scoring
# cd command_line_scoring
# python score_all.py