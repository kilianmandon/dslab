#!/usr/bin/env bash

# Sync the exam-solving datasets (dataset/, dataset_base/ AC baselines, dataset_igen/ image-gen,
# dataset_rag/, dataset_visual/, dataset_gemma_nonnative/), exam-solving out/, rubrics/ and
# rubrics_visual/, rubric-generation exam_solutions/ + runs/, the iPad deck's img/ + out/ and the scoring bundles
# command_line_scoring/runs_*/ (-> scoring-runs/<name>) with s3://af3-data/dslab_data/... on
# DigitalOcean Spaces.
#
# First-time setup:
#   1. Install the AWS CLI:
#        curl -fsSL https://awscli.amazonaws.com/v2/install.sh | bash
#   2. Store your Spaces credentials (use your own key, ask Kilian for one):
#        aws configure --profile do-spaces
#          AWS Access Key ID:     <your Spaces access key>
#          AWS Secret Access Key: <your Spaces secret key>
#          Default region name:   <Enter>
#          Default output format: <Enter>
#   3. chmod +x utils/data.sh
#
# Usage (run, don't source):
#   ./utils/data.sh pull              # download all synced dirs from the bucket
#   ./utils/data.sh push              # upload local changes
#   ./utils/data.sh push --dryrun     # show what would be uploaded
#   ./utils/data.sh push --delete     # also remove files deleted locally (dry-run first!)

set -euo pipefail
cd "$(dirname "$0")/.."            # repo root, so paths work from anywhere

PROFILE=${AWS_PROFILE:-do-spaces}
ENDPOINT=https://tor1.digitaloceanspaces.com
BUCKET=s3://af3-data/dslab_data

# local_dir:remote_prefix pairs
SYNC_PAIRS=(
  "llm-exam-solving/dataset:dataset"
  "llm-exam-solving/dataset_base:dataset-base"
  "llm-exam-solving/dataset_igen:dataset-igen"
  "llm-exam-solving/dataset_rag:dataset-rag"
  "llm-exam-solving/dataset_visual:dataset-visual"
  "llm-exam-solving/dataset_gemma_nonnative:dataset-gemma-nonnative"
  "llm-exam-solving/out:exam-solving-out"
  "rubric-generation/out/rubrics:rubrics"
  "rubric-generation/out/rubrics_visual:rubrics-visual"
  "rubric-generation/exam_solutions:rubricgen-exam-solutions"
  "rubric-generation/runs:rubricgen-runs"
  "experiments/ipad_deck/img:ipad-deck/img"
  "experiments/ipad_deck/out:ipad-deck/out"
)

# scoring bundles: push uploads each local command_line_scoring/runs_* dir to scoring-runs/<name>;
# pull downloads all of scoring-runs/ (it holds only runs_* dirs) into command_line_scoring/
if [ "${1:-}" = push ]; then
  for d in command_line_scoring/runs_*/; do
    [ -d "$d" ] && SYNC_PAIRS+=("${d%/}:scoring-runs/$(basename "$d")")
  done
else
  SYNC_PAIRS+=("command_line_scoring:scoring-runs")
fi

sync() { aws s3 sync "$1" "$2" --endpoint-url "$ENDPOINT" --profile "$PROFILE" "${@:3}"; }

case "${1:-}" in
  push|pull) ;;
  *) echo "usage: $0 push|pull [extra aws s3 sync flags, e.g. --dryrun]"; exit 1 ;;
esac

for pair in "${SYNC_PAIRS[@]}"; do
  local_dir=${pair%%:*}
  remote="$BUCKET/${pair#*:}"
  echo "== $1: $local_dir <-> $remote"
  if [ "$1" = push ]; then
    sync "$local_dir/" "$remote/" "${@:2}"
  else
    mkdir -p "$local_dir"
    sync "$remote/" "$local_dir/" "${@:2}"
  fi
done