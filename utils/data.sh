#!/usr/bin/env bash

# Install and setup AWS on first use:
# curl -fsSL https://awscli.amazonaws.com/v2/install.sh | bash
# aws configure --profile do-spaces
# AWS Access Key ID:     DO801V6M99Y2Q8DQPTZZ
# AWS Seret Access Key: ************
# Default region name & format None

set -euo pipefail
cd "$(dirname "$0")/.."            # repo root, so paths work from anywhere

PROFILE=${AWS_PROFILE:-do-spaces}
ENDPOINT=https://tor1.digitaloceanspaces.com
REMOTE=s3://af3-data/dslab_data/dataset

case "${1:-}" in
  push) aws s3 sync llm-exam-solving/dataset/ "$REMOTE/" --endpoint-url "$ENDPOINT" --profile "$PROFILE" "${@:2}" ;;
  pull) aws s3 sync "$REMOTE/" llm-exam-solving/dataset/ --endpoint-url "$ENDPOINT" --profile "$PROFILE" "${@:2}" ;;
  *) echo "usage: $0 push|pull [extra aws s3 sync flags, e.g. --dryrun]"; exit 1 ;;
esac