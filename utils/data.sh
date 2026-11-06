#!/usr/bin/env bash

# Sync dataset/ with s3://af3-data/dslab_data/... on DigitalOcean Spaces.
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
#   ./utils/data.sh pull              # download dataset/ from the bucket
#   ./utils/data.sh push              # upload local changes
#   ./utils/data.sh push --dryrun     # show what would be uploaded
#   ./utils/data.sh push --delete     # also remove files deleted locally (dry-run first!)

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