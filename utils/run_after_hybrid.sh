#!/usr/bin/env bash
# Queue of 2026-12-11 evening: wait for the hybrid per-subpart run (unit subpart-hybrid), then
# 1) Gemma per-subpart, no retrieval, 1 repeat on the 11 AC target exams (Gemma capped at 2 requests per lane)
# 2) baseline repeats (utils/run_baselines.sh: 3 repeats, image-gen then AC, all four models)
set -u
cd /root/dslab
while systemctl --user is-active --quiet subpart-hybrid; do sleep 60; done
echo "[$(date '+%F %T')] hybrid run finished, starting Gemma per-subpart" >> /root/dslab/baselines.log
GEMMA_MAX_CONCURRENT=2 MODEL=CSCS-Inference/google/gemma-4-31B-it MTAG=gemma CONFIGS=sp_norag REPEATS=1 TAG=gemma_sp \
  /root/dslab/utils/run_subpart_rag.sh
echo "[$(date '+%F %T')] Gemma per-subpart finished, starting baselines" >> /root/dslab/baselines.log
/root/dslab/utils/run_baselines.sh
