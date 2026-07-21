#!/bin/bash -l

export BASE=/mnt/projects/AfriVoices/data/Afrivoice
export TEST=$BASE/anv-test-data-nt/versions/3

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cd $SCRIPT_DIR

python merge_submissions.py --test-root $TEST --out submission_combined.csv \
  --real luo=submission_luo.csv --real kik=submission_kik.csv --real kln=submission_kln.csv \
  --real mas=submission_mas.csv --real som=submission_som.csv --real swa=submission_swa.csv
