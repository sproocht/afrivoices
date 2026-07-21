#!/usr/bin/env bash
# =============================================================================
# run_submission_pipeline.sh — decode the test set per language and assemble
# the submission CSV. ALL configuration lives in submission_settings.conf;
# this script contains mechanics only.
#
# Usage:
#   ./run_submission_pipeline.sh                # full run
#   DRYRUN=1 ./run_submission_pipeline.sh       # print commands, run nothing
#   ONLY="luo kik" ./run_submission_pipeline.sh # decode a subset (splice runs)
# =============================================================================
set -euo pipefail

export CUDA_VISIBLE_DEVICES=0

export BASE=${BASE:-<base directory>}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/submission_settings.conf"

LANGS=${ONLY:-"luo"}
mkdir -p "$OUTDIR"
echo "CKPT   : $CKPT"
echo "TEST   : $TEST"
echo "OUTDIR : $OUTDIR"
echo "LANGS  : $LANGS"
[ "${DRYRUN:-0}" = "1" ] || [ -d "$CKPT" ] || { echo "ERROR: checkpoint dir missing: $CKPT"; exit 1; }

run() {  # honour DRYRUN
  if [ "${DRYRUN:-0}" = "1" ]; then echo "DRYRUN: $*"; else "$@"; fi
}

for code in $LANGS; do
  echo "=============================================================="
  echo "[$code] $(date +%H:%M:%S)"
  args=( python make_submission.py
         --backend w2vbert
         --model "$CKPT" --model-processor "$UP"
         --lang-code "$code"
         --test-dir "$TEST/$code"
         --chunk-sec "$CHUNK_SEC" --chunk-overlap-sec "$CHUNK_OVERLAP_SEC"
         --batch-size "$BATCH_SIZE" --sample-budget "$SAMPLE_BUDGET"
         --fill-empty-from-train "${FILLTSV[$code]}"
         --out "$OUTDIR/submission_${code}.csv" )

  if [ "${NOLM[$code]:-0}" = "1" ]; then
    args+=( --no-lm )
    echo "  decode: greedy (no LM)"
  else
    # binary + unigrams travel together, from the same table — never mixed
    args+=( --kenlm "${LMBIN[$code]}" --unigrams "${LMUNI[$code]}" )
    read -r A B <<< "${AB[$code]}"
    args+=( --alpha "$A" --beta "$B" )
    if [ -n "${ABTYPE[$code]:-}" ]; then
      args+=( --ab-by-type "${ABTYPE[$code]}" )
      echo "  decode: per-type ${ABTYPE[$code]} (fallback a=$A b=$B)"
    else
      echo "  decode: flat a=$A b=$B"
    fi
    if [ "${DRYRUN:-0}" != "1" ]; then
      [ -f "${LMBIN[$code]}" ] || { echo "ERROR: missing LM ${LMBIN[$code]}"; exit 1; }
      [ -f "${LMUNI[$code]}" ] || { echo "ERROR: missing unigrams ${LMUNI[$code]}"; exit 1; }
    fi
  fi

  run "${args[@]}" 2>&1 | tee "$OUTDIR/decode_${code}.log"
done

echo "=============================================================="
echo "Merging per-language CSVs..."
run python merge_submissions.py \
    --inputs $(for c in $LANGS; do echo -n "$OUTDIR/submission_${c}.csv "; done) \
    --out "$OUTDIR/submission_all.csv"
echo "DONE -> $OUTDIR/submission_all.csv"
echo "CHECK: row count vs test set; header vs sample_submission.csv."
