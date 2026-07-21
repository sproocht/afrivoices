#!/usr/bin/env bash
# =============================================================================
# run_submission_pipeline_edge.sh — decode the test set per language on CPU with
# the EDGE engine (CTranslate2 int8), producing (a) a submission CSV that can be
# diffed against the GPU one and (b) per-clip latency logs for the mandatory
# hardware validation report.
#
# Same structure as run_submission_pipeline.sh. All decode config comes from
# submission_settings_edge.conf, which sources the GPU conf — so the ONLY
# difference between the two pipelines is the inference engine.
#
# Usage:
#   ./run_submission_pipeline_edge.sh                    # full test set, sharded
#   DRYRUN=1 ./run_submission_pipeline_edge.sh           # print commands only
#   ONLY="som" ./run_submission_pipeline_edge.sh         # one language
#   EDGE_SHARDS=1 EXTRA="--shard 0:40 --limit 100" ONLY="som" \
#       ./run_submission_pipeline_edge.sh                # phone/device sample
#
# On a 128-core node the default 24 shards x 4 threads decodes all 214 h in
# ~3.7 h. Each shard is a single process at 4 threads: per-process RTF is what
# one edge device would experience; sharding only compresses measurement time.
# =============================================================================
set -euo pipefail

export BASE=${BASE:-<base directory>}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/submission_settings_edge.conf"

LANGS=${ONLY:-$LANGS}
SHARDS=${EDGE_SHARDS:-1}
mkdir -p "$EDGE_OUTDIR"

echo "CT2 MODEL : $CT2_MODEL"
echo "TEST      : $TEST"
echo "OUTDIR    : $EDGE_OUTDIR"
echo "LANGS     : $LANGS"
echo "SHARDS    : $SHARDS x ${EDGE_THREADS} threads  (compute=${EDGE_COMPUTE_TYPE})"
echo "EXTRA     : ${EXTRA:-<none>}"

# ---- oversubscription guard: a forgotten EDGE_SHARDS override on a small box
# ---- forks SHARDS x model copies and the OOM-killer eats them (measured).
# EDGE_SEQ=1: run shards ONE AT A TIME in the same invocation. Same outputs,
# same per-process RTF — but each shard is a fresh process, so allocator
# growth (CT2 shape-cache, malloc fragmentation from long beam decodes) resets
# every 1/N of the data instead of accumulating across a whole language.
# This is the RAM-bound-box mode: EDGE_SEQ=1 EDGE_SHARDS=6 ONLY=kln ...
SEQ=${EDGE_SEQ:-0}
NCORES=$(nproc)
if [ "$SEQ" != "1" ] && [ "$SHARDS" -gt "$NCORES" ]; then
  echo "ERROR: $SHARDS PARALLEL shards on $NCORES cores — set EDGE_SHARDS"
  echo "       explicitly (EDGE_SHARDS=1 for a 4-core/8GB box; same line as"
  echo "       the command), or use EDGE_SEQ=1 for sequential shards."
  exit 1
fi

if [ "${DRYRUN:-0}" != "1" ]; then
  [ -d "$CT2_MODEL" ] || { echo "ERROR: CT2 model dir missing: $CT2_MODEL
  Export it first:
    python edge_export.py --model $CKPT --processor $UP \\
        --out-dir \$(dirname $CT2_MODEL) --engines ct2"; exit 1; }
  [ -d "$UP" ] || { echo "ERROR: union processor missing: $UP"; exit 1; }
fi

run() { if [ "${DRYRUN:-0}" = "1" ]; then echo "DRYRUN: $*"; else "$@"; fi; }

# glibc malloc tunables: cap arena count and trim aggressively — reduces
# fragmentation growth from the beam's per-frame allocation churn.
export MALLOC_ARENA_MAX=2
export MALLOC_TRIM_THRESHOLD_=131072

# OMP/threads hygiene: each shard gets EDGE_THREADS; stop numpy/BLAS from
# spawning its own pool on top and oversubscribing the node.
export OMP_NUM_THREADS=${EDGE_THREADS}
export MKL_NUM_THREADS=${EDGE_THREADS}
export OPENBLAS_NUM_THREADS=${EDGE_THREADS}
export TOKENIZERS_PARALLELISM=false

for code in $LANGS; do
  echo "=============================================================="
  echo "[$code] $(date +%H:%M:%S)  (edge / ct2)"

  # ---- build the per-language arg list (identical to the GPU pipeline
  #      except --backend/--model/--threads/--compute-type/--latency-log) ----
  base_args=( python make_submission.py
              --backend ct2
              --model "$CT2_MODEL" --model-processor "$UP"
              --lang-code "$code"
              --test-dir "$TEST/$code"
              --chunk-sec "$CHUNK_SEC" --chunk-overlap-sec "$CHUNK_OVERLAP_SEC"
              --threads "$EDGE_THREADS" --compute-type "$EDGE_COMPUTE_TYPE" )
  if [ -n "${FILLSTR[$code]:-}" ]; then
    base_args+=( --fill-empty "${FILLSTR[$code]}" )   # frozen at bundle time
  else
    base_args+=( --fill-empty-from-train "${FILLTSV[$code]}" )
  fi

  if [ "${NOLM[$code]:-0}" = "1" ]; then
    base_args+=( --no-lm )
    echo "  decode: greedy (no LM)"
  else
    base_args+=( --kenlm "${LMBIN[$code]}" --unigrams "${LMUNI[$code]}" )
    read -r A B <<< "${AB[$code]}"
    base_args+=( --alpha "$A" --beta "$B" )
    if [ -n "${ABTYPE[$code]:-}" ]; then
      base_args+=( --ab-by-type "${ABTYPE[$code]}" )
      echo "  decode: per-type ${ABTYPE[$code]} (fallback a=$A b=$B)"
    else
      echo "  decode: flat a=$A b=$B"
    fi
    if [ "${DRYRUN:-0}" != "1" ]; then
      [ -f "${LMBIN[$code]}" ] || { echo "ERROR: missing LM ${LMBIN[$code]}"; exit 1; }
      [ -f "${LMUNI[$code]}" ] || { echo "ERROR: missing unigrams ${LMUNI[$code]}"; exit 1; }
    fi
  fi

  # ---- launch shards in parallel -------------------------------------------
  pids=()
  for k in $(seq 0 $((SHARDS - 1))); do
    args=( "${base_args[@]}"
           --out "$EDGE_OUTDIR/submission_${code}.shard${k}.csv"
           --latency-log "$EDGE_OUTDIR/latency_${code}.shard${k}.tsv" )
    [ "$SHARDS" -gt 1 ] && args+=( --shard "${k}:${SHARDS}" )
    # shellcheck disable=SC2206
    [ -n "${EXTRA:-}" ] && args+=( ${EXTRA} )
    if [ "${DRYRUN:-0}" = "1" ]; then
      echo "DRYRUN: ${args[*]}"
    elif [ "$SEQ" = "1" ]; then
      echo "  [seq] shard $((k + 1))/$SHARDS ..."
      "${args[@]}" > "$EDGE_OUTDIR/decode_${code}.shard${k}.log" 2>&1
    else
      "${args[@]}" > "$EDGE_OUTDIR/decode_${code}.shard${k}.log" 2>&1 &
      pids+=($!)
    fi
  done
  if [ "${DRYRUN:-0}" != "1" ]; then
    fail=0
    for p in "${pids[@]}"; do wait "$p" || fail=1; done
    if [ "$fail" = "1" ]; then
      echo "ERROR: a $code shard failed — see $EDGE_OUTDIR/decode_${code}.shard*.log"
      exit 1
    fi
    grep -h "RTF total" "$EDGE_OUTDIR/decode_${code}.shard"*.log | head -3 || true
    grep -h "peak RSS"  "$EDGE_OUTDIR/decode_${code}.shard"*.log | sort -u | head -1 || true
  fi

  # ---- merge this language's shards ----------------------------------------
  run python - "$EDGE_OUTDIR" "$code" <<'PY'
import glob, sys
import pandas as pd
outdir, code = sys.argv[1], sys.argv[2]
csvs = sorted(glob.glob(f"{outdir}/submission_{code}.shard*.csv"))
parts = [pd.read_csv(f, dtype=str, keep_default_na=False) for f in csvs]
df = pd.concat(parts, ignore_index=True)
n0 = len(df)
df = df.drop_duplicates(subset=df.columns[0])
df.to_csv(f"{outdir}/submission_{code}.csv", index=False)
tsvs = sorted(glob.glob(f"{outdir}/latency_{code}.shard*.tsv"))
if tsvs:
    lat = pd.concat([pd.read_csv(f, sep="\t") for f in tsvs], ignore_index=True)
    lat = lat.drop_duplicates(subset="utt_id")
    lat.to_csv(f"{outdir}/latency_{code}.tsv", sep="\t", index=False)
    a = lat.audio_s.sum(); c = lat.encode_s.sum() + lat.decode_s.sum()
    print(f"  [{code}] merged {len(df)} rows (from {n0}, {len(csvs)} shards) | "
          f"{a/3600:.2f} h audio | RTF {c/a:.3f} | "
          f"single-device wall {a*c/a/3600:.2f} h")
else:
    print(f"  [{code}] merged {len(df)} rows (from {n0}, {len(csvs)} shards)")
PY
done

echo "=============================================================="
echo "Merging per-language CSVs..."
# merge_submissions.py builds a FULL-format CSV from --test-root; languages
# not decoded in this invocation (ONLY=... subsets) get placeholder rows —
# expected during smoke tests, and the merge is simply re-run once all six
# per-language CSVs exist.
run python merge_submissions.py --test-root "$TEST" \
    $(for c in $LANGS; do echo -n "--real $c=$EDGE_OUTDIR/submission_${c}.csv "; done) \
    --out "$EDGE_OUTDIR/submission_all_edge.csv"

echo "=============================================================="
echo "Hardware validation report:"
run python edge_latency_report.py --latency "$EDGE_OUTDIR"/latency_*.shard*.tsv \
    --device-name "Samsung Galaxy S21 (Exynos 2100)" --device-ratio 3.17 \
    --out "$EDGE_OUTDIR/hardware_validation_table.md"

echo "DONE -> $EDGE_OUTDIR/submission_all_edge.csv"
echo "PARITY CHECK (engine-only diff vs the GPU submission):"
echo "  python - <<'PY'"
echo "  import pandas as pd"
echo "  g = pd.read_csv('submission_all.csv', dtype=str, keep_default_na=False)"
echo "  e = pd.read_csv('$EDGE_OUTDIR/submission_all_edge.csv', dtype=str, keep_default_na=False)"
echo "  m = g.merge(e, on=g.columns[0], suffixes=('_gpu','_edge'))"
echo "  d = m[m.iloc[:,-1] != m.iloc[:,-2]]"
echo "  print(f'{len(d)}/{len(m)} cells differ ({100*len(d)/len(m):.2f}%)')"
echo "  PY"
