#!/usr/bin/env python
# coding: utf-8
"""
merge_submissions.py — assemble the combined 6-language AfriVoices submission.

The grader expects ONE CSV covering all six languages (41,733 rows total:
kik 9192, kln 4837, luo 7437, mas 3789, som 3925, swa 12553). This script:
  * takes any number of REAL per-language submission CSVs (from make_submission)
  * for languages WITHOUT a real CSV, reads that language's TEST dir to get the
    genuine `id`s and fills predictions with a placeholder (so every test id is
    present and non-null — the grader checks ids, not just the row count)
  * concatenates into one CSV with the correct per-row language code
  * validates: total rows, all ids present per language, no dup ids, no nulls.

A placeholder language scores ~100% WER, so the macro score is dominated by the
untrained languages — but the submission is VALID, the format is confirmed
end-to-end, and swapping a language from placeholder to a real CSV later moves
the score measurably.

Per-language ISO-639-3 codes: kik, kln, luo, mas, som, swa  (Swahili test is
unscripted-only; all others have Scripted+Unscripted).

Usage:
  python merge_submissions.py \
      --test-root /…/anv-test-data-nt/versions/3 \
      --real som=/…/submission_som_w2vbert_v1.csv \
      --placeholder '<unk>' \
      --out /…/submission_combined_v1.csv
  #   --real som=... --real swa=/…/submission_swa.csv
"""

import argparse
import csv
import glob
from pathlib import Path

LANG_CODES = ["kik", "kln", "luo", "mas", "som", "swa"]
EXPECTED = {"kik": 9192, "kln": 4837, "luo": 7437,
            "mas": 3789, "som": 3925, "swa": 12553}
TOTAL_EXPECTED = sum(EXPECTED.values())  # 41733


def read_test_ids(test_root, lang):
    """Read the genuine test `id`s for a language from its parquet (no audio)."""
    import pyarrow.parquet as pq
    d = Path(test_root) / lang
    parquets = sorted(glob.glob(str(d / "**" / "*.parquet"), recursive=True))
    if not parquets:
        parquets = sorted(glob.glob(str(d / "*.parquet")))
    ids = []
    for fp in parquets:
        pf = pq.ParquetFile(fp)
        names = pf.schema_arrow.names
        id_col = "id" if "id" in names else (
            "filename" if "filename" in names else None)
        if id_col is None:
            raise SystemExit(f"no id/filename column in {fp}")
        for b in pf.iter_batches(batch_size=4096, columns=[id_col]):
            for v in b.column(0).to_pylist():
                if v is not None:
                    ids.append(str(v))
    return ids


def read_real_csv(path):
    """Read a per-language submission CSV -> dict id->prediction, + its columns."""
    with open(path, newline="") as f:
        rdr = csv.DictReader(f)
        cols = rdr.fieldnames or []
        id_col = cols[0]
        pred_col = next((c for c in cols if c.lower() in (
            "prediction", "transcription", "text", "transcript", "pred")),
            cols[-1])
        out = {}
        for r in rdr:
            out[str(r[id_col])] = (r.get(pred_col) or "")
    return out, id_col, pred_col


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-root", required=True,
                    help="root with per-language test dirs (kik/kln/.../swa)")
    ap.add_argument("--real", action="append", default=[],
                    metavar="LANG=PATH",
                    help="real per-language CSV, e.g. som=/path/sub_som.csv "
                         "(repeatable)")
    ap.add_argument("--placeholder", default="<unk>",
                    help="prediction text for languages without a real CSV "
                         "(non-null, non-whitespace; scores ~100%% WER)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--id-col", default="id")
    ap.add_argument("--lang-col", default="language")
    ap.add_argument("--pred-col", default="transcription",
                    help="prediction column name. GRADER-CONFIRMED 'transcription'"
                         " (not 'prediction'). Override only if it changes.")
    ap.add_argument("--no-language-col", action="store_true")
    ap.add_argument("--sample-submission", default=None,
                    help="copy this CSV's header exactly (overrides --*-col)")
    args = ap.parse_args()

    real_csvs = {}
    for spec in args.real:
        if "=" not in spec:
            raise SystemExit(f"--real must be LANG=PATH, got {spec!r}")
        lang, path = spec.split("=", 1)
        if lang not in LANG_CODES:
            raise SystemExit(f"unknown lang {lang!r}; expected {LANG_CODES}")
        real_csvs[lang] = path

    # resolve header
    if args.sample_submission and Path(args.sample_submission).exists():
        with open(args.sample_submission, newline="") as f:
            header = next(csv.reader(f))
        id_col = header[0]
        lang_col = next((h for h in header if h.lower() in (
            "language", "lang", "lang_code")), None)
        pred_col = next((h for h in header if h.lower() in (
            "prediction", "transcription", "text", "transcript", "pred")),
            header[-1])
        print(f"Header from sample_submission: {header}")
    else:
        id_col, lang_col, pred_col = args.id_col, args.lang_col, args.pred_col
        if args.no_language_col:
            lang_col = None
        header = [c for c in (id_col, lang_col, pred_col) if c]
        print(f"Configured header: {header}")

    all_rows = []          # (id, lang, prediction)
    seen_ids = set()
    for lang in LANG_CODES:
        test_ids = read_test_ids(args.test_root, lang)
        n_exp = EXPECTED.get(lang)
        if n_exp and len(test_ids) != n_exp:
            print(f"  [warn] {lang}: read {len(test_ids)} ids but expected "
                  f"{n_exp} — using the ids actually present in the test dir")
        if lang in real_csvs:
            preds, _, _ = read_real_csv(real_csvs[lang])
            n_fill = 0
            for tid in test_ids:
                p = preds.get(tid, "")
                if not p or not p.strip():
                    p = args.placeholder
                    n_fill += 1
                all_rows.append((tid, lang, p))
            missing = [t for t in test_ids if t not in preds]
            print(f"  {lang}: REAL ({real_csvs[lang]}) — {len(test_ids)} ids, "
                  f"{len(missing)} missing-from-csv filled, {n_fill} empty filled")
        else:
            for tid in test_ids:
                all_rows.append((tid, lang, args.placeholder))
            print(f"  {lang}: PLACEHOLDER ({args.placeholder!r}) — "
                  f"{len(test_ids)} ids")
        for tid in test_ids:
            if tid in seen_ids:
                print(f"  [warn] duplicate id across languages: {tid}")
            seen_ids.add(tid)

    # write combined CSV
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for tid, lang, pred in all_rows:
            row = {id_col: tid, pred_col: pred}
            if lang_col:
                row[lang_col] = lang
            w.writerow([row.get(h, "") for h in header])

    # validate
    print(f"\nWrote {len(all_rows)} rows -> {args.out}")
    print(f"  expected total: {TOTAL_EXPECTED}  "
          f"{'MATCH' if len(all_rows) == TOTAL_EXPECTED else 'MISMATCH!'}")
    with open(args.out, newline="") as f:
        rdr = csv.DictReader(f)
        n = 0
        empties = 0
        per_lang = {}
        for r in rdr:
            n += 1
            if not (r.get(pred_col) or "").strip():
                empties += 1
            if lang_col:
                per_lang[r[lang_col]] = per_lang.get(r[lang_col], 0) + 1
        print(f"  rows: {n}, empty predictions: {empties}")
        if lang_col:
            print(f"  per-language: {per_lang}")
        if empties:
            print("  [WARN] empty predictions present — grader will reject.")
        elif n == TOTAL_EXPECTED:
            print("  [OK] row count matches and no empty cells — submittable.")


if __name__ == "__main__":
    main()
