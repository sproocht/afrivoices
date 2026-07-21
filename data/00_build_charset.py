#!/usr/bin/env python
"""
Stage 00 — Build the CTC character vocabulary (vocab.json) for the AfriVoices
unified Wav2Vec2-BERT model.

Two modes:

  PER-LANGUAGE (default): read one language's train TSV, standardise `sentence`
  with that language's rule (afri_text.standardise(text, lang)), and freeze a
  per-language vocab.json sized to its charset. Use --scan-extra to check the
  dev/test TSV for characters the train vocab misses (report-only).

      python 00_build_charset.py --lang kik \
          --train-tsv kik_train.tsv --out kik/vocab.json \
          --scan-extra kik_val.tsv

  UNION: merge several locked per-language vocab.json files into ONE combined
  head for the joint model. Run this AFTER you have inspected and locked each
  language's vocab.

      python 00_build_charset.py --union som/vocab.json swa/vocab.json \
          kik/vocab.json luo/vocab.json kln/vocab.json mas/vocab.json \
          --out union/vocab.json

"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from afri_text import LANGS, SPECIAL_TOKENS, classify, standardise


def _write_vocab(chars: list[str], out_path: Path, word_delim: str,
                 unk: str, pad: str) -> dict:
    vocab = {c: i for i, c in enumerate(chars)}
    vocab[word_delim] = len(vocab)   # space -> "|"
    vocab[unk] = len(vocab)
    vocab[pad] = len(vocab)          # CTC blank == pad
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)
    return vocab


def _real_chars(vocab_path: Path) -> set[str]:
    """Characters in a per-language vocab.json, excluding special tokens."""
    with vocab_path.open(encoding="utf-8") as f:
        vocab = json.load(f)
    specials = set(SPECIAL_TOKENS) | {" "}
    return {k for k in vocab if k not in specials}


def build_one(args) -> int:
    if args.lang not in LANGS:
        sys.exit(f"ERROR: --lang must be one of {sorted(LANGS)} (got {args.lang!r})")
    tsv = Path(args.train_tsv)
    if not tsv.exists():
        sys.exit(f"ERROR: {tsv} not found")

    df = pd.read_csv(tsv, sep="\t")
    if args.text_col not in df.columns:
        sys.exit(f"ERROR: column '{args.text_col}' not in {tsv.name}; "
                 f"have {list(df.columns)}")

    sents = df[args.text_col].dropna().astype(str).map(
        lambda s: standardise(s, args.lang))

    char_counts: Counter[str] = Counter()
    for s in sents:
        char_counts.update(s)
    space_n = char_counts.pop(" ", 0)

    chars = sorted(char_counts)
    out_path = Path(args.out)
    vocab = _write_vocab(chars, out_path, args.word_delim, args.unk, args.pad)

    # ---- report (grouped by character class) ------------------------------
    lines = [
        f"Source TSV     : {tsv}",
        f"Language       : {args.lang} (fold_diacritics="
        f"{LANGS[args.lang].fold_diacritics})",
        f"Utterances     : {len(sents):,}",
        f"Vocab size     : {len(vocab)} (incl. {args.word_delim} {args.unk} {args.pad})",
        f"pad/blank id   : {vocab[args.pad]}",
        "",
        "char\tcount\tclass",
        f"<space>\t{space_n:,}\tspace",
    ]
    for c in chars:
        lines.append(f"{c}\t{char_counts[c]:,}\t{classify(c)}")
    report = "\n".join(lines)
    (out_path.with_name("charset_report.txt")).write_text(report + "\n",
                                                          encoding="utf-8")
    print(report)
    print(f"\nWrote {out_path}  ({len(vocab)} symbols)")
    print(f"Wrote {out_path.with_name('charset_report.txt')}")

    # ---- sanity / locking guidance ----------------------------------------
    present = set(chars)
    junk = {c for c in present if classify(c).endswith("(JUNK?)")}
    marks = {c for c in present if classify(c) == "combining-mark"}
    nonascii = {c for c in present if classify(c) == "latin-letter"}

    if junk:
        print(f"\nWARNING: non-Latin / symbol characters survived "
              f"(remove from vocab.json before locking): {sorted(junk)}",
              file=sys.stderr)
    if LANGS[args.lang].fold_diacritics:
        leftover = nonascii | marks
        if leftover:
            print(f"\nWARNING: fold language but non-ASCII letters/marks remain "
                  f"(unexpected): {sorted(leftover)}", file=sys.stderr)
        else:
            print(f"\nOK: clean ASCII charset for {args.lang}.")
    else:
        if nonascii or marks:
            print(f"\nINSPECT ({args.lang}, keep-marks): confirm these are real "
                  f"orthography, then lock the vocab:")
            if nonascii:
                print(f"  non-ASCII Latin letters: {sorted(nonascii)}")
            if marks:
                print(f"  combining marks (tone?): {sorted(marks)} "
                      f"-> decide keep vs fold")
        else:
            print(f"\nNOTE ({args.lang}): only ASCII letters observed "
                  f"(no special orthography in this split).")

    # ---- scan-extra (dev/test coverage, report-only) ----------------------
    if args.scan_extra:
        train_set = present
        any_new = False
        for p in args.scan_extra:
            ep = Path(p)
            if not ep.exists():
                print(f"scan-extra: {ep} not found, skipping", file=sys.stderr)
                continue
            edf = pd.read_csv(ep, sep="\t")
            if args.text_col not in edf.columns:
                print(f"scan-extra: no '{args.text_col}' in {ep.name}, skipping",
                      file=sys.stderr)
                continue
            ecur: Counter[str] = Counter()
            for s in edf[args.text_col].dropna().astype(str):
                ecur.update(standardise(s, args.lang))
            ecur.pop(" ", None)
            new = sorted(set(ecur) - train_set)
            if new:
                any_new = True
                print(f"\nscan-extra: {len(new)} char(s) in {ep.name} not in train "
                      f"[REPORT-ONLY]:")
                for c in new:
                    print(f"    {c!r}  x{ecur[c]:,}  <- {classify(c)}")
        if not any_new:
            print(f"\nscan-extra: no new characters in {args.scan_extra} beyond "
                  f"train — train vocab already covers them.")
    return 0


def build_union(args) -> int:
    paths = [Path(p) for p in args.union]
    missing = [p for p in paths if not p.exists()]
    if missing:
        sys.exit(f"ERROR: missing vocab files: {missing}")

    per_file = {p: _real_chars(p) for p in paths}
    union = set().union(*per_file.values())
    chars = sorted(union)

    out_path = Path(args.out)
    vocab = _write_vocab(chars, out_path, args.word_delim, args.unk, args.pad)

    # which input(s) contribute each char (provenance diagnostic)
    owners = {c: [p.parent.name or p.stem for p in paths if c in per_file[p]]
              for c in chars}
    lines = [
        f"UNION of {len(paths)} vocab files -> {len(vocab)} symbols "
        f"(incl. {args.word_delim} {args.unk} {args.pad})",
        f"pad/blank id   : {vocab[args.pad]}",
        "",
        "per-input character counts:",
    ]
    for p in paths:
        lines.append(f"  {p}: {len(per_file[p])} chars")
    lines.append("")
    lines.append("char\tclass\tin")
    for c in chars:
        lines.append(f"{c}\t{classify(c)}\t{','.join(owners[c])}")
    report = "\n".join(lines)
    (out_path.with_name("union_charset_report.txt")).write_text(report + "\n",
                                                               encoding="utf-8")
    print(report)
    print(f"\nWrote {out_path}  ({len(vocab)} symbols)")

    # flag chars unique to a single language (often a lock/junk decision point)
    unique = {c: owners[c][0] for c in chars if len(owners[c]) == 1}
    if unique:
        print(f"\nNOTE: {len(unique)} char(s) unique to one language:")
        for c, owner in sorted(unique.items()):
            print(f"    {c!r} ({classify(c)}) only in {owner}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", default=None,
                    help=f"ISO-639-3 language for per-language build "
                         f"({sorted(LANGS)}).")
    ap.add_argument("--train-tsv", default=None,
                    help="Train TSV (per-language build; charset from TRAIN only).")
    ap.add_argument("--union", nargs="+", default=None,
                    help="Merge these per-language vocab.json files into one head.")
    ap.add_argument("--out", default="vocab.json", help="Output vocab.json path.")
    ap.add_argument("--text-col", default="sentence")
    ap.add_argument("--scan-extra", nargs="+", default=None,
                    help="Per-language build: dev/test TSV(s) to report (not add) "
                         "characters missing from the train vocab.")
    ap.add_argument("--word-delim", default="|")
    ap.add_argument("--unk", default="<unk>")
    ap.add_argument("--pad", default="<pad>", help="CTC blank / pad token.")
    args = ap.parse_args()

    if args.union:
        return build_union(args)
    if not args.lang or not args.train_tsv:
        sys.exit("ERROR: per-language build needs --lang and --train-tsv "
                 "(or use --union to merge locked vocabs).")
    return build_one(args)


if __name__ == "__main__":
    raise SystemExit(main())
