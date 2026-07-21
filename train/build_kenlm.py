#!/usr/bin/env python
"""
build_kenlm.py — train a per-language word n-gram KenLM from the training
transcripts, for KenLM + pyctcdecode beam decoding of the CTC acoustic model.

Outputs (per language, in --out-dir):
  corpus.txt    one standardised transcript per line (the LM training text)
  unigrams.txt  unique words (pyctcdecode uses this to restrict/bias the lexicon)
  lm.arpa       the trained n-gram model (text ARPA)
  lm.binary     the trie-binary form (faster to load at decode; optional)
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from afri_text import LANGS, standardise


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", required=True, choices=sorted(LANGS),
                    help="Language code; selects the afri_text standardiser config.")
    ap.add_argument("--train-tsv", required=True,
                    help=".../manifests_clean/train_clean.tsv")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--text-col", default="sentence")
    ap.add_argument("--order", type=int, default=5,
                    help="n-gram order (4–5 is sensible for transcript-only LMs).")
    ap.add_argument("--prune", default="0 0 0 1 1",
                    help="lmplz --prune, one count per order (default prunes 4/5-gram "
                         "singletons). Must have --order values; trim for lower order.")
    ap.add_argument("--discount-fallback", action="store_true", default=True,
                    help="Pass lmplz --discount_fallback — needed for small "
                         "low-resource corpora where Kneser-Ney discounts are "
                         "otherwise unestimable. On by default.")
    ap.add_argument("--memory", default="20%", help="lmplz -S memory budget.")
    ap.add_argument("--keep-arpa", action="store_true", default=True,
                    help="Keep lm.arpa alongside lm.binary (pyctcdecode reads either).")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # --- 1. standardise transcripts -> corpus.txt (IDENTICAL to label text) ---
    df = pd.read_csv(args.train_tsv, sep="\t", low_memory=False)
    if args.text_col not in df.columns:
        raise SystemExit(f"--text-col {args.text_col!r} not in {list(df.columns)}")
    corpus_fp = out / "corpus.txt"
    vocab = Counter()
    n_lines = n_words = n_empty = 0
    with open(corpus_fp, "w", encoding="utf-8") as f:
        for raw in df[args.text_col].astype(str):
            s = standardise(raw, args.lang)
            if not s:
                n_empty += 1
                continue
            f.write(s + "\n")
            toks = s.split()
            vocab.update(toks)
            n_lines += 1
            n_words += len(toks)
    if n_lines == 0:
        raise SystemExit("no non-empty transcripts after standardisation")

    uni_fp = out / "unigrams.txt"
    with open(uni_fp, "w", encoding="utf-8") as f:
        for w, _ in vocab.most_common():
            f.write(w + "\n")
    print(f"[{args.lang}] corpus: {n_lines:,} lines, {n_words:,} tokens, "
          f"{len(vocab):,} unique words ({n_empty} empty dropped)")
    print(f"  wrote {corpus_fp}")
    print(f"  wrote {uni_fp}")

    # --- 2. train the LM (lmplz) -> lm.arpa, then build_binary -> lm.binary ---
    arpa_fp = out / "lm.arpa"
    bin_fp = out / "lm.binary"
    prune = args.prune.split()
    if len(prune) != args.order:
        print(f"  NOTE: --prune has {len(prune)} values for order {args.order}; "
              f"lmplz wants one per order.", file=sys.stderr)
    lmplz_cmd = (["lmplz", "-o", str(args.order), "-S", args.memory,
                  "--prune", *prune, "--text", str(corpus_fp), "--arpa", str(arpa_fp)]
                 + (["--discount_fallback"] if args.discount_fallback else []))
    bb_cmd = ["build_binary", "trie", str(arpa_fp), str(bin_fp)]

    have_lmplz = shutil.which("lmplz") and shutil.which("build_binary")
    if not have_lmplz:
        print("\nKenLM tools (lmplz/build_binary) not on PATH. Corpus is ready; "
              "run these where KenLM is built (module load kenlm, or "
              "https://github.com/kpu/kenlm):")
        print("  " + " ".join(lmplz_cmd))
        print("  " + " ".join(bb_cmd))
        return 0

    print("\n  $ " + " ".join(lmplz_cmd))
    subprocess.run(lmplz_cmd, check=True)
    print(f"  wrote {arpa_fp}")
    print("  $ " + " ".join(bb_cmd))
    subprocess.run(bb_cmd, check=True)
    print(f"  wrote {bin_fp}")
    if not args.keep_arpa:
        arpa_fp.unlink(missing_ok=True)
    print(f"\n[{args.lang}] done. Decode with:\n"
          f"  python eval_kenlm.py --model-dir <ctc_ckpt> "
          f"--features-dir <features> --kenlm {bin_fp} --unigrams {uni_fp} --sweep")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
