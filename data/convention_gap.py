#!/usr/bin/env python
"""convention_gap.py — quantify how much WER is orthographic convention
variance in the references, and how much is recoverable by deterministically
emitting the MAJORITY variant of each spelling family.

Input: the per-utterance dump from dump_hyps.py (utt_id, ref, hyp, ...).
Optionally --train-tsv to derive majority forms from the (larger) training
transcripts instead of the dev refs.

Collapse rules (per language) map a word to a variance-family key:
  kln : strip apostrophe; fold voicing b->p, g->k, d->t; collapse vowel runs
  mas : strip apostrophe; collapse vowel runs
(voicing is allophonic in Kalenjin; apostrophe = velar-nasal marking; vowel
length is contrastive but under-marked by transcribers — the collapse is a
DIAGNOSTIC key, not a proposed output orthography.)

Reports:
  1. WER_raw            — as scored today
  2. WER_rule_X         — both sides collapsed by each rule alone (solo share)
  3. WER_collapsed      — both sides fully collapsed = variance ceiling
  4. WER_hyp_majority   — hyp words rewritten to their family's majority
                          surface form, refs UNTOUCHED = deployable estimate
                          (what majority-matching would score on the real metric)
  5. top variance families by error mass, with surface-form counts

Usage:
  python convention_gap.py --dump kln_dump.tsv --lang-code kln \
      --train-tsv $BASE/Kalenjin/manifests_clean/train_clean.tsv
  python convention_gap.py --dump mas_dump.tsv --lang-code mas \
      --train-tsv $BASE/Maasai/manifests_clean/train_clean.tsv
"""

import argparse
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

try:
    from afri_text import standardise
except ImportError:
    standardise = None


# ---------------------------------------------------------------- collapse rules
def strip_apostrophe(w):
    return w.replace("'", "")


def fold_voicing(w):  # kln: allophonic stops
    return w.translate(str.maketrans({"b": "p", "g": "k", "d": "t"}))


def collapse_vowels(w):
    return re.sub(r"([aeiou])\1+", r"\1", w)


RULES = {
    "kln": [("apostrophe", strip_apostrophe),
            ("voicing", fold_voicing),
            ("vowel_len", collapse_vowels)],
    "mas": [("apostrophe", strip_apostrophe),
            ("vowel_len", collapse_vowels)],
}


def make_key(word, rules):
    for _, fn in rules:
        word = fn(word)
    return word


# ---------------------------------------------------------------- WER
def levenshtein(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = np.arange(len(b) + 1)
    for i, ca in enumerate(a, 1):
        cur = np.empty(len(b) + 1, dtype=np.int64)
        cur[0] = i
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1,
                         prev[j - 1] + (ca != cb))
        prev = cur
    return int(prev[-1])


def corpus_wer(refs_words, hyps_words):
    dist = sum(levenshtein(r, h) for r, h in zip(refs_words, hyps_words))
    tot = sum(len(r) for r in refs_words)
    return dist / max(tot, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dump", required=True, help="TSV from dump_hyps.py")
    p.add_argument("--lang-code", required=True, choices=list(RULES))
    p.add_argument("--train-tsv", default=None,
                   help="training manifest; majority forms derived from its "
                        "sentence column (falls back to dump refs)")
    p.add_argument("--top", type=int, default=25)
    args = p.parse_args()

    rules = RULES[args.lang_code]
    df = pd.read_csv(args.dump, sep="\t", dtype=str).fillna("")
    refs = [r.split() for r in df["ref"]]
    hyps = [h.split() for h in df["hyp"]]

    # ---- majority surface form per family, from train (or dump refs) --------
    if args.train_tsv:
        tr = pd.read_csv(args.train_tsv, sep="\t", dtype=str)
        sents = tr["sentence"].astype(str)
        if standardise is not None:
            sents = [standardise(s, args.lang_code) for s in sents]
        corpus_words = Counter(w for s in sents for w in str(s).split())
        src = "train transcripts"
    else:
        corpus_words = Counter(w for r in refs for w in r)
        src = "dump refs"
    families = defaultdict(Counter)
    for w, c in corpus_words.items():
        families[make_key(w, rules)][w] += c
    majority = {k: fam.most_common(1)[0][0] for k, fam in families.items()}
    multi = {k: fam for k, fam in families.items() if len(fam) > 1}
    print(f"majority forms from {src}: {len(families)} families, "
          f"{len(multi)} with >1 surface form")

    # ---- the four WER lenses ------------------------------------------------
    wer_raw = corpus_wer(refs, hyps)
    print(f"\nWER_raw            {wer_raw:.4f}")
    for name, fn in rules:
        w = corpus_wer([[fn(x) for x in r] for r in refs],
                       [[fn(x) for x in h] for h in hyps])
        print(f"WER_{name:<14} {w:.4f}   (solo delta {wer_raw - w:+.4f})")
    ck = lambda ws: [make_key(x, rules) for x in ws]
    wer_coll = corpus_wer([ck(r) for r in refs], [ck(h) for h in hyps])
    print(f"WER_collapsed      {wer_coll:.4f}   "
          f"(variance ceiling: {wer_raw - wer_coll:+.4f} of WER is convention)")

    rewrite = lambda ws: [majority.get(make_key(x, rules), x) for x in ws]
    wer_maj = corpus_wer(refs, [rewrite(h) for h in hyps])
    print(f"WER_hyp_majority   {wer_maj:.4f}   "
          f"(deployable: {wer_raw - wer_maj:+.4f} vs raw, refs untouched)")

    # ---- where the variance lives -------------------------------------------
    # error mass per family: ref/hyp word pairs that differ raw but share a key
    fam_err = Counter()
    for r, h in zip(refs, hyps):
        # cheap positional pairing via word alignment on keys would be ideal;
        # approximation: count ref words whose raw form is a minority variant
        for w in r:
            k = make_key(w, rules)
            if k in multi and w != majority.get(k, w):
                fam_err[k] += 1
    print(f"\ntop families by minority-variant ref occurrences "
          f"(ref uses non-majority spelling -> unwinnable today):")
    for k, c in fam_err.most_common(args.top):
        fam = families[k]
        tot = sum(fam.values())
        forms = ", ".join(f"{w}:{n} ({n/tot:.0%})"
                          for w, n in fam.most_common(4))
        print(f"  {c:>5}  [{k}]  {forms}")


if __name__ == "__main__":
    main()
