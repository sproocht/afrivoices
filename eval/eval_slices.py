#!/usr/bin/env python3
"""
eval_slices.py — break a language's WER *and* CER down by metadata slice, so you
can see WHERE the errors live instead of staring at one aggregate number.

Reports, for the val manifest:
  * overall (<=30s)            WER / CER / n
  * by --slice-by columns:     e.g. type -> scripted / unscripted,
                                    dialect -> Mogadishu / Maxatire
  * (optional) LONG-FORM:      synthetic 60-90s clips, chunked-decoded
                               (the deployable path; what the test actually scores)

Why this first: Somali's 0.546 is a <=30s number, but its test is ~80% long
unscripted — so the slice that drives the leaderboard is unmeasured. And the
WER-vs-CER split per slice diagnoses the cause: CER tracking WER => acoustic;
CER << WER => word-boundary/spelling; a dialect gap => standardisation. That tells
you which lever (data / labels / decoding) is worth pulling.

Decodes from the manifest + audio (not cached features) so the slice metadata
(type/dialect/duration) travels with each clip. Greedy or per-language KenLM, same
dispatch as the submission. Reuses longform_decode + eval_longclip helpers so the
numbers match the submission and the long-clip tool.

Deps: torch, transformers, soundfile, librosa, numpy, pandas, pyctcdecode,
afri_text + longform_decode + eval_longclip (local).

Example:
  python eval_slices.py --model-dir $CKPT --model-processor $BASE/_union/processor \
    --manifest $BASE/Somali/combined/manifests_clean/dev.tsv --lang-code som \
    --kenlm $BASE/Somali/lm/lm.binary --unigrams $BASE/Somali/lm/unigrams.txt \
    --slice-by type dialect --long-form
"""

import argparse
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

from afri_text import standardise
from longform_decode import build_ctc_decoder, window_audio, stitch
from eval_longclip import load_audio, decode_windows, build_long_clips, TARGET_SR


# ----------------------------------------------------------------------------- rates
def _lev(ref, hyp):
    n, m = len(ref), len(hyp)
    if n == 0:
        return m
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1,
                         prev[j - 1] + (ref[i - 1] != hyp[j - 1]))
        prev = cur
    return prev[m]


def errs(ref, hyp):
    """(word_err, word_n, char_err, char_n) for one pair."""
    rw, hw = ref.split(), hyp.split()
    return (_lev(rw, hw), len(rw), _lev(list(ref), list(hyp)), len(ref))


def rate_block(pairs):
    """pairs: list of (ref, hyp) -> (WER, CER, n)."""
    we = wn = ce = cn = 0
    for r, h in pairs:
        a, b, c, d = errs(r, h)
        we += a; wn += b; ce += c; cn += d
    return (we / max(1, wn), ce / max(1, cn), len(pairs))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--model-processor", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--lang-code", required=True)
    ap.add_argument("--kenlm", default=None)
    ap.add_argument("--unigrams", default=None)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--no-lm", action="store_true")
    ap.add_argument("--slice-by", nargs="*", default=["type", "dialect"],
                    help="metadata columns to break WER/CER down by")
    ap.add_argument("--long-form", action="store_true",
                    help="also report synthetic long-clip WER/CER (chunked path)")
    ap.add_argument("--target-sec", type=float, default=80.0)
    ap.add_argument("--chunk-sec", type=float, default=28.0)
    ap.add_argument("--overlap-sec", type=float, default=4.0)
    ap.add_argument("--max-long-clips", type=int, default=60)
    ap.add_argument("--audio-col", default="audio")
    ap.add_argument("--text-col", default="sentence")
    ap.add_argument("--dur-col", default="duration")
    ap.add_argument("--max-clips", type=int, default=0, help="cap short-clip eval (debug)")
    args = ap.parse_args()

    import torch
    from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertProcessor
    device = "cuda" if torch.cuda.is_available() else "cpu"

    sep = "\t" if args.manifest.endswith((".tsv", ".txt")) else ","
    man = pd.read_csv(args.manifest, sep=sep)
    man = man[man[args.audio_col].map(lambda p: isinstance(p, str) and os.path.isfile(p))]
    if args.max_clips:
        man = man.head(args.max_clips)
    print(f"{args.lang_code}: {len(man):,} val clips  | slices: {args.slice_by}")

    mproc = Wav2Vec2BertProcessor.from_pretrained(args.model_processor)
    model = Wav2Vec2BertForCTC.from_pretrained(args.model_dir).to(device).eval()
    use_lm = not args.no_lm
    decoder = (build_ctc_decoder(mproc.tokenizer, args.kenlm, args.unigrams,
                                 args.alpha, args.beta) if use_lm else None)
    print(f"  decode: {'greedy' if args.no_lm else f'KenLM a={args.alpha} b={args.beta}'}\n")

    # decode every clip once, keep (ref, hyp) + its slice metadata
    BATCH = 16
    recs = []           # (ref, hyp, {col: value})
    rows = man.to_dict("records")
    for s in range(0, len(rows), BATCH):
        chunk = rows[s:s + BATCH]
        arrays = [load_audio(r[args.audio_col]) for r in chunk]
        # all val clips are <=30s, so one window each
        texts = decode_windows(arrays, model, mproc, decoder, use_lm, device, torch)
        for r, h in zip(chunk, texts):
            ref = standardise(str(r[args.text_col]), args.lang_code)
            hyp = standardise(h, args.lang_code)
            meta = {c: (str(r[c]) if c in r and pd.notna(r[c]) else "?")
                    for c in args.slice_by}
            recs.append((ref, hyp, meta))
        if (s // BATCH) % 20 == 0:
            print(f"  {min(s + BATCH, len(rows))}/{len(rows)} decoded", flush=True)

    # ---- report ----
    def line(label, pairs):
        w, c, n = rate_block(pairs)
        print(f"    {label:<22} WER {w:.4f}   CER {c:.4f}   (n={n:,})")

    print("\n" + "=" * 70)
    print(f"SLICED WER/CER — {args.lang_code}  (<=30s val)")
    print("=" * 70)
    line("OVERALL", [(r, h) for r, h, _ in recs])
    for col in args.slice_by:
        print(f"  by {col}:")
        groups = defaultdict(list)
        for r, h, m in recs:
            groups[m.get(col, "?")].append((r, h))
        for val in sorted(groups, key=lambda k: -len(groups[k])):
            line(val, groups[val])

    if args.long_form:
        print("  long-form (synthetic, chunked decode):")
        lf_rows = [(r[args.audio_col], str(r[args.text_col]), float(r[args.dur_col]))
                   for r in rows]
        longs = build_long_clips(lf_rows, args.target_sec, 0.3, args.max_long_clips)
        pairs = []
        for audio, ref, nparts, dur in longs:
            wins = window_audio(audio, TARGET_SR, args.chunk_sec, args.overlap_sec)
            texts = decode_windows(wins, model, mproc, decoder, use_lm, device, torch)
            pairs.append((standardise(ref, args.lang_code),
                          standardise(stitch(texts), args.lang_code)))
        line(f"~{args.target_sec:.0f}s clips", pairs)
    print("=" * 70)
    print("Read: CER≈WER/2-ish => acoustic-bound (more/better audio). CER<<WER => "
          "boundary/spelling (labels/standardiser). A dialect gap => spelling "
          "convention mismatch. unscripted>>scripted and long-form>>both => the "
          "register/length the test is made of.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
