#!/usr/bin/env python3
"""
eval_longclip.py — measure the joint model's LONG-FORM WER, the number your
<=30 s val can't show.

The test's unscripted clips are 60–90 s; the model was trained/eval'd on <=30 s.
This builds synthetic long clips by concatenating consecutive val clips (so the
reference is exactly the concatenation of their transcripts), then decodes each
two ways:
  * CHUNKED  — window into <=chunk_sec pieces, decode each, stitch (longform_decode);
               this is what make_submission.py will do on the real test clips.
  * SINGLE   — feed the whole long clip in one pass (with an OOM guard); shows
               whether the encoder degrades / blows memory at unseen length.
and reports both against the <=30 s val baseline.

It's a PROXY (clean concatenation, not natural continuous speech), but it
isolates exactly the two failure modes that matter: does stitching recover the
transcript, and does a long sequence break the model. Per-language KenLM is
applied (same dispatch as the submission) so the numbers are deployable-comparable.

Deps: torch, transformers, soundfile, librosa, numpy, pandas, pyctcdecode,
afri_text + longform_decode (local).

Example (joint model, Somali, with its KenLM):
  python eval_longclip.py \
    --model-dir $CKPT --model-processor $BASE/_union/processor \
    --manifest $BASE/Somali/combined/manifests_clean/dev.tsv --lang-code som \
    --kenlm $BASE/Somali/lm/lm.binary --unigrams $BASE/Somali/lm/unigrams.txt \
    --alpha 0.5 --beta 0.5 --target-sec 80 --max-clips 60
  # Swahili uses greedy (no LM): add --no-lm and drop --kenlm/--unigrams.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

from afri_text import standardise
from longform_decode import build_ctc_decoder, window_audio, stitch

TARGET_SR = 16_000


# ----------------------------------------------------------------------------- WER
def _lev(ref, hyp):
    """word-level edit distance."""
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


def wer(refs, hyps):
    e = sum(_lev(r.split(), h.split()) for r, h in zip(refs, hyps))
    w = sum(len(r.split()) for r in refs)
    return e / max(1, w)


# ----------------------------------------------------------------------------- audio
def load_audio(path):
    import soundfile as sf
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != TARGET_SR:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR)
    return y


def build_long_clips(rows, target_sec, gap_sec, max_clips):
    """Greedily bundle consecutive val clips up to ~target_sec.
    rows: list of (audio_path, sentence, duration). Returns list of
    (concat_audio, concat_ref, n_parts, dur)."""
    gap = np.zeros(int(gap_sec * TARGET_SR), dtype=np.float32)
    out = []
    buf_a, buf_t, buf_d, n = [], [], 0.0, 0
    for path, sent, dur in rows:
        buf_a.append(path); buf_t.append(sent); buf_d += dur; n += 1
        if buf_d >= target_sec:
            audio = []
            for j, p in enumerate(buf_a):
                if j:
                    audio.append(gap)
                audio.append(load_audio(p))
            out.append((np.concatenate(audio), " ".join(buf_t), n, buf_d))
            buf_a, buf_t, buf_d, n = [], [], 0.0, 0
            if max_clips and len(out) >= max_clips:
                break
    return out


# ----------------------------------------------------------------------------- decode
def decode_windows(windows, model, mproc, decoder, use_lm, device, torch):
    inputs = mproc(windows, sampling_rate=TARGET_SR, return_tensors="pt", padding=True)
    feats = inputs.input_features.to(device)
    attn = inputs.get("attention_mask")
    attn = attn.to(device) if attn is not None else None
    with torch.no_grad():
        logits = model(feats, attention_mask=attn).logits
    logp = torch.log_softmax(logits.float(), dim=-1).cpu().numpy()
    if attn is not None:
        out_lens = model._get_feat_extract_output_lengths(
            attn.sum(-1)).cpu().numpy().astype(int)
    else:
        out_lens = [logp.shape[1]] * len(windows)
    texts = []
    for i in range(len(windows)):
        lp = logp[i, :int(out_lens[i])]
        if use_lm:
            texts.append(decoder.decode(lp))
        else:
            ids = lp.argmax(-1)
            texts.append(mproc.tokenizer.decode(ids, group_tokens=True))
    return texts


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--model-processor", required=True,
                    help="union processor matching the joint model's head")
    ap.add_argument("--manifest", required=True,
                    help="val manifest with audio + sentence (+ duration) columns")
    ap.add_argument("--lang-code", required=True)
    ap.add_argument("--kenlm", default=None)
    ap.add_argument("--unigrams", default=None)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--no-lm", action="store_true", help="greedy (e.g. Swahili)")
    ap.add_argument("--target-sec", type=float, default=80.0)
    ap.add_argument("--gap-sec", type=float, default=0.3)
    ap.add_argument("--chunk-sec", type=float, default=28.0)
    ap.add_argument("--overlap-sec", type=float, default=4.0)
    ap.add_argument("--max-clips", type=int, default=60)
    ap.add_argument("--skip-single", action="store_true",
                    help="skip the single-pass baseline (saves memory)")
    ap.add_argument("--audio-col", default="audio")
    ap.add_argument("--text-col", default="sentence")
    ap.add_argument("--dur-col", default="duration")
    args = ap.parse_args()

    import torch
    from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertProcessor
    device = "cuda" if torch.cuda.is_available() else "cpu"

    sep = "\t" if args.manifest.endswith((".tsv", ".txt")) else ","
    man = pd.read_csv(args.manifest, sep=sep)
    rows = [(r[args.audio_col], str(r[args.text_col]), float(r[args.dur_col]))
            for _, r in man.iterrows()
            if isinstance(r[args.audio_col], str) and os.path.isfile(r[args.audio_col])]
    print(f"{args.lang_code}: {len(rows):,} val clips -> synthesising "
          f"~{args.target_sec:.0f}s long clips")

    longs = build_long_clips(rows, args.target_sec, args.gap_sec, args.max_clips)
    if not longs:
        sys.exit("no long clips built (manifest too small or audio paths missing)")
    durs = [d for *_, d in longs]
    print(f"  built {len(longs)} long clips, mean {np.mean(durs):.1f}s "
          f"(min {min(durs):.0f}, max {max(durs):.0f}), "
          f"mean {np.mean([n for _, _, n, _ in longs]):.1f} parts")

    mproc = Wav2Vec2BertProcessor.from_pretrained(args.model_processor)
    model = Wav2Vec2BertForCTC.from_pretrained(args.model_dir).to(device).eval()
    use_lm = not args.no_lm
    decoder = (build_ctc_decoder(mproc.tokenizer, args.kenlm, args.unigrams,
                                 args.alpha, args.beta) if use_lm else None)
    mode = (f"KenLM a={args.alpha} b={args.beta}" if use_lm else "greedy")
    print(f"  decode: {mode}, windows {args.chunk_sec}s / {args.overlap_sec}s overlap\n")

    refs, hyp_chunk, hyp_single = [], [], []
    for ci, (audio, ref, nparts, dur) in enumerate(longs):
        refs.append(standardise(ref, args.lang_code))
        wins = window_audio(audio, TARGET_SR, args.chunk_sec, args.overlap_sec)
        texts = decode_windows(wins, model, mproc, decoder, use_lm, device, torch)
        hyp_chunk.append(standardise(stitch(texts), args.lang_code))
        if not args.skip_single:
            try:
                t = decode_windows([audio], model, mproc, decoder, use_lm, device, torch)
                hyp_single.append(standardise(t[0], args.lang_code))
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                hyp_single.append("")          # OOM at full length -> the failure mode
                print(f"  [oom] clip {ci} ({dur:.0f}s, {len(wins)} windows) OOM in "
                      "single pass — exactly why chunking is needed", flush=True)
        if (ci + 1) % 10 == 0:
            print(f"  {ci + 1}/{len(longs)} decoded", flush=True)

    print("\n" + "=" * 66)
    print(f"LONG-FORM WER — {args.lang_code}  ({len(longs)} clips, ~{np.mean(durs):.0f}s each)")
    print("=" * 66)
    print(f"  CHUNKED (deployable path): {wer(refs, hyp_chunk):.4f}")
    if not args.skip_single:
        n_oom = sum(1 for h in hyp_single if h == "")
        print(f"  SINGLE-PASS:               {wer(refs, hyp_single):.4f}"
              + (f"   ({n_oom} OOM'd)" if n_oom else ""))
    print("  (compare to this language's <=30s val WER — the gap is your long-form tax)")
    print("=" * 66)
    return 0


if __name__ == "__main__":
    sys.exit(main())
