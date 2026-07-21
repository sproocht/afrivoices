#!/usr/bin/env python
"""dump_hyps.py — decode a manifest with the joint CTC model + per-language
KenLM and dump per-utterance results:

    utt_id  ref  hyp  wer  cer  n_ref_words

The output TSV feeds (a) the domain-x-type cross-tab and (b)
word_error_profile.py. Standalone: does not import eval_slices/longform_decode.

Usage (MeluXina, 1 GPU):
  python dump_hyps.py \
      --model-dir $CKPT --model-processor $BASE/_union/processor \
      --manifest $BASE/$lang/manifests_clean/dev.tsv --lang-code $langcode \
      --kenlm $BASE/$lang/lm/lm.binary --unigrams $BASE/$lang/lm/unigrams.txt \
      --out ${langcode}_dump.tsv

Smoke test first:  add  --limit 64
"""

import argparse
import os
import sys
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch
import torchaudio

from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertProcessor
from pyctcdecode import build_ctcdecoder

try:
    from afri_text import standardise
except ImportError:
    sys.exit("ERROR: run from the hackathon repo root so afri_text imports "
             "(ref text must match the training normalisation).")

SR = 16000


def levenshtein(a, b):
    """Edit distance between two sequences (lists or strings)."""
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


def wer_cer(ref: str, hyp: str):
    rw, hw = ref.split(), hyp.split()
    w = levenshtein(rw, hw) / max(len(rw), 1)
    c = levenshtein(list(ref), list(hyp)) / max(len(ref), 1)
    return w, c, len(rw)


def build_decoder(processor, kenlm_path, unigrams_path, alpha, beta):
    try:  # canonical mapping shared with make_submission/eval_kenlm
        from longform_decode import massage_labels
        labels = massage_labels(processor.tokenizer)
    except ImportError:  # standalone fallback, same mapping
        tok = processor.tokenizer
        vocab = tok.get_vocab()
        labels = [t for t, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
        sub = {tok.pad_token: "",
               getattr(tok, "word_delimiter_token", "|"): " ",
               getattr(tok, "bos_token", "<s>"): "\u2402",
               getattr(tok, "eos_token", "</s>"): "\u2403"}
        labels = [sub.get(t, t) for t in labels]
    unigrams = None
    if unigrams_path:
        with open(unigrams_path) as f:
            unigrams = [w.strip() for w in f if w.strip()]
    return build_ctcdecoder(labels, kenlm_model_path=kenlm_path,
                            unigrams=unigrams, alpha=alpha, beta=beta)


def load_audio(path):
    wav, sr = torchaudio.load(path)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    if sr != SR:
        wav = torchaudio.functional.resample(wav, sr, SR)
    return wav.squeeze(0).numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--model-processor", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--lang-code", required=True)
    p.add_argument("--kenlm", required=True)
    p.add_argument("--unigrams", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--beta", type=float, default=0.5)
    p.add_argument("--batch-size", type=int, default=16,
                   help="acoustic-model batch")
    p.add_argument("--decode-chunk", type=int, default=320,
                   help="clips per pyctcdecode pool batch")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="smoke test: first N")
    p.add_argument("--remap", default=None, help="OLDPREFIX=NEWPREFIX paths")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    df = pd.read_csv(args.manifest, sep="\t", dtype=str)
    df["duration"] = df["duration"].astype(float)
    if args.remap:
        old, new = args.remap.split("=", 1)
        df["audio"] = df["audio"].str.replace(old, new, regex=False)
    if args.limit:
        df = df.head(args.limit)

    # eager path check (the cross-host trap)
    missing = [p_ for p_ in df["audio"].head(20) if not os.path.exists(p_)]
    if missing:
        sys.exit(f"ERROR: {len(missing)}/20 probed audio paths missing "
                 f"(first: {missing[0]}). Use --remap.")

    df = df.sort_values("duration").reset_index(drop=True)
    print(f"{args.lang_code}: {len(df)} clips | device {device}")

    processor = Wav2Vec2BertProcessor.from_pretrained(args.model_processor)
    model = Wav2Vec2BertForCTC.from_pretrained(
        args.model_dir, torch_dtype=torch.float16).to(device).eval()
    decoder = build_decoder(processor, args.kenlm, args.unigrams,
                            args.alpha, args.beta)
    print(f"  decode: KenLM a={args.alpha} b={args.beta}")

    rows, pending_logits, pending_meta = [], [], []
    ctx = get_context("fork")
    pool = ctx.Pool(args.workers)

    def flush():
        nonlocal pending_logits, pending_meta
        if not pending_logits:
            return
        hyps = decoder.decode_batch(pool, pending_logits,
                                    beam_width=100)
        for meta, hyp in zip(pending_meta, hyps):
            utt_id, ref = meta
            hyp = " ".join(hyp.split())
            w, c, nw = wer_cer(ref, hyp)
            rows.append((utt_id, ref, hyp, w, c, nw))
        print(f"  {len(rows)}/{len(df)} decoded")
        pending_logits, pending_meta = [], []

    with torch.inference_mode():
        for start in range(0, len(df), args.batch_size):
            batch = df.iloc[start:start + args.batch_size]
            audios, metas = [], []
            for r in batch.itertuples(index=False):
                try:
                    audios.append(load_audio(r.audio))
                    metas.append(
                        (r.utt_id,
                         standardise(str(r.sentence), args.lang_code)))
                except Exception as e:
                    print(f"  SKIP {r.utt_id}: {type(e).__name__}: {e}",
                          file=sys.stderr)
            if not audios:
                continue
            feats = processor(audios, sampling_rate=SR, padding=True,
                              return_tensors="pt")
            mask = feats.attention_mask.to(device)
            logits = model(
                input_features=feats.input_features.to(device,
                                                       torch.float16),
                attention_mask=mask).logits.float()
            # trim padded frames per clip (uniform downsampling => proportional)
            T = logits.shape[1]
            frac = mask.sum(-1).float() / mask.shape[1]
            out_lens = torch.clamp(torch.ceil(frac * T), max=T).long()
            for b in range(logits.shape[0]):
                pending_logits.append(
                    logits[b, :out_lens[b]].cpu().numpy())
                pending_meta.append(metas[b])
            if len(pending_logits) >= args.decode_chunk:
                flush()
        flush()
    pool.close()
    pool.join()

    out = pd.DataFrame(rows, columns=["utt_id", "ref", "hyp", "wer",
                                      "cer", "n_ref_words"])
    out.to_csv(args.out, sep="\t", index=False)
    n = out["n_ref_words"].sum()
    print(f"\nwrote {args.out}  ({len(out)} clips)")
    print(f"pooled WER {(out['wer']*out['n_ref_words']).sum()/n:.4f} | "
          f"macro-clip WER {out['wer'].mean():.4f} | "
          f"mean CER {out['cer'].mean():.4f}")


if __name__ == "__main__":
    main()
