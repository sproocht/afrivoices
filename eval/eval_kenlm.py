#!/usr/bin/env python
"""
eval_kenlm.py — decode a Wav2Vec2-BERT CTC checkpoint with pyctcdecode + a
per-language KenLM and report WER against the greedy baseline. --sweep grids the
LM weights (alpha) and word bonus (beta) on the dev set to pick them per language.

The acoustic forward pass is run ONCE and the logits cached, so the alpha/beta
sweep is cheap (only the beam search re-runs per grid point). Greedy WER is always
reported as the no-LM reference, so you can read the LM gain directly.

pyctcdecode label conventions (canonical mapping lives in
longform_decode.massage_labels, imported here so eval and submission can't drift):
  * the CTC blank is the empty string ""  -> map <pad> to "";
  * the word boundary is a single space " " -> map the word-delimiter "|" to " ";
  * <s>/</s> (dead ids) -> single-char placeholders ␂/␃ (silences pyctcdecode's
    length>1 alphabet warning; decoding is bit-identical);
  * letters, apostrophe, ĩ/ũ, <unk> pass through unchanged.

Usage:
  # tune on dev
  python eval_kenlm.py --model-dir $BASE/Kalenjin/w2vbert/ctc_kln_run_1 \\
      --features-dir $BASE/Kalenjin/w2vbert/features --split val \\
      --kenlm $BASE/Kalenjin/lm/lm.binary --unigrams $BASE/Kalenjin/lm/unigrams.txt \\
      --sweep
  # then evaluate held-out with the chosen weights
  python eval_kenlm.py ... --split dev_test --alpha 0.5 --beta 1.5
"""
from __future__ import annotations

import argparse


# --------------------------------------------------------------------------- #
# Dependency-free WER / CER (identical to the trainers).
# --------------------------------------------------------------------------- #
def _levenshtein(ref, hyp):
    if len(ref) < len(hyp):
        ref, hyp = hyp, ref
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def _rate(refs, hyps, char=False):
    dist = tot = 0
    for r, h in zip(refs, hyps):
        ru = list(r) if char else r.split()
        hu = list(h) if char else h.split()
        dist += _levenshtein(ru, hu)
        tot += len(ru)
    return dist / tot if tot else 0.0


def _norm(s):
    return " ".join(s.split())


# --------------------------------------------------------------------------- #
# pyctcdecode decoder built from a Wav2Vec2BertProcessor's vocab.
# The label mapping is the ONE canonical implementation in longform_decode.py
# (make_submission uses the same module), so eval and submission can't drift.
# --------------------------------------------------------------------------- #
from longform_decode import massage_labels


def build_decoder(tokenizer, kenlm_path=None, unigrams=None, alpha=0.5, beta=1.5):
    from pyctcdecode import build_ctcdecoder
    labels = massage_labels(tokenizer)
    return build_ctcdecoder(labels, kenlm_model_path=kenlm_path,
                            unigrams=unigrams, alpha=alpha, beta=beta)


def load_unigrams(path):
    if not path:
        return None
    with open(path, encoding="utf-8") as f:
        return [w.strip() for w in f if w.strip()]


# --------------------------------------------------------------------------- #
# Acoustic forward pass -> cached (log-prob logits, reference) per utterance.
# --------------------------------------------------------------------------- #
def compute_logprobs(model, processor, ds, batch_size, device):
    import numpy as np
    import torch

    refs, logp = [], []
    tok = processor.tokenizer
    for start in range(0, len(ds), batch_size):
        batch = ds[start:start + batch_size]
        feats = [np.asarray(x, dtype=np.float32) for x in batch["input_features"]]
        padded = processor.feature_extractor.pad(
            [{"input_features": x} for x in feats], padding=True, return_tensors="pt")
        with torch.no_grad():
            out = model(padded["input_features"].to(device),
                        attention_mask=padded.get("attention_mask").to(device)
                        if padded.get("attention_mask") is not None else None)
        lp = torch.log_softmax(out.logits.float(), dim=-1).cpu().numpy()
        # trim each example to its own output length (mask out padded frames)
        am = padded.get("attention_mask")
        if am is not None:
            out_len = model._get_feat_extract_output_lengths(
                am.sum(-1)).cpu().numpy().astype(int)
        else:
            out_len = [lp.shape[1]] * lp.shape[0]
        for i in range(lp.shape[0]):
            logp.append(lp[i, :int(out_len[i])])
            refs.append(_norm(tok.decode(batch["labels"][i], group_tokens=False)))
    return logp, refs


def greedy_wer(processor, logp):
    import numpy as np
    ids = [lp.argmax(-1).tolist() for lp in logp]
    return [_norm(s) for s in processor.batch_decode(ids)]


def lm_decode(decoder, logp, beam_width):
    return [_norm(decoder.decode(lp, beam_width=beam_width)) for lp in logp]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True, help="trained CTC checkpoint dir")
    ap.add_argument("--model-processor", default=None,
                    help="Processor whose vocab matches the MODEL's output head. "
                         "For a per-language mono model leave unset (the features "
                         "processor is used for both). For the JOINT model, point "
                         "this at the union processor (e.g. the joint out-dir): "
                         "hypotheses + the KenLM lexicon are decoded with the union "
                         "vocab, while references use each language's own processor. "
                         "Lets you score the joint model per language single-process.")
    ap.add_argument("--features-dir", required=True,
                    help="dir with <split>/ and processor/ from 01_extract_features.py")
    ap.add_argument("--split", default="val", help="subdir under --features-dir")
    ap.add_argument("--kenlm", default=None, help="lm.binary or lm.arpa")
    ap.add_argument("--unigrams", default=None)
    ap.add_argument("--alpha", type=float, default=0.5, help="LM weight")
    ap.add_argument("--beta", type=float, default=1.5, help="word insertion bonus")
    ap.add_argument("--beam-width", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--sweep", action="store_true",
                    help="grid alpha/beta on this split (logits computed once)")
    ap.add_argument("--alphas", default="0.0,0.3,0.5,0.8,1.0")
    ap.add_argument("--betas", default="0.5,1.0,1.5,2.0")
    args = ap.parse_args()

    import torch
    from datasets import load_from_disk
    from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # refs are read with the FEATURES processor (labels are in that vocab); the
    # model's logits / KenLM lexicon are decoded with the MODEL processor (same
    # as features for a mono model; the union processor for the joint model).
    processor = Wav2Vec2BertProcessor.from_pretrained(args.features_dir + "/processor")
    mproc = (Wav2Vec2BertProcessor.from_pretrained(args.model_processor)
             if args.model_processor else processor)
    model = Wav2Vec2BertForCTC.from_pretrained(args.model_dir).to(device).eval()
    ds = load_from_disk(f"{args.features_dir}/{args.split}")
    print(f"decoding {len(ds):,} {args.split} utts on {device}"
          + (f"  (model vocab {len(mproc.tokenizer)} != refs {len(processor.tokenizer)})"
             if args.model_processor else ""))

    logp, refs = compute_logprobs(model, processor, ds, args.batch_size, device)

    g_hyp = greedy_wer(mproc, logp)
    g_wer = _rate(refs, g_hyp)
    print(f"\ngreedy (no LM):  WER {g_wer:.4f}   CER {_rate(refs, g_hyp, char=True):.4f}")

    if not args.kenlm:
        print("(no --kenlm given; greedy only)")
        return 0
    unigrams = load_unigrams(args.unigrams)

    if args.sweep:
        alphas = [float(x) for x in args.alphas.split(",")]
        betas = [float(x) for x in args.betas.split(",")]
        print(f"\nsweep alpha×beta on {args.split} (greedy WER {g_wer:.4f}):")
        best = (1e9, None)
        for a in alphas:
            row = []
            for b in betas:
                dec = build_decoder(mproc.tokenizer, args.kenlm, unigrams, a, b)
                w = _rate(refs, lm_decode(dec, logp, args.beam_width))
                row.append(w)
                if w < best[0]:
                    best = (w, (a, b))
            print("  alpha={:>4}: ".format(a)
                  + "  ".join(f"b{b}={w:.4f}" for b, w in zip(betas, row)))
        bw, (ba, bb) = best
        print(f"\nbest: alpha={ba} beta={bb} -> WER {bw:.4f} "
              f"(greedy {g_wer:.4f}, abs gain {g_wer-bw:+.4f}, "
              f"rel {100*(g_wer-bw)/g_wer:+.1f}%)")
        return 0

    dec = build_decoder(mproc.tokenizer, args.kenlm, unigrams, args.alpha, args.beta)
    l_hyp = lm_decode(dec, logp, args.beam_width)
    l_wer = _rate(refs, l_hyp)
    print(f"+KenLM (a={args.alpha},b={args.beta}): WER {l_wer:.4f}   "
          f"CER {_rate(refs, l_hyp, char=True):.4f}   "
          f"(gain {g_wer-l_wer:+.4f}, rel {100*(g_wer-l_wer)/g_wer:+.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
