#!/usr/bin/env python
"""
eval_kenlm.py — decode a Wav2Vec2-BERT CTC checkpoint with pyctcdecode + a
per-language KenLM and report WER against the greedy baseline. --sweep grids the
LM weights (alpha) and word bonus (beta) on the dev set to pick them per language.

v2 (Jul 2026) — per-slice sweeping + test-weighted selection:
  * --sweep-slices COL   partition the sweep by a metadata column (e.g. 'type'
    -> scripted / unscripted). Slice values come from the features dataset if
    the column survived 01_extract_features, else are joined from --manifest
    on --id-col (dataset must carry utt_id for the join). Logits are still
    computed once; slicing is just index masks, so per-slice sweeping is
    nearly free on top of the flat sweep.
  * --test-weights 'scripted=0.33,unscripted=0.67'   TEST-composition duration
    weights (words~=duration approximation). Two selections are reported:
      FLAT     the single (alpha,beta) minimising the weighted mix — corrects
               the dev-composition bias of the plain pooled sweep (dev's
               scripted share is not the test's);
      PER-TYPE each slice at its own optimum, i.e. what per-type decoding in
               make_submission.py would buy. Ship it only if the gain over
               FLAT clears noise (~0.2 pts); otherwise ship FLAT.
  * --workers N          decode each grid point with decoder.decode_batch on a
    fork pool. The pool is created fresh AFTER each decoder is built, so the
    forked workers always see that grid point's alpha/beta (never reuse a pool
    across reset_params — COW-forked LM state would go stale).
  * default --betas now include 0.0 (all four sweeps so far chose beta=0.0).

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
  # flat sweep (unchanged behaviour)
  python eval_kenlm.py --model-dir $BASE/Kalenjin/w2vbert/ctc_kln_run_1 \\
      --features-dir $BASE/Kalenjin/w2vbert/features --split val \\
      --kenlm $BASE/Kalenjin/lm/lm.binary --unigrams $BASE/Kalenjin/lm/unigrams.txt \\
      --sweep
  # per-type sweep + test-weighted selection (joint model, Dholuo)
  python eval_kenlm.py --model-dir $CKPT --model-processor $BASE/_union/processor \\
      --features-dir $BASE/Dholuo/w2vbert/features --split val \\
      --kenlm $BASE/Dholuo/lm/lm.binary --unigrams $BASE/Dholuo/lm/unigrams.txt \\
      --sweep --sweep-slices type --manifest $BASE/Dholuo/manifests_clean/dev.tsv \\
      --test-weights scripted=0.33,unscripted=0.67 --workers 16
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


def _pair_counts(refs, hyps):
    """Per-utterance (word_errs, word_n) so slice WERs aggregate exactly."""
    out = []
    for r, h in zip(refs, hyps):
        ru, hu = r.split(), h.split()
        out.append((_levenshtein(ru, hu), len(ru)))
    return out


def _pooled(counts, idxs):
    e = sum(counts[i][0] for i in idxs)
    n = sum(counts[i][1] for i in idxs)
    return e / n if n else 0.0


def parse_weights(spec):
    """'scripted=0.33,unscripted=0.67' -> normalised dict."""
    if not spec:
        return None
    w = {}
    for part in spec.split(","):
        k, v = part.split("=")
        w[k.strip()] = float(v)
    s = sum(w.values())
    if s <= 0:
        raise ValueError("--test-weights must sum to > 0")
    return {k: v / s for k, v in w.items()}


def get_slice_labels(ds, col, manifest_path, id_col):
    """Slice value per dataset row, in dataset order (= logits/refs order)."""
    cols = set(ds.column_names)
    if col in cols:
        return [str(x) for x in ds[col]]
    if manifest_path:
        if id_col not in cols:
            raise SystemExit(
                f"--sweep-slices: '{col}' is not a features-dataset column and "
                f"'{id_col}' isn't either, so --manifest can't be joined. "
                f"Dataset columns: {sorted(cols)}. Either re-extract features "
                f"keeping '{col}'/'{id_col}', or drop --sweep-slices.")
        import pandas as pd
        sep = "\t" if manifest_path.endswith((".tsv", ".txt")) else ","
        man = pd.read_csv(manifest_path, sep=sep, dtype=str)
        for c in (id_col, col):
            if c not in man.columns:
                raise SystemExit(f"--manifest lacks column '{c}' "
                                 f"(has: {list(man.columns)})")
        lut = dict(zip(man[id_col], man[col]))
        ids = ds[id_col]
        vals = [str(lut.get(i, "?")) for i in ids]
        n_miss = sum(1 for v in vals if v == "?")
        if n_miss:
            print(f"  WARNING: {n_miss}/{len(vals)} dataset ids not found in "
                  f"--manifest -> slice '?' (excluded from weighted selection)")
        return vals
    raise SystemExit(
        f"--sweep-slices: '{col}' not in the features dataset "
        f"(columns: {sorted(cols)}). Pass --manifest <dev.tsv> to join it "
        f"via '{id_col}'.")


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
    ids = [lp.argmax(-1).tolist() for lp in logp]
    return [_norm(s) for s in processor.batch_decode(ids)]


def lm_decode(decoder, logp, beam_width, workers=0):
    """Decode all cached logits. workers>0 -> decode_batch on a FRESH fork
    pool (created after the decoder, torn down after — see module docstring)."""
    if workers:
        from multiprocessing import get_context
        with get_context("fork").Pool(workers) as pool:
            hyps = decoder.decode_batch(pool, logp, beam_width=beam_width)
        return [_norm(h) for h in hyps]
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
    ap.add_argument("--betas", default="0.0,0.5,1.0,1.5")
    ap.add_argument("--sweep-slices", default=None, metavar="COL",
                    help="metadata column to partition the sweep by, e.g. 'type'")
    ap.add_argument("--manifest", default=None,
                    help="manifest tsv to join slice metadata from (needed when "
                         "COL isn't in the features dataset; joined on --id-col)")
    ap.add_argument("--id-col", default="utt_id")
    ap.add_argument("--test-weights", default=None,
                    help="TEST-composition duration weights, e.g. "
                         "'scripted=0.33,unscripted=0.67'")
    ap.add_argument("--workers", type=int, default=0,
                    help="fork-pool workers for beam decode (0 = serial)")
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

    # slice metadata (in dataset order, aligned with logp/refs below)
    slices = None
    if args.sweep_slices:
        slices = get_slice_labels(ds, args.sweep_slices, args.manifest, args.id_col)

    logp, refs = compute_logprobs(model, processor, ds, args.batch_size, device)

    # index masks: ALL + one per slice value
    masks = {"ALL": list(range(len(refs)))}
    if slices is not None:
        for i, v in enumerate(slices):
            masks.setdefault(v, []).append(i)

    g_hyp = greedy_wer(mproc, logp)
    gc = _pair_counts(refs, g_hyp)
    print(f"\ngreedy (no LM):  WER {_rate(refs, g_hyp):.4f}   "
          f"CER {_rate(refs, g_hyp, char=True):.4f}")
    for name in masks:
        if name != "ALL":
            print(f"    [{name:<12}] greedy WER {_pooled(gc, masks[name]):.4f}   "
                  f"(n={len(masks[name]):,})")

    if not args.kenlm:
        print("(no --kenlm given; greedy only)")
        return 0
    unigrams = load_unigrams(args.unigrams)

    if args.sweep:
        alphas = [float(x) for x in args.alphas.split(",")]
        betas = [float(x) for x in args.betas.split(",")]
        slice_names = [n for n in masks if n != "ALL"]
        print(f"\nsweep alpha×beta on {args.split}"
              + (f", sliced by '{args.sweep_slices}'" if slices else "") + ":")
        results = {}   # (a, b) -> {mask_name: pooled WER}
        for a in alphas:
            row = []
            for b in betas:
                dec = build_decoder(mproc.tokenizer, args.kenlm, unigrams, a, b)
                hyps = lm_decode(dec, logp, args.beam_width, args.workers)
                pc = _pair_counts(refs, hyps)
                results[(a, b)] = {n: _pooled(pc, m) for n, m in masks.items()}
                row.append(results[(a, b)]["ALL"])
            print("  alpha={:>4}: ".format(a)
                  + "  ".join(f"b{b}={w:.4f}" for b, w in zip(betas, row)))

        # per-slice matrices
        for name in slice_names:
            print(f"\n  [{name}] (n={len(masks[name]):,}):")
            for a in alphas:
                print("  alpha={:>4}: ".format(a)
                      + "  ".join(f"b{b}={results[(a, b)][name]:.4f}"
                                  for b in betas))

        # ---- selection report ------------------------------------------------
        grid = list(results)
        best_all = min(grid, key=lambda p: results[p]["ALL"])
        g_all = _pooled(gc, masks["ALL"])
        print("\n" + "=" * 68)
        print("SELECTION")
        print("=" * 68)
        print(f"  dev-pooled best (legacy):  alpha={best_all[0]} beta={best_all[1]}"
              f"  WER {results[best_all]['ALL']:.4f}"
              f"  (greedy {g_all:.4f}, gain {g_all - results[best_all]['ALL']:+.4f})")

        best_per_slice = {}
        for name in slice_names:
            best_per_slice[name] = min(grid, key=lambda p: results[p][name])
        if slice_names:
            print("  per-slice best:")
            for name in slice_names:
                p = best_per_slice[name]
                cross = "".join(
                    f"   (at {o}-best: {results[best_per_slice[o]][name]:.4f})"
                    for o in slice_names if o != name)
                print(f"    {name:<12} alpha={p[0]} beta={p[1]}  "
                      f"WER {results[p][name]:.4f}{cross}")

        w = parse_weights(args.test_weights)
        if w:
            missing = [k for k in w if k not in masks]
            if missing:
                print(f"  WARNING: --test-weights keys {missing} not among "
                      f"slices {slice_names}; skipping weighted selection.")
            else:
                flat_best = min(grid,
                                key=lambda p: sum(w[s] * results[p][s] for s in w))
                comp_flat = sum(w[s] * results[flat_best][s] for s in w)
                comp_split = sum(w[s] * results[best_per_slice[s]][s] for s in w)
                print(f"  test-weighted ({', '.join(f'{k}={v:.2f}' for k, v in w.items())}):")
                print(f"    FLAT best   : alpha={flat_best[0]} beta={flat_best[1]}"
                      f"  weighted WER {comp_flat:.4f}"
                      + ("" if flat_best == best_all else
                         f"   [differs from dev-pooled best {best_all} — "
                         f"dev composition != test composition]"))
                print(f"    PER-TYPE    : " + ", ".join(
                    f"{s}=(a{best_per_slice[s][0]},b{best_per_slice[s][1]})"
                    for s in w) + f"  weighted WER {comp_split:.4f}")
                print(f"    per-type gain over flat: {comp_flat - comp_split:+.4f}"
                      f"   -> ship per-type only if this clears ~0.002")
        print("=" * 68)
        return 0

    dec = build_decoder(mproc.tokenizer, args.kenlm, unigrams, args.alpha, args.beta)
    l_hyp = lm_decode(dec, logp, args.beam_width, args.workers)
    l_wer = _rate(refs, l_hyp)
    g_wer = _rate(refs, g_hyp)
    print(f"+KenLM (a={args.alpha},b={args.beta}): WER {l_wer:.4f}   "
          f"CER {_rate(refs, l_hyp, char=True):.4f}   "
          f"(gain {g_wer-l_wer:+.4f}, rel {100*(g_wer-l_wer)/g_wer:+.1f}%)")
    if slices is not None:
        pc = _pair_counts(refs, l_hyp)
        for name in masks:
            if name != "ALL":
                print(f"    [{name:<12}] WER {_pooled(pc, masks[name]):.4f}   "
                      f"(n={len(masks[name]):,})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
