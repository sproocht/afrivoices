#!/usr/bin/env python3
"""
longform_decode.py: shared core for decoding the joint W2V-BERT CTC model on
clips longer than the 30 s the model was trained on, with per-language KenLM.
This module is pure decode/segment/stitch logic.

Used by both make_submission.py (the 60–90 s test clips) and eval_longclip.py
(measuring the long-form degradation).

Three pieces:
  build_ctc_decoder(tokenizer, kenlm, unigrams, alpha, beta)
      pyctcdecode decoder over the model's UNION vocab.
  window_audio(arr, sr, chunk_sec, overlap_sec)
      split a long clip into <=chunk_sec windows with overlap, so the encoder
      never sees more than it was trained on (and never OOMs on a 90 s clip).
  stitch(texts, max_overlap_words)
      merge consecutive window transcripts, deduplicating the overlap region.
      Exact word-overlap first; a fuzzy fallback handles the boundary case where
      the same speech decodes slightly differently at two window edges.
"""

import os


# ----------------------------------------------------------------------------- decoder
def massage_labels(tokenizer):
    # Vocab-id-ordered labels for pyctcdecode.

    vocab = tokenizer.get_vocab()                       # token -> id
    inv = {i: t for t, i in vocab.items()}
    pad = getattr(tokenizer, "pad_token", "<pad>")
    wdelim = getattr(tokenizer, "word_delimiter_token", "|")
    bos = getattr(tokenizer, "bos_token", "<s>")
    eos = getattr(tokenizer, "eos_token", "</s>")
    labels = []
    for i in range(len(inv)):
        t = inv[i]
        if t == pad:
            labels.append("")            # the ONE blank
        elif t == wdelim:
            labels.append(" ")           # word boundary -> space
        elif t == bos:
            labels.append("\u2402")      # ␂ dead id, placeholder (see above)
        elif t == eos:
            labels.append("\u2403")      # ␃ dead id, placeholder
        else:
            labels.append(t)             # real chars + <unk> as literal
    return labels


def build_ctc_decoder(tokenizer, kenlm_path=None, unigrams_path=None,
                      alpha=0.5, beta=0.5):
    # pyctcdecode decoder over the model vocab. kenlm_path=None -> no LM.
    from pyctcdecode import build_ctcdecoder
    labels = massage_labels(tokenizer)
    unigrams = None
    if unigrams_path and os.path.isfile(unigrams_path):
        with open(unigrams_path) as fh:
            unigrams = [w.strip() for w in fh if w.strip()]
    km = kenlm_path if (kenlm_path and os.path.isfile(kenlm_path)) else None
    return build_ctcdecoder(labels, kenlm_model_path=km, unigrams=unigrams,
                            alpha=alpha, beta=beta)


# ----------------------------------------------------------------------------- windowing
def window_audio(arr, sr, chunk_sec=28.0, overlap_sec=4.0):
    """Split arr into overlapping <=chunk_sec windows covering the whole clip.
    Returns a list of arrays (one element if the clip already fits)."""
    n = len(arr)
    win = int(round(chunk_sec * sr))
    if n <= win:
        return [arr]
    ov = int(round(overlap_sec * sr))
    stride = max(1, win - ov)
    out = []
    start = 0
    while start < n:
        out.append(arr[start:start + win])
        if start + win >= n:
            break
        start += stride
    return out


# ----------------------------------------------------------------------------- stitch
def _overlap_k(a_tail, b_head):
    """Largest k where a_tail[-k:] == b_head[:k] (exact)."""
    kmax = min(len(a_tail), len(b_head))
    for k in range(kmax, 0, -1):
        if a_tail[-k:] == b_head[:k]:
            return k
    return 0


def _fuzzy_overlap_k(a_tail, b_head, min_ratio=0.6):
    """Boundary case: same speech decoded slightly differently at two window
    edges. Pick the k whose word-match ratio is highest and >= min_ratio."""
    best_k, best_ratio = 0, 0.0
    kmax = min(len(a_tail), len(b_head))
    for k in range(kmax, 0, -1):
        m = sum(1 for x, y in zip(a_tail[-k:], b_head[:k]) if x == y)
        ratio = m / k
        if ratio > best_ratio and ratio >= min_ratio:
            best_ratio, best_k = ratio, k
    return best_k


def stitch(texts, max_overlap_words=15):
    """Merge window transcripts, deduping the overlap. Windows overlap in AUDIO,
    so the tail of one and the head of the next cover the same speech."""
    texts = [t for t in texts if t is not None]
    if not texts:
        return ""
    out = texts[0].split()
    for nxt in texts[1:]:
        w = nxt.split()
        if not w:
            continue
        if not out:
            out = w
            continue
        tail = out[-max_overlap_words:]
        head = w[:max_overlap_words]
        k = _overlap_k(tail, head) or _fuzzy_overlap_k(tail, head)
        out = out + w[k:]
    return " ".join(out)
