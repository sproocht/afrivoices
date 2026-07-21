#!/usr/bin/env python
"""edge_bench.py — measure WER / RTF / peak memory for the CTC model on CPU
through THREE interchangeable engines, using the IDENTICAL pyctcdecode+KenLM
decode path as make_submission.py (so WER deltas isolate the engine, nothing
else).

Engines:
  torch : fp32 HF checkpoint (the WER reference; x86 only in practice)
  ct2   : CTranslate2 dir from edge_export.py (compute_type int8 on device)
  onnx  : ONNX file from edge_export.py (model_int8.onnx or model_fp32.onnx)

torch is imported ONLY for --engine torch, so the ct2/onnx paths run on a
device without torch installed (Termux/proot on the phone).

Long clips are windowed + stitched exactly as in the submission pipeline
(longform_decode.window_audio/stitch), batch size 1 throughout — edge realism.

Per-run output: <out>.tsv (utt_id, audio_s, enc_s, dec_s, wer, cer, n_ref_words)
plus a summary line. --report merges several run TSVs into the hardware
validation latency table.

Usage (x86, quantisation-damage check):
  python edge_bench.py --engine torch --model $BASE/_joint/w2vbert/ctc_h100 \
      --processor $BASE/_edge/ctc_h100/staged_hf \
      --manifest $BASE/Somali/combined/val_combined.tsv --lang-code som \
      --kenlm $BASE/Somali/lm/lm.binary --unigrams $BASE/Somali/lm/unigrams.txt \
      --n-clips 200 --out bench_som_torch.tsv
  python edge_bench.py --engine ct2 --model $BASE/_edge/ctc_h100/ct2_int8 ...
  python edge_bench.py --engine onnx --model $BASE/_edge/ctc_h100/model_int8.onnx ...

  python edge_bench.py --report bench_som_torch.tsv bench_som_ct2.tsv \
      bench_som_onnx.tsv

On the phone: same ct2/onnx commands, --threads 4 (big cores), audio+manifest
shipped via adb push.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from afri_text import standardise
from longform_decode import build_ctc_decoder, stitch, window_audio

SR = 16000


# ----------------------------------------------------------------------- util
def levenshtein(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = np.arange(len(b) + 1)
    for i, x in enumerate(a, 1):
        cur = np.empty(len(b) + 1, dtype=np.int64)
        cur[0] = i
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return int(prev[-1])


def vm_hwm_mb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return float("nan")


def load_audio(path):
    import soundfile as sf
    arr, sr = sf.read(path, dtype="float32", always_2d=False)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if sr != SR:
        n = int(round(len(arr) * SR / sr))   # linear resample, no librosa dep
        arr = np.interp(np.linspace(0, len(arr) - 1, n),
                        np.arange(len(arr)), arr).astype(np.float32)
    return arr


# -------------------------------------------------------------------- engines
class TorchEngine:
    name = "torch_fp32"

    def __init__(self, model_dir, threads):
        import torch
        from transformers import Wav2Vec2BertForCTC
        torch.set_num_threads(threads)
        self.torch = torch
        self.model = Wav2Vec2BertForCTC.from_pretrained(model_dir).eval()

    def logits(self, feats):                     # feats: (T,160) float32
        t = self.torch
        with t.no_grad():
            out = self.model(
                input_features=t.from_numpy(feats[None]),
                attention_mask=t.ones(1, feats.shape[0], dtype=t.long)).logits
        return out[0].numpy()


class CT2Engine:
    name = "ct2"

    def __init__(self, model_dir, threads, compute_type="int8"):
        import ctranslate2
        self.ct2 = ctranslate2
        self.model = ctranslate2.models.Wav2Vec2Bert(
            model_dir, device="cpu", compute_type=compute_type,
            intra_threads=threads)
        self._checked = False

    def logits(self, feats):
        sv = self.ct2.StorageView.from_array(feats[None].astype(np.float32))
        out = np.asarray(self.model.encode(sv, to_cpu=True))[0]
        if not self._checked:
            # one-off sanity: shape (frames, vocab~34) and raw-logit scale
            lse = np.log(np.exp(out[0] - out[0].max()).sum()) + out[0].max()
            print(f"[ct2] output shape {out.shape}, frame-0 logsumexp "
                  f"{lse:.2f} ({'raw logits' if abs(lse) > 1e-3 else 'already log-probs?!'})")
            self._checked = True
        return out


class OnnxEngine:
    name = "onnx"

    def __init__(self, model_path, threads):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(model_path, sess_options=so,
                                         providers=["CPUExecutionProvider"])

    def logits(self, feats):
        return self.sess.run(
            ["logits"],
            {"input_features": feats[None].astype(np.float32),
             "attention_mask": np.ones((1, feats.shape[0]), dtype=np.int64)},
        )[0][0]


# ---------------------------------------------------------------------- bench
def run_bench(args):
    from transformers import SeamlessM4TFeatureExtractor, Wav2Vec2CTCTokenizer

    fe = SeamlessM4TFeatureExtractor.from_pretrained(args.processor)
    tok = Wav2Vec2CTCTokenizer.from_pretrained(args.processor)
    decoder = build_ctc_decoder(tok, args.kenlm, args.unigrams,
                                args.alpha, args.beta) if args.kenlm else \
        build_ctc_decoder(tok)   # acoustic-only beam when no LM given

    if args.engine == "torch":
        eng = TorchEngine(args.model, args.threads)
    elif args.engine == "ct2":
        eng = CT2Engine(args.model, args.threads, args.compute_type)
    else:
        eng = OnnxEngine(args.model, args.threads)

    # ---- CT2/ONNX contract drift guard -------------------------------
    # newer ctranslate2 (observed at 4.8.1) converts Wav2Vec2Bert WITHOUT
    # applying the CTC head at runtime: encode() returns hidden states
    # (T, 1024) instead of logits (T, 34). Older versions returned logits.
    # Project caller-side iff the last dim mismatches the vocab — version-
    # proof for all engines, and a no-op where the engine already projects.
    proj = {"W": None, "b": None}
    vocab_size = len(tok.get_vocab())

    def maybe_project(lg):
        if lg.shape[-1] == vocab_size:
            return lg
        if proj["W"] is None:
            import os
            npz = os.path.join(args.processor, "lm_head.npz")
            sd_path = os.path.join(args.processor, "model.safetensors")
            if os.path.exists(npz):                     # 140 KB, device-friendly
                z = np.load(npz)
                proj["W"], proj["b"] = z["weight"], z["bias"]
            elif os.path.exists(sd_path):
                from safetensors.torch import load_file
                sd = load_file(sd_path)
                proj["W"] = sd["lm_head.weight"].numpy().astype(np.float32)
                proj["b"] = sd["lm_head.bias"].numpy().astype(np.float32)
            else:
                sys.exit(f"engine output dim {lg.shape[-1]} != vocab "
                         f"{vocab_size} and neither lm_head.npz nor "
                         f"model.safetensors found in {args.processor} — "
                         f"re-run edge_export.py (it now writes lm_head.npz).")
            print(f"[bench] engine dim {lg.shape[-1]} != vocab {vocab_size} "
                  f"-> applying lm_head ({proj['W'].shape[1]}->"
                  f"{proj['W'].shape[0]}) caller-side")
        return lg @ proj["W"].T + proj["b"]

    df = pd.read_csv(args.manifest, sep="\t", dtype=str)
    df["duration"] = df["duration"].astype(float)
    if args.remap:
        old, new = args.remap.split("=", 1)
        df["audio"] = df["audio"].str.replace(old, new, regex=False)
    # deterministic sample: longest N/4 (long-form stress) + evenly spaced rest
    df = df.sort_values("duration").reset_index(drop=True)
    n = min(args.n_clips, len(df))
    long_idx = list(range(len(df) - n // 4, len(df)))
    rest_idx = list(np.linspace(0, len(df) - n // 4 - 1, n - len(long_idx),
                                dtype=int))
    df = df.iloc[sorted(set(long_idx + rest_idx))]

    rows, t_wall0 = [], time.perf_counter()
    mem0 = vm_hwm_mb()
    for k, r in enumerate(df.itertuples(index=False)):
        try:
            audio = load_audio(r.audio)
        except Exception as e:
            print(f"  SKIP {r.utt_id}: {e}", file=sys.stderr)
            continue
        audio_s = len(audio) / SR
        wins = window_audio(audio, SR, args.chunk_sec, args.chunk_overlap_sec)
        t0 = time.perf_counter()
        logits = []
        for w in wins:
            feats = fe(w, sampling_rate=SR,
                       return_attention_mask=False).input_features[0]
            logits.append(maybe_project(
                eng.logits(np.asarray(feats, dtype=np.float32))))
        t1 = time.perf_counter()
        texts = []
        for lg in logits:
            m = lg.max(-1, keepdims=True)          # stable log_softmax
            lp = lg - (m + np.log(np.exp(lg - m).sum(-1, keepdims=True)))
            texts.append(decoder.decode(lp.astype(np.float32)))
        hyp = " ".join(stitch(texts).split())
        t2 = time.perf_counter()
        ref = standardise(str(r.sentence), args.lang_code)
        hyp = standardise(hyp, args.lang_code)
        wer = levenshtein(ref.split(), hyp.split()) / max(len(ref.split()), 1)
        cer = levenshtein(list(ref), list(hyp)) / max(len(ref), 1)
        rows.append((r.utt_id, audio_s, t1 - t0, t2 - t1, wer, cer,
                     len(ref.split())))
        if (k + 1) % 20 == 0:
            print(f"  {k+1}/{len(df)} clips")

    out = pd.DataFrame(rows, columns=["utt_id", "audio_s", "enc_s", "dec_s",
                                      "wer", "cer", "n_ref_words"])
    out.to_csv(args.out, sep="\t", index=False)
    wall = time.perf_counter() - t_wall0
    a, e, d = out.audio_s.sum(), out.enc_s.sum(), out.dec_s.sum()
    pooled = (out.wer * out.n_ref_words).sum() / out.n_ref_words.sum()
    print(f"\n[{eng.name}] {len(out)} clips | {a/60:.1f} min audio")
    print(f"  pooled WER {pooled:.4f} | mean CER {out.cer.mean():.4f}")
    print(f"  RTF encode {e/a:.3f} | RTF decode {d/a:.3f} | RTF total "
          f"{(e+d)/a:.3f} | wall RTF {wall/a:.3f}")
    print(f"  VmHWM {vm_hwm_mb():.0f} MB (start {mem0:.0f} MB)")
    print(f"  -> {args.out}")


def run_report(files):
    frames = []
    for f in files:
        d = pd.read_csv(f, sep="\t")
        pooled = (d.wer * d.n_ref_words).sum() / d.n_ref_words.sum()
        a = d.audio_s.sum()
        frames.append(dict(run=Path(f).stem, clips=len(d),
                           audio_min=round(a / 60, 1),
                           pooled_wer=round(pooled, 4),
                           rtf_enc=round(d.enc_s.sum() / a, 3),
                           rtf_dec=round(d.dec_s.sum() / a, 3),
                           rtf_total=round((d.enc_s.sum() + d.dec_s.sum()) / a, 3)))
    rep = pd.DataFrame(frames)
    if len(rep) > 1:
        rep["d_wer_vs_first"] = (rep.pooled_wer - rep.pooled_wer.iloc[0]).round(4)
    print(rep.to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", nargs="+", default=None,
                    help="merge run TSVs into the latency table (no bench)")
    ap.add_argument("--engine", choices=["torch", "ct2", "onnx"])
    ap.add_argument("--model", help="HF dir | ct2 dir | onnx file")
    ap.add_argument("--processor", help="dir with preprocessor+tokenizer")
    ap.add_argument("--manifest")
    ap.add_argument("--lang-code")
    ap.add_argument("--kenlm", default=None)
    ap.add_argument("--unigrams", default=None)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--n-clips", type=int, default=200)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--compute-type", default="int8",
                    help="ct2 compute type (int8|int8_float32|float32)")
    ap.add_argument("--chunk-sec", type=float, default=28.0)
    ap.add_argument("--chunk-overlap-sec", type=float, default=4.0)
    ap.add_argument("--remap", default=None, help="OLD=NEW audio path prefix")
    ap.add_argument("--out", default="bench.tsv")
    args = ap.parse_args()

    if args.report:
        run_report(args.report)
        return
    for req in ("engine", "model", "processor", "manifest", "lang_code"):
        if getattr(args, req) is None:
            sys.exit(f"--{req.replace('_', '-')} required for a bench run")
    run_bench(args)


if __name__ == "__main__":
    main()
