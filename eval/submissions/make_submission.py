#!/usr/bin/env python
# coding: utf-8
"""
make_submission.py — generate an AfriVoices submission CSV from a test-set
directory, with a SWAPPABLE backend (Whisper large-v3-turbo OR Wav2Vec2-BERT
CTC), so the same script serves both model families.

Reads the test parquet (audio {bytes,path} WAV + id + type + language), runs the
chosen backend, standardises each prediction with so_text.standardise (the SAME
normaliser used for training labels and eval — no train/score mismatch), and
writes a CSV.

Submission columns are CONFIGURABLE (default id,language,prediction). The spec
showed a `transcription`/`prediction` contradiction — CHECK the real
sample_submission.csv header and override with --pred-col / --id-col /
--lang-col / --no-language-col as needed. Getting columns wrong wastes a daily
trial; --sample-submission lets the script COPY the exact header.

Usage (Whisper):
  python make_submission.py \
      --backend whisper \
      --model  $MODEL_PATH/whisper-large-v3-turbo-so-cased-so-v2 \
      --test-dir .../anv-test-data-nt/versions/3/som \
      --lang-token so --lang-code som \
      --out submission_som_whisper_v2.csv \
      --sample-submission .../sample_submission.csv   # match header exactly

Usage (W2V-BERT CTC, once trained):
  python make_submission.py \
      --backend w2vbert \
      --model  .../w2vbert-so-ctc \
      --test-dir .../som --lang-code som \
      --out submission_som_w2vbert.csv
"""

import argparse
import csv
import os
import sys
import glob
import io
import time
import zlib
from pathlib import Path

import numpy as np

from afri_text import standardise


def vm_hwm_mb():
    """Peak resident set size (VmHWM) in MB — the edge memory claim. Linux only."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return float("nan")

# ␂/␃ (dead-id placeholders from massage_labels) and ⁇ (pyctcdecode's <unk>
# rendering) must never reach a prediction cell; whitespace runs likewise.
_SCRUB = {0x2402: None, 0x2403: None, 0x2047: None}


def finalise_text(text) -> str:
    """Last-mile hygiene for every prediction cell: strip decode placeholders
    and collapse/trim all whitespace. Idempotent after standardise; protects
    the --no-standardise path and any stitch edge case."""
    return " ".join(str(text).translate(_SCRUB).split())


def parse_ab_by_type(spec, base_a, base_b):
    """'scripted=0.5:0.0,unscripted=0.1:0.0' -> {type: (alpha, beta)}.
    Types absent from the spec decode at (base_a, base_b)."""
    out = {}
    for part in spec.split(","):
        t, ab = part.split("=")
        a, b = ab.split(":")
        out[t.strip()] = (float(a), float(b))
    return out

TARGET_SR = 16_000


# --------------------------- audio loading -----------------------------------
def _to_bytes(cell):
    """Coerce a parquet audio cell to raw audio bytes. The cell may be:
      * {'bytes': b'...', 'path': ...}  (HF Audio struct)
      * bytes / bytearray / memoryview
      * BASE64-encoded audio (the Anv-ke-updated test set stores WAV as base64:
        the bytes start b'UklGR...' which is base64 for 'RIFF...WAVE'). We detect
        this and decode it.
    Returns raw audio bytes or None."""
    if cell is None:
        return None
    if isinstance(cell, dict):
        cell = cell.get("bytes")
        if cell is None:
            return None
    if isinstance(cell, memoryview):
        cell = cell.tobytes()
    elif isinstance(cell, bytearray):
        cell = bytes(cell)
    elif not isinstance(cell, bytes):
        try:
            cell = bytes(cell)
        except Exception:
            return None
    return _maybe_b64_decode(cell)


# magic numbers of real audio containers (raw, not base64)
_AUDIO_MAGICS = (b"RIFF", b"fLaC", b"OggS", b"ID3", b"\x1aE\xdf\xa3",
                 b"\xff\xfb", b"\xff\xf3", b"\xff\xf2")


def _maybe_b64_decode(buf):
    """If buf is base64-encoded audio, decode it to raw bytes; else return as-is.
    Detection: real audio starts with a known magic; base64 of those starts with
    ASCII letters (e.g. 'UklGR' for RIFF). We try b64decode and check the result
    begins with an audio magic."""
    if not buf:
        return buf
    # already a known raw audio container? leave it.
    if any(buf[:len(m)] == m for m in _AUDIO_MAGICS):
        return buf
    # looks like base64 text (ascii alnum/+//=)? try decoding.
    head = buf[:8]
    if all(c in b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=\r\n"
           for c in head):
        try:
            import base64
            dec = base64.b64decode(buf, validate=False)
            if any(dec[:len(m)] == m for m in _AUDIO_MAGICS):
                return dec
        except Exception:
            pass
    return buf


def decode_audio(buf, _diag=False):
    """Decode audio bytes -> 16 kHz mono float32. Tries soundfile (WAV/FLAC/OGG)
    then PyAV then ffmpeg (WebM/Opus/MP3). Returns np.zeros(0) and, if _diag,
    prints the byte header on total failure so the real format is visible."""
    if not buf:
        return np.zeros(0, np.float32)
    # 1) soundfile (WAV/FLAC/OGG/Vorbis)
    try:
        import soundfile as sf
        arr, sr = sf.read(io.BytesIO(buf), dtype="float32")
        return _post(arr, sr)
    except Exception:
        pass
    # 2) PyAV (WebM/Opus/MP3/etc.)
    try:
        import av
        c = av.open(io.BytesIO(buf))
        try:
            c.streams.audio[0].thread_type = "NONE"
        except Exception:
            pass
        rs = av.audio.resampler.AudioResampler(format="flt", layout="mono",
                                               rate=TARGET_SR)
        chunks = []
        for fr in c.decode(audio=0):
            out = rs.resample(fr)
            for r in (out if isinstance(out, list) else [out]):
                if r is not None:
                    chunks.append(r.to_ndarray().reshape(-1))
        c.close()
        if chunks:
            return np.concatenate(chunks).astype(np.float32)
    except Exception:
        pass
    # 3) ffmpeg subprocess
    try:
        import subprocess
        p = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "f32le",
             "-ac", "1", "-ar", str(TARGET_SR), "pipe:1"],
            input=buf, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if p.returncode == 0 and p.stdout:
            return np.frombuffer(p.stdout, dtype=np.float32).copy()
    except Exception:
        pass
    if _diag:
        head = buf[:16]
        print(f"  [decode FAIL] {len(buf)} bytes, header hex="
              f"{head.hex()} ascii={head!r}", flush=True)
    return np.zeros(0, np.float32)


def _post(arr, sr):
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if sr != TARGET_SR:
        import librosa
        arr = librosa.resample(arr, orig_sr=sr, target_sr=TARGET_SR)
    return arr.astype(np.float32)


def default_hypothesis(train_tsv, lang, n=4):
    """Most frequent attested n-gram in this language's training transcripts -
    the fallback prediction for clips whose audio is empty/undecodable.
    This is an automated language prior computed from training transcripts only - no test/val information involved.
    """
    from collections import Counter
    import pandas as pd
    grams = Counter()
    for s in pd.read_csv(train_tsv, sep="\t")["sentence"].dropna():
        w = standardise(str(s), lang).split()
        grams.update(tuple(w[i:i + n]) for i in range(len(w) - n + 1))
    if not grams:
        return None
    return " ".join(grams.most_common(1)[0][0])


def iter_test_rows(test_dir):
    """Yield (id, type, audio_array) for every test clip under test_dir."""
    import pyarrow.parquet as pq
    parquets = sorted(glob.glob(str(Path(test_dir) / "**" / "*.parquet"),
                                recursive=True))
    if not parquets:
        parquets = sorted(glob.glob(str(Path(test_dir) / "*.parquet")))
    for fp in parquets:
        pf = pq.ParquetFile(fp)
        names = pf.schema_arrow.names
        id_col = "id" if "id" in names else (
            "filename" if "filename" in names else None)
        cols = [c for c in ("audio", id_col, "type") if c and c in names]
        for b in pf.iter_batches(batch_size=32, columns=cols):
            d = b.to_pydict()
            n = len(d[cols[0]])
            audios = d.get("audio", [None] * n)
            ids = d.get(id_col, [None] * n)
            types = d.get("type", [None] * n)
            for a, i, t in zip(audios, ids, types):
                if i is None:
                    continue
                # NB: buf may be None / b"" (the test set contains a handful of
                # EMPTY audio cells). The id MUST still be yielded — dropping the
                # row would leave a missing id in the CSV (row-count mismatch);
                # the caller routes empty audio to an empty/filled prediction.
                yield str(i), (str(t) if t is not None else None), _to_bytes(a)


# ----------------------------- backends --------------------------------------
class WhisperBackend:
    def __init__(self, model_path, lang_token, num_beams, batch_size, device):
        import torch
        from transformers import (AutoModelForSpeechSeq2Seq, WhisperProcessor)
        self.torch = torch
        self.device = device
        self.batch_size = batch_size
        self.num_beams = num_beams
        LANG = {"so": "somali", "sw": "swahili", "sn": "shona"}
        self.lang_name = LANG.get(lang_token, lang_token)
        self.processor = WhisperProcessor.from_pretrained(model_path)
        self.processor.tokenizer.set_prefix_tokens(
            language=self.lang_name, task="transcribe", predict_timestamps=False)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_path, attn_implementation="sdpa").to(device).eval()
        if device == "cuda":
            self.model = self.model.to(torch.bfloat16)
        self.forced = self.processor.get_decoder_prompt_ids(
            language=self.lang_name, task="transcribe")
        self.fe = self.processor.feature_extractor

    def transcribe_batch(self, arrays):
        feats = self.fe(arrays, sampling_rate=TARGET_SR,
                        return_tensors="pt").input_features.to(self.device)
        if self.device == "cuda":
            feats = feats.to(self.torch.bfloat16)
        with self.torch.no_grad():
            gen = self.model.generate(feats, forced_decoder_ids=self.forced,
                                      num_beams=self.num_beams,
                                      max_new_tokens=440)
        return self.processor.batch_decode(gen, skip_special_tokens=True)


class W2VBertBackend:
    """Wav2Vec2-BERT CTC backend for the JOINT (union-vocab) model.
    Decodes with per-language KenLM via pyctcdecode (greedy when use_lm=False, e.g. Swahili).
    Runs single-process, so trimming each clip's logits to its true output length is safe and correct - 
    padded frames otherwise feed spurious tokens into the beam search."""

    def __init__(self, model_path, batch_size, device, model_processor=None,
                 use_lm=True, kenlm=None, unigrams=None, alpha=0.5, beta=0.5):
        import torch
        from transformers import AutoProcessor, Wav2Vec2BertForCTC
        from longform_decode import build_ctc_decoder
        self.torch = torch
        self.device = device
        self.batch_size = batch_size
        self.use_lm = use_lm
        # the model emits the UNION vocab; decode with the union processor
        self.processor = AutoProcessor.from_pretrained(model_processor or model_path)
        self.model = Wav2Vec2BertForCTC.from_pretrained(model_path).to(device).eval()
        if device == "cuda":
            self.model = self.model.to(torch.float16)
        self.decoder = (build_ctc_decoder(self.processor.tokenizer, kenlm,
                                          unigrams, alpha, beta) if use_lm else None)

    def transcribe_batch(self, arrays):
        import numpy as np
        _t0 = time.perf_counter()
        inputs = self.processor(arrays, sampling_rate=TARGET_SR,
                                return_tensors="pt", padding=True)
        feats = inputs.input_features.to(self.device)
        attn = inputs.get("attention_mask")
        attn = attn.to(self.device) if attn is not None else None
        if self.device == "cuda":
            feats = feats.to(self.torch.float16)
        with self.torch.no_grad():
            logits = self.model(feats, attention_mask=attn).logits
        logp = self.torch.log_softmax(logits.float(), dim=-1).cpu().numpy()
        if attn is not None:
            out_lens = self.model._get_feat_extract_output_lengths(
                attn.sum(-1)).cpu().numpy().astype(int)
        else:
            out_lens = [logp.shape[1]] * len(arrays)
        _t1 = time.perf_counter()
        texts = []
        for i in range(len(arrays)):
            lp = logp[i, :int(out_lens[i])]
            if self.use_lm:
                texts.append(self.decoder.decode(lp))
            else:                                   # greedy: argmax + CTC collapse
                ids = lp.argmax(-1)
                texts.append(self.processor.tokenizer.decode(ids, group_tokens=True))
        _t2 = time.perf_counter()
        # per-window (audio_s, encode_s, decode_s); batch cost split evenly —
        # honest for a padded same-length batch, and only used for the GPU row
        # of the latency report (the edge path times each window individually).
        n = max(len(arrays), 1)
        self.last_times = [(len(a) / TARGET_SR, (_t1 - _t0) / n, (_t2 - _t1) / n)
                           for a in arrays]
        return texts


class CT2Backend:
    """CTranslate2 int8 CPU backend — the EDGE inference path.

    Identical model, union processor, KenLM and pyctcdecode settings as
    W2VBertBackend; the ONLY difference is the engine (CT2 int8 on CPU vs
    torch fp16 on GPU), so a CSV diff against the GPU submission is a clean
    engine-parity test.

    Deliberately torch-free: imports only ctranslate2 + the transformers
    feature-extractor/tokenizer classes, so it runs where torch is not
    installed (Termux/proot on the phone).

    Batch 1 by design: CT2's encode() takes no attention mask, so batching
    would require padding and then trimming padded frames back out of the
    logits. At batch 1 no padding exists, so the frames are exactly right —
    and on CPU the throughput comes from intra_threads, not from batching.
    """

    def __init__(self, model_path, model_processor, threads=4,
                 compute_type="int8", use_lm=True, kenlm=None, unigrams=None,
                 alpha=0.5, beta=0.5):
        import ctranslate2
        from transformers import (SeamlessM4TFeatureExtractor,
                                  Wav2Vec2CTCTokenizer)
        from longform_decode import build_ctc_decoder
        from types import SimpleNamespace
        self.ct2 = ctranslate2
        proc_dir = model_processor or model_path
        self.fe = SeamlessM4TFeatureExtractor.from_pretrained(proc_dir)
        self.tokenizer = Wav2Vec2CTCTokenizer.from_pretrained(proc_dir)
        # shim so main()'s --ab-by-type decoder-rebuild path works unchanged
        self.processor = SimpleNamespace(tokenizer=self.tokenizer)
        self.model = ctranslate2.models.Wav2Vec2Bert(
            model_path, device="cpu", compute_type=compute_type,
            intra_threads=threads)
        self.use_lm = use_lm
        self.decoder = (build_ctc_decoder(self.tokenizer, kenlm, unigrams,
                                          alpha, beta) if use_lm else None)
        self._checked = False
        self.last_times = []
        # CT2 contract drift (measured at ctranslate2 4.8.1): encode() may
        # return encoder hidden states (T, 1024) instead of CTC logits — the
        # projection then happens here, from the 140 KB lm_head.npz written by
        # edge_export.py (searched in the model dir, its parent, and the
        # processor dir). No-op on older CT2 builds that emit logits.
        self.vocab_size = len(self.tokenizer.get_vocab())
        self._proj = None
        self._proj_paths = [os.path.join(model_path, "lm_head.npz"),
                            os.path.join(os.path.dirname(model_path.rstrip("/")),
                                         "lm_head.npz"),
                            os.path.join(proc_dir, "lm_head.npz")]
        print(f"  CT2: compute_type={compute_type} intra_threads={threads}")

    def _logits(self, arr):
        feats = self.fe(arr, sampling_rate=TARGET_SR,
                        return_attention_mask=False).input_features[0]
        feats = np.asarray(feats, dtype=np.float32)[None]
        sv = self.ct2.StorageView.from_array(feats)
        out = np.asarray(self.model.encode(sv, to_cpu=True))[0]
        if out.shape[-1] != self.vocab_size:
            if self._proj is None:
                hit = next((p for p in self._proj_paths if os.path.exists(p)),
                           None)
                if hit is None:
                    sys.exit(f"[ct2] engine returned dim {out.shape[-1]} != "
                             f"vocab {self.vocab_size} and lm_head.npz not "
                             f"found in any of: {self._proj_paths} — re-run "
                             f"edge_export.py (it writes lm_head.npz).")
                z = np.load(hit)
                self._proj = (z["weight"].astype(np.float32),
                              z["bias"].astype(np.float32))
                print(f"  [ct2] hidden-state contract detected -> applying "
                      f"lm_head from {hit}", flush=True)
            W, b = self._proj
            out = out @ W.T + b
        if not self._checked:
            # one-off guard on the POST-projection tensor: the beam needs raw
            # logits here (log_softmax is applied below). If this ever printed
            # "already log-probs", the beam would be fed a double-softmax and
            # every score would silently degrade.
            row = out[0].astype(np.float64)
            lse = float(np.log(np.exp(row - row.max()).sum()) + row.max())
            print(f"  [ct2] output shape {out.shape}, frame-0 logsumexp "
                  f"{lse:.2f} "
                  f"({'raw logits' if abs(lse) > 1e-3 else 'ALREADY LOG-PROBS?!'})",
                  flush=True)
            self._checked = True
        return out

    def transcribe_batch(self, arrays):
        texts, times = [], []
        for arr in arrays:
            t0 = time.perf_counter()
            lg = self._logits(arr)
            t1 = time.perf_counter()
            m = lg.max(-1, keepdims=True)                     # stable log_softmax
            lp = (lg - (m + np.log(np.exp(lg - m).sum(-1, keepdims=True)))
                  ).astype(np.float32)
            if self.use_lm:
                texts.append(self.decoder.decode(lp))
            else:
                texts.append(self.tokenizer.decode(lp.argmax(-1),
                                                   group_tokens=True))
            t2 = time.perf_counter()
            times.append((len(arr) / TARGET_SR, t1 - t0, t2 - t1))
        self.last_times = times
        return texts


# ------------------------------- main ----------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["whisper", "w2vbert", "ct2"],
                    required=True,
                    help="'ct2' = the CPU/edge path (CTranslate2 int8): same "
                         "model+LM+decode as w2vbert, no torch, no GPU")
    ap.add_argument("--model", required=True)
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lang-token", default="so", help="Whisper language token")
    ap.add_argument("--lang-code", default="som",
                    help="ISO-639-3 code written in the language column")
    ap.add_argument("--num-beams", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=16,
                    help="max clips per batch (also bounded by --sample-budget)")
    ap.add_argument("--sample-budget", type=int, default=480000,
                    help="max total padded samples per batch (clips*maxlen). "
                         "Bounds W2V-BERT O(seq^2) attention memory; lower if "
                         "OOM persists (480000 ~= 16 clips * 30s @16k, but long "
                         "clips auto-form smaller batches).")
    ap.add_argument("--keep-digits", action="store_true",
                    help="(no-op) digit handling is now fixed per-language by "
                         "afri_text.standardise to match the training labels")
    # submission column configuration
    ap.add_argument("--id-col", default="id")
    ap.add_argument("--lang-col", default="language")
    ap.add_argument("--pred-col", default="transcription",
                    help="prediction column name. GRADER-CONFIRMED 'transcription'"
                         " (not 'prediction', despite some spec text). Override "
                         "only if a future grader changes it.")
    ap.add_argument("--no-language-col", action="store_true",
                    help="omit the language column entirely")
    ap.add_argument("--sample-submission", default=None,
                    help="if given, COPY this CSV's header exactly (overrides "
                         "--*-col) so the submission matches the grader")
    ap.add_argument("--no-standardise", action="store_true",
                    help="write raw predictions (debug; default standardises)")
    ap.add_argument("--fill-empty", default="<unk>",
                    help="replacement for empty/null predictions so the grader "
                         "accepts the CSV. Default '<unk>' (non-whitespace, "
                         "survives a grader that strips). Genuinely failed clips "
                         "score 100%% WER regardless. Use a space if the grader "
                         "specifically wants minimal text. Superseded by "
                         "--fill-empty-from-train when given.")
    ap.add_argument("--fill-empty-from-train", default=None,
                    help="this language's train TSV; if given, empty predictions "
                         "are filled with the most frequent attested n-gram from "
                         "its transcripts instead of --fill-empty. Strictly "
                         "non-worse than empty under WER (guess length <= ref "
                         "length), occasionally recovers a word.")
    ap.add_argument("--fill-empty-ngram", type=int, default=4,
                    help="n-gram length for --fill-empty-from-train (keep small "
                         "so the guess stays shorter than the shortest refs)")
    ap.add_argument("--limit", type=int, default=0)
    # ---- joint W2V-BERT: per-language KenLM + long-clip chunking ----
    ap.add_argument("--model-processor", default=None,
                    help="union processor matching the joint model head (defaults "
                         "to --model). Required when the checkpoint dir lacks the "
                         "union tokenizer.")
    ap.add_argument("--kenlm", default=None, help="this language's lm.binary")
    ap.add_argument("--unigrams", default=None, help="this language's unigrams.txt")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--ab-by-type", default=None,
                    help="per-clip-type decode params, e.g. "
                         "'scripted=0.5:0.0,unscripted=0.1:0.0'. Types not "
                         "listed use --alpha/--beta. Requires KenLM decoding; "
                         "the test metadata's type field routes each clip.")
    ap.add_argument("--no-lm", action="store_true",
                    help="greedy decode, no KenLM (use for Swahili — its LM hurts)")
    ap.add_argument("--chunk-sec", type=float, default=28.0,
                    help="window length for clips longer than this; matches the "
                         "<=30s the model was trained on so 60-90s test clips "
                         "decode (and don't OOM) in pieces")
    ap.add_argument("--chunk-overlap-sec", type=float, default=4.0,
                    help="overlap between windows, deduped when stitching")
    # ---- edge (--backend ct2) ------------------------------------------------
    ap.add_argument("--threads", type=int, default=4,
                    help="[ct2] intra_threads. 4 = the S21's big-core count; "
                         "keep it 4 on x86 too so RTF stays comparable to the "
                         "device measurement")
    ap.add_argument("--compute-type", default="int8",
                    help="[ct2] int8 | int8_float32 | float32")
    ap.add_argument("--latency-log", default=None,
                    help="write per-clip latency TSV (utt_id, audio_s, "
                         "encode_s, decode_s, ...) — the raw material for the "
                         "hardware validation report")
    ap.add_argument("--shard", default=None,
                    help="'k:N' — decode only clips whose crc32(id)%%N==k. "
                         "STABLE across restarts (hash, not row position). "
                         "Parallelises the MEASUREMENT wall-clock across CPU "
                         "workers; RTF stays per-process, so it remains "
                         "directly comparable to a single-device run.")
    args = ap.parse_args()

    if args.backend == "ct2":
        # the edge path must run where torch is not installed (phone/proot)
        torch = None
        device = "cpu"
    else:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Backend: {args.backend}  device: {device}  model: {args.model}")

    if args.backend == "whisper":
        backend = WhisperBackend(args.model, args.lang_token, args.num_beams,
                                 args.batch_size, device)
    elif args.backend == "ct2":
        backend = CT2Backend(args.model, args.model_processor,
                             threads=args.threads,
                             compute_type=args.compute_type,
                             use_lm=not args.no_lm, kenlm=args.kenlm,
                             unigrams=args.unigrams, alpha=args.alpha,
                             beta=args.beta)
        print(f"  decode: {'greedy' if args.no_lm else f'KenLM a={args.alpha} b={args.beta}'}"
              f"  | long clips windowed at {args.chunk_sec}s/{args.chunk_overlap_sec}s")
    else:
        backend = W2VBertBackend(args.model, args.batch_size, device,
                                 model_processor=args.model_processor,
                                 use_lm=not args.no_lm, kenlm=args.kenlm,
                                 unigrams=args.unigrams, alpha=args.alpha,
                                 beta=args.beta)
        print(f"  decode: {'greedy' if args.no_lm else f'KenLM a={args.alpha} b={args.beta}'}"
              f"  | long clips windowed at {args.chunk_sec}s/{args.chunk_overlap_sec}s")

    # resolve the empty-prediction fill value ONCE (language prior > literal).
    # Design boundary: this fills only predictions that are empty at write time
    # (undecodable/absent audio, OOM'd lone windows, text standardised to "");
    # real pipeline exceptions still surface via the decode-fail count above.
    fill_value = args.fill_empty
    if args.fill_empty_from_train:
        dh = default_hypothesis(args.fill_empty_from_train, args.lang_code,
                                args.fill_empty_ngram)
        if dh:
            fill_value = dh
            print(f"empty-prediction fill (train {args.fill_empty_ngram}-gram "
                  f"prior): {fill_value!r}")
        else:
            print(f"[WARN] --fill-empty-from-train yielded no n-gram; "
                  f"falling back to {fill_value!r}")

    # resolve submission header
    header = None
    if args.sample_submission and Path(args.sample_submission).exists():
        with open(args.sample_submission, newline="") as f:
            header = next(csv.reader(f))
        print(f"Matching sample_submission.csv header exactly: {header}")
        # heuristic: first col = id, a lang-ish col, a text col
        id_col = header[0]
        lang_col = next((h for h in header
                         if h.lower() in ("language", "lang", "lang_code")), None)
        pred_col = next((h for h in header
                         if h.lower() in ("prediction", "transcription",
                                          "text", "transcript", "pred")),
                        header[-1])
    else:
        id_col, lang_col, pred_col = args.id_col, args.lang_col, args.pred_col
        if args.no_language_col:
            lang_col = None
        header = [c for c in (id_col, lang_col, pred_col) if c]
        print(f"Using configured header: {header} "
              "(CHECK against the real sample_submission.csv — a wrong header "
              "wastes a daily trial)")

    # ---- collect + decode clips, then WINDOW long ones, tagging original order --
    # The encoder is O(seq_len^2) and was trained on <=30s; a 60-90s test clip
    # would OOM alone (-> empty prediction). Splitting into <=chunk_sec windows
    # keeps every compute item within training length, then we stitch per clip.
    from longform_decode import window_audio, stitch
    print("Decoding test audio...")
    clip_order = []     # (orig_idx, cid) in encounter order, for assembly
    clip_nwin = {}      # orig_idx -> number of windows
    clip_type = {}      # orig_idx -> test-metadata clip type (per-type decode)
    clip_audio_s = {}   # orig_idx -> TRUE clip duration (not sum of windows)
    clip_lat = {}       # orig_idx -> [enc_s, dec_s, window_audio_s]
    items = []          # (orig_idx, cid, win_idx, arr)
    empty_rows = []     # (orig_idx, cid) for failed/empty decodes
    n_decode_fail = 0
    n_long = 0
    shard_k = shard_n = None
    if args.shard:
        shard_k, shard_n = (int(x) for x in args.shard.split(":"))
        print(f"  shard {shard_k}/{shard_n} (crc32 of clip id)")
    for orig_idx, (cid, ctype, buf) in enumerate(iter_test_rows(args.test_dir)):
        if shard_n is not None and \
                zlib.crc32(str(cid).encode()) % shard_n != shard_k:
            continue
        arr = decode_audio(buf, _diag=(n_decode_fail < 5))
        if len(arr) == 0:
            n_decode_fail += 1
            empty_rows.append((orig_idx, cid))
            continue
        clip_audio_s[orig_idx] = len(arr) / TARGET_SR
        wins = window_audio(arr, TARGET_SR, args.chunk_sec, args.chunk_overlap_sec)
        if len(wins) > 1:
            n_long += 1
        clip_order.append((orig_idx, cid))
        clip_nwin[orig_idx] = len(wins)
        clip_type[orig_idx] = str(ctype)
        for wi, w in enumerate(wins):
            items.append((orig_idx, cid, wi, w))
        if args.limit and len(clip_order) >= args.limit:
            break
    print(f"  decoded {len(clip_order)} clips ({n_long} long -> windowed), "
          f"{len(items)} windows, {n_decode_fail} failed "
          f"(-> empty prediction, id preserved)")

    # ---- batch WINDOWS by a SAMPLE BUDGET (length-aware) to bound attention mem -
    # Sort by length so each batch is similar-length (less pad waste), then pack
    # until the per-batch sample budget is hit (or max-batch count).
    order = sorted(range(len(items)), key=lambda k: len(items[k][3]))
    win_results = {}    # (orig_idx, win_idx) -> standardised window text

    def run_batch(batch):
        arrays = [items[k][3] for k in batch]
        preds = backend.transcribe_batch(arrays)
        times = getattr(backend, "last_times", None)
        for j, (k, pred) in enumerate(zip(batch, preds)):
            text = pred if args.no_standardise else standardise(
                pred, args.lang_code)
            win_results[(items[k][0], items[k][2])] = text
            if times is not None and j < len(times):
                # per-clip compute = sum over ITS windows (overlap included:
                # that is the work a device really does for the clip)
                wa, e, d = times[j]
                acc = clip_lat.setdefault(items[k][0], [0.0, 0.0, 0.0])
                acc[0] += e
                acc[1] += d
                acc[2] += wa

    budget = args.sample_budget          # total samples allowed per batch
    # torch is only present on the GPU paths; on the ct2/edge path there is no
    # CUDA OOM to catch, so the except-tuple is empty (never matches) and any
    # genuine MemoryError surfaces loudly instead of being silently halved.
    _OOM = (torch.cuda.OutOfMemoryError,) if torch is not None else ()

    def decode_order(order):
      done = 0
      i = 0
      while i < len(order):
          batch = []
          budget_used = 0
          maxlen = 0
          while i < len(order):
              k = order[i]
              L = len(items[k][3])
              cand = len(batch) + 1
              # padded cost ~ cand * max(maxlen, L); cap by budget AND max count
              new_max = max(maxlen, L)
              if batch and (cand * new_max > budget or
                            len(batch) >= args.batch_size):
                  break
              batch.append(k)
              maxlen = new_max
              budget_used = cand * new_max
              i += 1
          # run with an OOM-halving safety net
          attempt = list(batch)
          while attempt:
              try:
                  run_batch(attempt)
                  break
              except _OOM:
                  torch.cuda.empty_cache()
                  if len(attempt) == 1:
                      # a single WINDOW still OOMs -> record empty for it
                      win_results[(items[attempt[0]][0], items[attempt[0]][2])] = ""
                      print(f"  [oom] one window of clip {items[attempt[0]][1]} OOMs "
                            "alone -> empty (lower --chunk-sec)", flush=True)
                      break
                  half = max(1, len(attempt) // 2)
                  print(f"  [oom] batch {len(attempt)} -> retrying {half}",
                        flush=True)
                  # requeue the second half
                  for k in attempt[half:]:
                      order.insert(i, k)
                  attempt = attempt[:half]
          done += len(batch)
          if done % (args.batch_size * 10) < len(batch):
              print(f"  transcribed {done}/{len(items)} windows "
                    f"(batch {len(batch)}, ~{budget_used} samp)", flush=True)

    if args.ab_by_type and not args.no_lm:
        ab_map = parse_ab_by_type(args.ab_by_type, args.alpha, args.beta)
        groups = {}
        for k in order:
            t = clip_type.get(items[k][0], "")
            groups.setdefault(ab_map.get(t, (args.alpha, args.beta)),
                              []).append(k)
        for (a, b), sub in sorted(groups.items()):
            print(f"  per-type decode: {len(sub)} windows at a={a} b={b}")
            try:
                backend.decoder.reset_params(alpha=a, beta=b)
            except Exception:                      # very old pyctcdecode
                from longform_decode import build_ctc_decoder
                backend.decoder = build_ctc_decoder(
                    backend.processor.tokenizer, args.kenlm, args.unigrams,
                    a, b)
            decode_order(sub)
    else:
        if args.ab_by_type:
            print("[WARN] --ab-by-type ignored under --no-lm")
        decode_order(order)

    # ---- stitch windows back into one transcript per clip ----
    results = {}        # orig_idx -> final text
    for orig_idx, cid in clip_order:
        nw = clip_nwin[orig_idx]
        parts = [win_results.get((orig_idx, j), "") for j in range(nw)]
        results[orig_idx] = parts[0] if nw == 1 else stitch(parts)

    # ---- assemble rows in ORIGINAL test order, then write ----
    rows = []
    for orig_idx, cid in empty_rows:
        rows.append((orig_idx, cid, ""))
    for orig_idx, cid in clip_order:
        rows.append((orig_idx, cid, results.get(orig_idx, "")))
    rows.sort(key=lambda r: r[0])

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        n_filled = 0
        for _, cid, text in rows:
            text = finalise_text(text)   # placeholder scrub + whitespace collapse
            # grader rejects null/empty prediction cells. Replace any empty
            # prediction (failed decode, or text that standardised to "") with a
            # non-null placeholder. A single space is safest: non-null, counts as
            # one wrong word, won't spuriously match a reference. Genuinely
            # failed clips can't be recovered, so 100% WER on them is unavoidable
            # — but with ~0.1% empties it's a rounding error on the score.
            if not text or not text.strip():
                text = fill_value
                n_filled += 1
            if lang_col:
                row = {id_col: cid, lang_col: args.lang_code, pred_col: text}
            else:
                row = {id_col: cid, pred_col: text}
            w.writerow([row.get(h, "") for h in header])

    # ---- latency log + RTF/peak-RAM summary (hardware validation report) -----
    if args.latency_log and clip_lat:
        with open(args.latency_log, "w", newline="") as f:
            lw = csv.writer(f, delimiter="\t")
            lw.writerow(["utt_id", "lang", "audio_s", "encode_s", "decode_s",
                         "n_windows", "window_audio_s"])
            for orig_idx, cid in clip_order:
                e, d, wa = clip_lat.get(orig_idx, (0.0, 0.0, 0.0))
                lw.writerow([cid, args.lang_code,
                             f"{clip_audio_s.get(orig_idx, 0.0):.3f}",
                             f"{e:.4f}", f"{d:.4f}",
                             clip_nwin.get(orig_idx, 0), f"{wa:.3f}"])
        tot_a = sum(clip_audio_s.get(i, 0.0) for i, _ in clip_order)
        tot_e = sum(v[0] for v in clip_lat.values())
        tot_d = sum(v[1] for v in clip_lat.values())
        if tot_a > 0:
            print(f"\n  latency -> {args.latency_log}")
            print(f"  audio {tot_a/3600:.2f} h | encode {tot_e/60:.1f} min | "
                  f"decode {tot_d/60:.1f} min")
            print(f"  RTF encode {tot_e/tot_a:.3f} | RTF decode "
                  f"{tot_d/tot_a:.3f} | RTF total {(tot_e+tot_d)/tot_a:.3f}")
    print(f"  peak RSS (VmHWM): {vm_hwm_mb():.0f} MB")

    print(f"\nWrote {len(rows)} predictions -> {args.out}")
    print(f"  header: {header}")
    print(f"  empty predictions filled with {fill_value!r}: {n_filled} "
          f"({100*n_filled/max(len(rows),1):.1f}%)")
    # post-write validation: confirm NO empty cells in the prediction column
    import csv as _csv
    with open(args.out, newline="") as f:
        rdr = _csv.DictReader(f)
        bad = [r.get(id_col) for r in rdr if not (r.get(pred_col) or "").strip()]
    if bad:
        print(f"  [WARN] {len(bad)} prediction cells STILL empty after fill — "
              f"the grader will reject. ids: {bad[:5]}")
    else:
        print("  [OK] no empty prediction cells — grader-safe.")
    print("  CHECK: row count matches the test set; header matches "
          "sample_submission.csv; language code is ISO-639-3 ('som').")


if __name__ == "__main__":
    main()
