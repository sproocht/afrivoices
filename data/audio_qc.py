#!/usr/bin/env python3
"""
audio_qc.py — measure audio quality and (optionally) enhance, Emilia-Pipe style.

We already have transcribed, segmented clips, so we skip Emilia's source-
separation / diarization / ASR stages and keep the parts that matter for an
ASR corpus: standardisation, silence trimming, quality metrics (SNR, clipping,
loudness, optional DNSMOS), and a quality gate that emits a filtered manifest.

Two modes:
  --measure-only   compute metrics + a quality report + a kept/dropped manifest,
                   WITHOUT writing new audio. Use this first to test the
                   "our audio is fine" assumption.
  (default)        also write standardised/trimmed (optionally denoised) 16 kHz
                   wavs and a cleaned manifest that plugs into eval_asr.py /
                   train_w2vbert_ctc.py.

IMPORTANT — read before enhancing:
  * Standardising (resample/mono/loudness) and trimming silence are safe and
    usually help both Whisper and w2v-bert.
  * Denoising is double-edged for ASR: it can strip speech cues and add
    artefacts that RAISE WER even as it improves perceptual scores. Off by
    default; always A/B it.
  * Do NOT silently clean your EVAL set into being easy. If deployment audio is
    raw/noisy, a cleaned eval set reports an optimistic WER you won't see in the
    field. Enhancement is most defensible for (a) understanding/curating the
    TRAINING set and (b) an enhance-at-inference policy applied consistently in
    production AND eval. Measuring quality is always safe.

Examples
  # Step 1: just measure the eval set's quality distribution
  python audio_qc.py --manifest /mnt/asrdata/eval/so/benchmark/bench_data.tsv \\
      --output-dir qc_eval --measure-only

  # Step 2: standardise + trim + filter the TRAINING set (no denoise)
  python audio_qc.py --manifest /mnt/asrdata/train/so/train.tsv \\
      --output-dir /mnt/asrdata/train/so/clean --min-snr 5 --min-duration 1.0

  # ...with denoising and DNSMOS gating (needs `pip install noisereduce speechmos`)
  python audio_qc.py --manifest .../train.tsv --output-dir .../clean \\
      --denoise --dnsmos --min-dnsmos 2.5 --min-snr 5
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EPS = 1e-12
AUDIO_COL_CANDIDATES = ["path", "audio", "audio_path", "file", "filename", "filepath", "clip", "wav"]
TEXT_COL_CANDIDATES = ["sentence", "text", "transcript", "transcription", "normalized",
                       "normalized_text", "raw_transcription", "ref", "reference", "label"]


# ===========================================================================
# Pure metrics (numpy) — testable without any audio library
# ===========================================================================
def _frame_power(audio, sr, frame_ms=25.0, hop_ms=10.0):
    frame = max(1, int(sr * frame_ms / 1000))
    hop = max(1, int(sr * hop_ms / 1000))
    if len(audio) < frame:
        return np.array([np.mean(audio.astype(np.float64) ** 2) + EPS])
    idx = range(0, len(audio) - frame + 1, hop)
    return np.array([np.mean(audio[i:i + frame].astype(np.float64) ** 2) + EPS for i in idx])


def estimate_snr_db(audio, sr, top_db=10.0):
    """Non-intrusive SNR estimate. Noise floor = mean power of the quietest ~10%
    of frames; speech = frames clearly above it (or the top quartile as a
    fallback when there isn't a clean speech/silence split). SNR =
    10·log10((speech_power - noise_power)/noise_power). It's an estimate, not a
    calibrated measurement, and it needs some dynamic range (pauses + background)
    to be meaningful — which real field recordings have. Monotonic with quality,
    so it's well suited to ranking and thresholding."""
    audio = np.asarray(audio, dtype=np.float64)
    if len(audio) < sr * 0.05:
        return float("nan")
    powers = _frame_power(audio, sr)
    if powers.size < 3:
        return float("nan")
    powers_db = 10.0 * np.log10(powers)
    floor_db = np.percentile(powers_db, 10)
    noise_frames = powers[powers_db <= floor_db]
    noise = float(noise_frames.mean()) if noise_frames.size else float(powers.min())
    speech_mask = powers_db > floor_db + top_db
    if speech_mask.sum() < max(3, int(0.05 * powers.size)):
        speech_mask = powers_db >= np.percentile(powers_db, 75)
    speech = float(powers[speech_mask].mean())
    snr = 10.0 * np.log10(max(speech - noise, EPS) / max(noise, EPS))
    # Above ~60 dB the "noise" frames are digital silence / quantisation, not
    # measurable background — cap so the number stays honest. Check
    # noise_floor_dbfs to tell a real low floor from digital silence.
    return float(min(snr, 60.0))


def clipping_ratio(audio, thr=0.99):
    audio = np.asarray(audio, dtype=np.float64)
    if audio.size == 0:
        return float("nan")
    return float(np.mean(np.abs(audio) >= thr))


def peak_rms_dbfs(audio):
    audio = np.asarray(audio, dtype=np.float64)
    if audio.size == 0:
        return float("nan"), float("nan")
    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(audio ** 2)))
    peak_dbfs = 20.0 * math.log10(peak + EPS)
    rms_dbfs = 20.0 * math.log10(rms + EPS)
    return peak_dbfs, rms_dbfs


def trim_silence(audio, sr, top_db=30.0, frame_ms=25.0, hop_ms=10.0, max_silence_ms=400):
    """Remove leading/trailing silence and collapse internal silences longer
    than `max_silence_ms`. Returns (trimmed_audio, kept_fraction). Speech frames
    are those within `top_db` of the loudest frame."""
    audio = np.asarray(audio, dtype=np.float64)
    if audio.size < sr * 0.05:
        return audio, 1.0
    frame = max(1, int(sr * frame_ms / 1000))
    hop = max(1, int(sr * hop_ms / 1000))
    powers = _frame_power(audio, sr, frame_ms, hop_ms)
    pdb = 10.0 * np.log10(powers)
    speech = pdb > (pdb.max() - top_db)
    if not speech.any():
        return audio, 1.0
    max_sil = int(max_silence_ms / hop_ms)
    keep_frames = np.zeros(len(speech), dtype=bool)
    first, last = np.argmax(speech), len(speech) - 1 - np.argmax(speech[::-1])
    run = 0
    for i in range(first, last + 1):
        if speech[i]:
            keep_frames[i] = True
            run = 0
        else:
            run += 1
            keep_frames[i] = run <= max_sil  # keep short pauses, drop long ones
    # frame mask -> sample mask
    out = []
    for i, k in enumerate(keep_frames):
        if k:
            s = i * hop
            out.append(audio[s:s + hop])
    if not out:
        return audio, 1.0
    trimmed = np.concatenate(out)
    return trimmed, float(len(trimmed) / len(audio))


def quality_metrics(audio, sr):
    peak_dbfs, rms_dbfs = peak_rms_dbfs(audio)
    powers = _frame_power(np.asarray(audio, dtype=np.float64), sr)
    noise_floor_dbfs = float(10.0 * np.log10(np.percentile(powers, 10) + EPS))
    return {
        "duration_s": round(len(audio) / sr, 3),
        "snr_db": round(estimate_snr_db(audio, sr), 2),
        "noise_floor_dbfs": round(noise_floor_dbfs, 2),  # ~-90 => digital silence; ~-50 => real noise
        "clipping_ratio": round(clipping_ratio(audio), 5),
        "peak_dbfs": round(peak_dbfs, 2),
        "rms_dbfs": round(rms_dbfs, 2),
    }


# ===========================================================================
# Manifest I/O (mirrors the eval/train scripts)
# ===========================================================================
def _pick_column(columns, candidates, kind):
    lower = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand in lower:
            return lower[cand]
    raise ValueError(f"Could not auto-detect the {kind} column. Columns: {list(columns)}.")


def _resolve(p, data_dir: Path):
    cand = Path(p)
    if cand.is_absolute() and cand.exists():
        return str(cand)
    for base in (data_dir, data_dir / "clips", data_dir / "audio", data_dir / "wav"):
        if (base / p).exists():
            return str(base / p)
    hits = list(data_dir.rglob(Path(p).name))
    return str(hits[0]) if hits else str(data_dir / p)


def load_manifest(manifest, audio_col, text_col):
    manifest = Path(manifest)
    data_dir = manifest.parent
    sfx = manifest.suffix.lower()
    if sfx in (".jsonl", ".ndjson"):
        df = pd.read_json(manifest, lines=True)
    elif sfx == ".json":
        df = pd.read_json(manifest)
    else:
        df = pd.read_csv(manifest, sep="\t" if sfx in (".tsv", ".tab") else ",")
    ac = audio_col or _pick_column(df.columns, AUDIO_COL_CANDIDATES, "audio")
    tc = text_col or _pick_column(df.columns, TEXT_COL_CANDIDATES, "text")
    return [{"audio": _resolve(str(r[ac]), data_dir), "text": str(r[tc])}
            for _, r in df.iterrows()], tc


# ===========================================================================
# Audio I/O + enhancement (lazy imports, with scipy fallbacks)
# ===========================================================================
def load_audio(path, sr=16000):
    try:
        import soundfile as sf
        audio, file_sr = sf.read(str(path), dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
    except Exception:
        from scipy.io import wavfile
        file_sr, audio = wavfile.read(str(path))
        audio = audio.astype(np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if np.issubdtype(audio.dtype, np.integer) or audio.max() > 1.5:
            audio = audio / 32768.0
    if file_sr != sr:
        from scipy.signal import resample_poly
        g = math.gcd(int(file_sr), int(sr))
        audio = resample_poly(audio, sr // g, file_sr // g).astype(np.float32)
    return audio.astype(np.float32), file_sr


def save_wav(path, audio, sr=16000):
    audio = np.clip(audio, -1.0, 1.0)
    try:
        import soundfile as sf
        sf.write(str(path), audio, sr, subtype="PCM_16")
    except Exception:
        from scipy.io import wavfile
        wavfile.write(str(path), sr, (audio * 32767).astype(np.int16))


def normalize_loudness(audio, sr, target_lufs=-23.0):
    try:
        import pyloudnorm as pyln
        meter = pyln.Meter(sr)
        loud = meter.integrated_loudness(audio.astype(np.float64))
        if math.isinf(loud) or math.isnan(loud):
            raise ValueError
        return pyln.normalize.loudness(audio, loud, target_lufs).astype(np.float32)
    except Exception:
        peak = float(np.max(np.abs(audio)))  # fallback: peak-normalise to -1 dBFS
        return (audio * (10 ** (-1 / 20) / peak)).astype(np.float32) if peak > 0 else audio


def denoise(audio, sr):
    import noisereduce as nr
    return nr.reduce_noise(y=audio, sr=sr).astype(np.float32)


def compute_dnsmos(audio, sr):
    from speechmos import dnsmos
    r = dnsmos.run(audio.astype(np.float32), sr)
    return {"dnsmos_ovrl": round(float(r["ovrl_mos"]), 3),
            "dnsmos_sig": round(float(r["sig_mos"]), 3),
            "dnsmos_bak": round(float(r["bak_mos"]), 3)}


# ===========================================================================
# Per-clip processing
# ===========================================================================
def process_clip(rec, args):
    out = {"audio": rec["audio"], "text": rec["text"]}
    try:
        audio, orig_sr = load_audio(rec["audio"], args.out_sr)
    except Exception as e:
        out.update({"error": str(e), "kept": False, "reason": "load_failed"})
        return out
    out["orig_sr"] = orig_sr
    out.update(quality_metrics(audio, args.out_sr))            # metrics on raw audio
    if args.dnsmos:
        try:
            out.update(compute_dnsmos(audio, args.out_sr))
        except Exception as e:
            out["dnsmos_error"] = str(e)

    if not args.measure_only:
        proc = audio
        if args.denoise:
            try:
                proc = denoise(proc, args.out_sr)
            except Exception as e:
                out["denoise_error"] = str(e)
        if not args.no_trim:
            proc, kept = trim_silence(proc, args.out_sr, top_db=args.top_db,
                                      max_silence_ms=args.max_silence_ms)
            out["kept_fraction"] = round(kept, 3)
        if not args.no_normalize:
            proc = normalize_loudness(proc, args.out_sr, args.target_lufs)
        out["trimmed_duration_s"] = round(len(proc) / args.out_sr, 3)
        clean_path = Path(args.output_dir) / "clean" / (Path(rec["audio"]).stem + ".wav")
        clean_path.parent.mkdir(parents=True, exist_ok=True)
        save_wav(clean_path, proc, args.out_sr)
        out["clean_audio"] = str(clean_path)

    # Quality gate
    reasons = []
    if not math.isnan(out["snr_db"]) and out["snr_db"] < args.min_snr:
        reasons.append(f"snr<{args.min_snr}")
    if out["duration_s"] < args.min_duration:
        reasons.append("too_short")
    if args.max_duration and out["duration_s"] > args.max_duration:
        reasons.append("too_long")
    if out["clipping_ratio"] > args.max_clipping:
        reasons.append("clipping")
    if args.dnsmos and "dnsmos_ovrl" in out and out["dnsmos_ovrl"] < args.min_dnsmos:
        reasons.append(f"dnsmos<{args.min_dnsmos}")
    out["kept"] = len(reasons) == 0
    out["reason"] = ";".join(reasons)
    return out


# ===========================================================================
# Main
# ===========================================================================
def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True)
    p.add_argument("--audio-col", default=None)
    p.add_argument("--text-col", default=None)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--out-sr", type=int, default=16000)
    p.add_argument("--measure-only", action="store_true")
    # enhancement
    p.add_argument("--denoise", action="store_true", help="needs noisereduce; off by default (ASR-risky)")
    p.add_argument("--no-trim", action="store_true")
    p.add_argument("--no-normalize", action="store_true")
    p.add_argument("--top-db", type=float, default=30.0)
    p.add_argument("--max-silence-ms", type=int, default=400)
    p.add_argument("--target-lufs", type=float, default=-23.0)
    p.add_argument("--dnsmos", action="store_true", help="needs `pip install speechmos`")
    # quality gate
    p.add_argument("--min-snr", type=float, default=-999.0)
    p.add_argument("--min-dnsmos", type=float, default=0.0)
    p.add_argument("--min-duration", type=float, default=0.0)
    p.add_argument("--max-duration", type=float, default=0.0)
    p.add_argument("--max-clipping", type=float, default=1.0)
    p.add_argument("--num-workers", type=int, default=1)
    return p.parse_args()


def _worker(args_tuple):
    rec, args = args_tuple
    return process_clip(rec, args)


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records, _tc = load_manifest(args.manifest, args.audio_col, args.text_col)
    print(f"[qc] {len(records)} clips from {args.manifest} | mode="
          f"{'measure-only' if args.measure_only else 'enhance'}")

    try:
        from tqdm import tqdm
    except Exception:
        def tqdm(x, **k):
            return x

    results = []
    if args.num_workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=args.num_workers) as ex:
            for r in tqdm(ex.map(_worker, [(rec, args) for rec in records]), total=len(records)):
                results.append(r)
    else:
        for rec in tqdm(records, total=len(records)):
            results.append(process_clip(rec, args))

    df = pd.DataFrame(results)
    df.to_csv(out_dir / "metrics.csv", index=False)

    # cleaned + kept manifests
    kept = df[df["kept"]].copy()
    audio_field = "clean_audio" if "clean_audio" in df.columns else "audio"
    kept_manifest = kept[[audio_field, "text"]].rename(columns={audio_field: "audio"})
    kept_manifest.to_csv(out_dir / "manifest_kept.tsv", sep="\t", index=False)
    if not args.measure_only:
        df[df["clean_audio"].notna()][["clean_audio", "text"]].rename(
            columns={"clean_audio": "audio"}).to_csv(out_dir / "manifest_clean.tsv", sep="\t", index=False)

    # Report
    snr = df["snr_db"].dropna()
    print("\n==== quality report ====")
    print(f"clips: {len(df)} | kept: {int(df['kept'].sum())} | dropped: {int((~df['kept']).sum())}")
    if len(snr):
        qs = np.percentile(snr, [5, 25, 50, 75, 95])
        print(f"SNR dB  p5/p25/p50/p75/p95: {qs[0]:.1f}/{qs[1]:.1f}/{qs[2]:.1f}/{qs[3]:.1f}/{qs[4]:.1f}")
        print(f"SNR < 5 dB: {int((snr < 5).sum())} clips ({100*(snr<5).mean():.1f}%)")
    print(f"clipping >1%: {int((df['clipping_ratio'] > 0.01).sum())} clips")
    if "dnsmos_ovrl" in df.columns:
        dm = df["dnsmos_ovrl"].dropna()
        if len(dm):
            print(f"DNSMOS ovrl p25/p50/p75: "
                  f"{np.percentile(dm,25):.2f}/{np.percentile(dm,50):.2f}/{np.percentile(dm,75):.2f}")
    if (~df["kept"]).any():
        reasons = df.loc[~df["kept"], "reason"].str.split(";").explode()
        print("drop reasons:", dict(reasons.value_counts()))
    print(f"\nmetrics  -> {out_dir/'metrics.csv'}")
    print(f"kept set -> {out_dir/'manifest_kept.tsv'}  ({len(kept_manifest)} clips)")
    if not args.measure_only:
        print(f"clean set-> {out_dir/'manifest_clean.tsv'}")


if __name__ == "__main__":
    main()
