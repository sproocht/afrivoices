#!/usr/bin/env python
"""
Stage 01 — Feature extraction for the Wav2Vec2-BERT CTC model.

Reads train.tsv / val.tsv (FLAC on disk, `sentence` already cleaned),
runs the SeamlessM4T feature extractor (80-mel x stride-2 -> 160-dim `input_features` at ~50 fps)
and maps each sentence to character-index labels against vocab.json. 
Writes sharded HF datasets (fp16 features) + the processor.

Build order: 00_build_charset.py -> 01_extract_features.py -> train_ctc_lang.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Same standardiser as 00_build_charset.py — labels MUST be normalised
# identically to the vocab, or they collapse to <unk>.
from afri_text import LANGS, standardise

# Heavy imports are deferred into main() so --help is instant and worker procs
# import them lazily.

MODEL_DEFAULT = "facebook/w2v-bert-2.0"
SR = 16000

# Module-level singletons reused across datasets.map worker processes.
_FE = None
_TOK = None


def _auto_col(df: pd.DataFrame, override: str | None, candidates: list[str],
              required: bool, what: str) -> str | None:
    if override:
        if override not in df.columns:
            sys.exit(f"ERROR: --{what} '{override}' not in TSV columns {list(df.columns)}")
        return override
    for c in candidates:
        if c in df.columns:
            return c
    if required:
        sys.exit(f"ERROR: no {what} column found (tried {candidates}); "
                 f"have {list(df.columns)}. Pass --{what} explicitly.")
    return None


def _load_audio(path: str):
    """Decode FLAC -> mono float32 @ 16 kHz. (Data is already FLAC/16k from prep;
    resample defensively in case a source slipped through.)"""
    import soundfile as sf
    audio, sr = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SR:
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)
    return audio


def _build_example(batch, audio_col, text_col, lang):
    """datasets.map worker. Returns extracted features + char labels."""
    global _FE, _TOK
    audio = _load_audio(batch[audio_col])
    feats = _FE(audio, sampling_rate=SR, return_attention_mask=False).input_features[0]
    feats = np.asarray(feats, dtype=np.float16)          # (T, 160)
    text = standardise(batch[text_col], lang)            # MUST match the vocab
    labels = _TOK(text).input_ids                        # char-index sequence
    return {
        "input_features": feats,
        "labels": labels,
        "input_length": int(feats.shape[0]),
        "label_length": int(len(labels)),
        "duration": float(len(audio) / SR),
    }


def _prepare(df, audio_col, audio_root, dur_col, id_col, dia_col, typ_col,
             text_col, min_s, max_s):
    """TSV rows -> a HF Dataset ready for .map (audio paths resolved, filtered)."""
    from datasets import Dataset

    if audio_root:
        root = Path(audio_root)
        df[audio_col] = df[audio_col].map(
            lambda p: str(p) if Path(str(p)).is_absolute() else str(root / str(p)))

    # Duration filter (prefer the prep-measured column; else decode later).
    if dur_col:
        df = df[(df[dur_col] >= min_s) & (df[dur_col] <= max_s)].copy()

    keep = {audio_col: "._audio", text_col: "._text"}
    cols = {}
    cols["._audio"] = df[audio_col].astype(str).tolist()
    cols["._text"] = df[text_col].astype(str).tolist()
    cols["utt_id"] = (df[id_col].astype(str).tolist() if id_col
                      else [str(i) for i in range(len(df))])
    cols["dialect"] = df[dia_col].astype(str).tolist() if dia_col else ["?"] * len(df)
    cols["type"] = df[typ_col].astype(str).tolist() if typ_col else ["?"] * len(df)
    return Dataset.from_dict(cols)


def _extract(ds, num_proc, max_s, min_s, had_dur_col, lang):
    from datasets import Array2D, Features, Sequence, Value

    out_features = Features({
        "input_features": Array2D(shape=(None, 160), dtype="float16"),
        "labels": Sequence(Value("int32")),
        "input_length": Value("int32"),
        "label_length": Value("int32"),
        "duration": Value("float32"),
        "utt_id": Value("string"),
        "dialect": Value("string"),
        "type": Value("string"),
    })
    ds = ds.map(
        _build_example,
        fn_kwargs={"audio_col": "._audio", "text_col": "._text",
                   "lang": lang},
        remove_columns=["._audio", "._text"],
        features=out_features,
        num_proc=num_proc,
        desc="extract w2v-bert features",
    )
    # If no duration column existed, filter on the measured duration now.
    if not had_dur_col:
        n0 = len(ds)
        ds = ds.filter(lambda d: min_s <= d <= max_s, input_columns=["duration"],
                       num_proc=num_proc)
        print(f"  duration filter [{min_s},{max_s}]s: {n0} -> {len(ds)}")
    # Drop empty-label rows (defensive).
    n1 = len(ds)
    ds = ds.filter(lambda n: n > 0, input_columns=["label_length"])
    if len(ds) != n1:
        print(f"  dropped {n1 - len(ds)} empty-label rows")
    return ds


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-tsv", required=True)
    ap.add_argument("--val-tsv", required=True)
    ap.add_argument("--vocab", required=True, help="vocab.json from stage 00.")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--audio-root", default=None,
                    help="Prefix for relative audio paths in the TSV.")
    # Column overrides (auto-detected if omitted).
    ap.add_argument("--audio-col", default=None)
    ap.add_argument("--text-col", default="sentence")
    ap.add_argument("--id-col", default=None)
    ap.add_argument("--dialect-col", default=None)
    ap.add_argument("--type-col", default=None)
    ap.add_argument("--duration-col", default=None)
    ap.add_argument("--lang", required=True,
                    help="ISO-639-3 language; picks the afri_text.standardise rule "
                         "applied to the labels. MUST match the language the "
                         "vocab.json was built with, else labels go to <unk>.")
    # Filtering / sharding.
    ap.add_argument("--min-s", type=float, default=1.0)
    ap.add_argument("--max-s", type=float, default=30.0,
                    help="CTC has no 30s limit; raise to capture long clips "
                         "(check the adapter constraint in the trainer).")
    ap.add_argument("--num-proc", type=int, default=8)
    ap.add_argument("--train-shards", type=int, default=64)
    ap.add_argument("--val-shards", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0,
                    help="Debug: cap rows per split (e.g. 500 for a smoke test).")
    args = ap.parse_args()

    if args.lang not in LANGS:
        sys.exit(f"ERROR: --lang must be one of {sorted(LANGS)} (got {args.lang!r})")

    global _FE, _TOK
    from transformers import (SeamlessM4TFeatureExtractor, Wav2Vec2BertProcessor,
                              Wav2Vec2CTCTokenizer)

    _FE = SeamlessM4TFeatureExtractor.from_pretrained(args.model)
    _TOK = Wav2Vec2CTCTokenizer(args.vocab, unk_token="<unk>", pad_token="<pad>",
                                word_delimiter_token="|")
    processor = Wav2Vec2BertProcessor(feature_extractor=_FE, tokenizer=_TOK)

    # Guard: a fold language (som/swa) pointed at a vocab that carries non-ASCII
    # letters signals a lang/vocab mismatch. (A union vocab read with a fold lang
    # is fine; a single keep-marks vocab.json with --lang som is not.)
    if LANGS[args.lang].fold_diacritics:
        non_ascii = sorted(k for k in _TOK.get_vocab()
                           if len(k) == 1 and not k.isascii())
        if non_ascii:
            print(f"WARNING: --lang {args.lang} folds diacritics but the vocab has "
                  f"non-ASCII letters {non_ascii}; those labels would be folded "
                  f"away and never match. Check --lang vs --vocab.",
                  file=sys.stderr)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    processor.save_pretrained(out_dir / "processor")
    print(f"Saved processor -> {out_dir / 'processor'}  (vocab {_TOK.vocab_size})")

    for split, tsv_path, n_shards in [
        ("train", args.train_tsv, args.train_shards),
        ("val", args.val_tsv, args.val_shards),
    ]:
        print(f"\n=== {split}: {tsv_path} ===")
        df = pd.read_csv(tsv_path, sep="\t")
        if args.limit:
            df = df.head(args.limit).copy()

        audio_col = _auto_col(df, args.audio_col,
                              ["audio", "path", "filepath", "audio_path", "flac", "wav"],
                              required=True, what="audio-col")
        text_col = _auto_col(df, args.text_col, ["sentence", "text", "transcription"],
                             required=True, what="text-col")
        id_col = _auto_col(df, args.id_col, ["utt_id", "id", "utterance_id"],
                           required=False, what="id-col")
        dia_col = _auto_col(df, args.dialect_col, ["dialect"], required=False,
                            what="dialect-col")
        typ_col = _auto_col(df, args.type_col, ["type"], required=False,
                            what="type-col")
        dur_col = _auto_col(df, args.duration_col, ["duration", "dur", "length_s"],
                            required=False, what="duration-col")
        print(f"  cols -> audio={audio_col} text={text_col} id={id_col} "
              f"dialect={dia_col} type={typ_col} duration={dur_col}")

        ds = _prepare(df, audio_col, args.audio_root, dur_col, id_col, dia_col,
                      typ_col, text_col, args.min_s, args.max_s)
        ds = _extract(ds, args.num_proc, args.max_s, args.min_s,
                      had_dur_col=bool(dur_col), lang=args.lang)

        hrs = sum(ds["duration"]) / 3600.0
        print(f"  {split}: {len(ds):,} utts, {hrs:.1f}h, "
              f"frames {min(ds['input_length'])}-{max(ds['input_length'])}")
        save_path = out_dir / split
        ds.save_to_disk(str(save_path), num_shards=n_shards)
        print(f"  saved -> {save_path}")

    print("\nDone. Next: train_ctc_lang.py --features-dir", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
