#!/usr/bin/env python
"""score_mog_agreement.py — per-clip transcript-audio agreement scoring for Mogadishu.

The Mogadishu data is atomic (one recording per utterance, image-description
elicitation), so there is nothing to re-segment. Instead this scores each
existing (clip, transcript) pair with two independent signals:

  1. align_score : MMS_FA forced-alignment score (mean token probability).
                   A wrong-content transcript aligns badly to its own audio;
                   a merely-misspelled one aligns tolerably (3 and c are the
                   same sound). This is the same signal gated at 0.6 on the
                   recovered Maxatire data.
  2. model_cer   : greedy CER of the joint W2V-BERT CTC model against the
                   afri_text-standardised reference.

Stage 1 (default): score all clips -> <out-dir>/mog_scores.tsv
Stage 2 (--apply-filter): read the scores, report the distribution, and emit
  train_clean_v2.tsv keeping a clip unless it fails BOTH gates
  (align_score < --min-align AND model_cer > --max-cer). Use --rule any to
  drop on either gate instead (stricter).

Resumable: re-running skips utt_ids already present in mog_scores.tsv.

Example (MeluXina, 1 GPU):
  python score_mog_agreement.py \
      --tsv  $MOG/manifests_clean/train_clean.tsv \
      --model $BASE/_joint/w2vbert/ctc_h100 \
      --processor $BASE/_union/processor \
      --out-dir $MOG/manifests_clean \
      --remap $BASE=$AFRI_BASE

  python score_mog_agreement.py --apply-filter \
      --tsv $MOG/manifests_clean/train_clean.tsv \
      --out-dir $MOG/manifests_clean \
      --min-align 0.6 --max-cer 0.7 --rule both --drop-digits
"""

import argparse
import os
import re
import sys

import numpy as np
import pandas as pd
import torch
import torchaudio

# ----------------------------------------------------------------------------
# Text handling
# ----------------------------------------------------------------------------
try:
    from afri_text import standardise  # canonical: standardise(text, lang)
except ImportError:
    def standardise(text: str, lang: str) -> str:  # fallback, som ASCII-fold
        import unicodedata
        text = unicodedata.normalize("NFKD", text)
        text = "".join(c for c in text if not unicodedata.combining(c))
        text = text.lower()
        text = re.sub(r"[^a-z' ]", " ", text)
        return re.sub(r"\s+", " ", text).strip()
    print("WARNING: afri_text not importable — using fallback standardiser. "
          "Run from the repo root so model_cer matches training text norm.",
          file=sys.stderr)

_MMS_OK = re.compile(r"[^a-z' ]")

def words_for_fa(text: str) -> list[str]:
    """MMS_FA dictionary covers a-z and apostrophe; strip everything else."""
    text = _MMS_OK.sub(" ", text.lower())
    return [w for w in text.split() if w]


def cer(ref: str, hyp: str) -> float:
    """Character error rate, plain Levenshtein (numpy DP)."""
    r, h = list(ref), list(hyp)
    if not r:
        return float(len(h) > 0)
    prev = np.arange(len(h) + 1)
    for i, rc in enumerate(r, 1):
        cur = np.empty(len(h) + 1, dtype=np.int64)
        cur[0] = i
        for j, hc in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc))
        prev = cur
    return float(prev[-1]) / len(r)


# ----------------------------------------------------------------------------
# Scoring stage
# ----------------------------------------------------------------------------
def run_scoring(args, device):
    from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertProcessor

    df = pd.read_csv(args.tsv, sep="\t", dtype=str)
    df["duration"] = df["duration"].astype(float)
    if args.remap:
        old, new = args.remap.split("=", 1)
        df["audio"] = df["audio"].str.replace(old, new, regex=False)

    # sanity: paths resolve (the cross-host trap, checked eagerly this time)
    probe = df["audio"].head(20)
    missing = [p for p in probe if not os.path.exists(p)]
    if missing:
        sys.exit(f"ERROR: {len(missing)}/20 probed audio paths do not resolve "
                 f"(first: {missing[0]}). Fix --remap before scoring.")

    scores_path = os.path.join(args.out_dir, "mog_scores.tsv")
    done = set()
    if os.path.exists(scores_path):
        done = set(pd.read_csv(scores_path, sep="\t", usecols=["utt_id"],
                               dtype=str)["utt_id"])
        print(f"resume: {len(done)} clips already scored")
    todo = df[~df["utt_id"].isin(done)].sort_values("duration")
    print(f"scoring {len(todo)} / {len(df)} clips on {device}")

    # --- MMS_FA (forced aligner) ---
    bundle = torchaudio.pipelines.MMS_FA
    fa_model = bundle.get_model(with_star=False).to(device).eval()
    fa_tokenizer = bundle.get_tokenizer()
    fa_aligner = bundle.get_aligner()
    fa_sr = bundle.sample_rate  # 16000

    # --- joint CTC model ---
    processor = Wav2Vec2BertProcessor.from_pretrained(args.processor)
    ctc = Wav2Vec2BertForCTC.from_pretrained(
        args.model, torch_dtype=torch.float16).to(device).eval()

    mode = "a" if done else "w"
    out = open(scores_path, mode)
    if mode == "w":
        out.write("utt_id\talign_score\tmodel_cer\tduration\tspeaker_id\n")

    n_err = 0
    with torch.inference_mode():
        for k, row in enumerate(todo.itertuples(index=False)):
            try:
                wav, sr = torchaudio.load(row.audio)
                if wav.shape[0] > 1:
                    wav = wav.mean(0, keepdim=True)
                if sr != fa_sr:
                    wav = torchaudio.functional.resample(wav, sr, fa_sr)
                wav = wav.to(device)

                ref = standardise(row.sentence, "som")

                # 1) MMS_FA agreement
                fa_words = words_for_fa(ref)
                if fa_words:
                    emission, _ = fa_model(wav)
                    spans = fa_aligner(emission[0], fa_tokenizer(fa_words))
                    tok = [t for word in spans for t in word]
                    weights = np.array([t.end - t.start for t in tok], float)
                    probs = np.array([t.score for t in tok], float)
                    align_score = float((probs * weights).sum() / weights.sum()) \
                        if weights.sum() > 0 else float(probs.mean())
                else:
                    align_score = float("nan")

                # 2) joint-model greedy CER
                feats = processor(wav.squeeze(0).float().cpu().numpy(),
                                  sampling_rate=fa_sr,
                                  return_tensors="pt")
                logits = ctc(feats.input_features.to(device, torch.float16)
                             ).logits
                ids = logits.argmax(-1)[0].cpu()
                hyp = processor.decode(ids, skip_special_tokens=True)
                model_cer = cer(ref, standardise(hyp, "som"))

                out.write(f"{row.utt_id}\t{align_score:.4f}\t{model_cer:.4f}"
                          f"\t{row.duration}\t{row.speaker_id}\n")
            except Exception as e:  # log and continue; audit n_err at the end
                n_err += 1
                out.write(f"{row.utt_id}\tnan\tnan\t{row.duration}"
                          f"\t{row.speaker_id}\n")
                print(f"ERR {row.utt_id}: {type(e).__name__}: {e}",
                      file=sys.stderr)
            if (k + 1) % 200 == 0:
                out.flush()
                print(f"  {k+1}/{len(todo)}")
    out.close()
    print(f"done: {scores_path}  (errors: {n_err})")


# ----------------------------------------------------------------------------
# Filter stage
# ----------------------------------------------------------------------------
def run_filter(args):
    scores_path = os.path.join(args.out_dir, "mog_scores.tsv")
    sc = pd.read_csv(scores_path, sep="\t", dtype={"utt_id": str})
    df = pd.read_csv(args.tsv, sep="\t", dtype=str)
    df["duration"] = df["duration"].astype(float)
    m = df.merge(sc[["utt_id", "align_score", "model_cer"]],
                 on="utt_id", how="left")
    if m["align_score"].isna().any():
        n = int(m["align_score"].isna().sum())
        print(f"WARNING: {n} clips unscored/NaN — treated as FAILING both gates")

    # distribution report — sanity-check before trusting any threshold
    print("\nalign_score percentiles:")
    print(m["align_score"].describe(percentiles=[.05, .1, .25, .5, .75, .9]))
    print("\nmodel_cer percentiles:")
    print(m["model_cer"].describe(percentiles=[.05, .1, .25, .5, .75, .9]))

    fail_align = m["align_score"].fillna(-1) < args.min_align
    fail_cer = m["model_cer"].fillna(2.0) > args.max_cer
    drop = (fail_align & fail_cer) if args.rule == "both" else \
           (fail_align | fail_cer)

    if args.drop_digits:
        has_digit = m["sentence"].str.contains(r"[0-9]", regex=True, na=False)
        print(f"\n--drop-digits: {int(has_digit.sum())} digit-bearing "
              f"sentences added to drop set")
        drop = drop | has_digit

    kept = m[~drop]
    print(f"\nrule={args.rule}  min_align={args.min_align}  "
          f"max_cer={args.max_cer}")
    print(f"fail align only: {int((fail_align & ~fail_cer).sum())}   "
          f"fail cer only: {int((fail_cer & ~fail_align).sum())}   "
          f"fail both: {int((fail_align & fail_cer).sum())}")
    print(f"kept {len(kept)}/{len(m)} clips  "
          f"({kept['duration'].sum()/3600:.1f}h of "
          f"{m['duration'].sum()/3600:.1f}h)")

    out_path = os.path.join(args.out_dir, "train_clean_v2.tsv")
    kept[df.columns].to_csv(out_path, sep="\t", index=False)
    dropped_path = os.path.join(args.out_dir, "dropped_v2.tsv")
    m[drop].to_csv(dropped_path, sep="\t", index=False)
    print(f"wrote {out_path}\n      {dropped_path} (audit this by ear)")


# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tsv", required=True, help="train_clean.tsv")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model", help="joint CTC model dir (scoring stage)")
    p.add_argument("--processor", help="union processor dir (scoring stage)")
    p.add_argument("--remap", help="OLDPREFIX=NEWPREFIX for audio paths")
    p.add_argument("--apply-filter", action="store_true")
    p.add_argument("--min-align", type=float, default=0.6)
    p.add_argument("--max-cer", type=float, default=0.7)
    p.add_argument("--rule", choices=["both", "any"], default="both",
                   help="'both' = drop only clips failing BOTH gates "
                        "(belt-and-braces, default); 'any' = stricter")
    p.add_argument("--drop-digits", action="store_true",
                   help="also drop digit-bearing sentences (~100 clips)")
    args = p.parse_args()

    if args.apply_filter:
        run_filter(args)
    else:
        if not (args.model and args.processor):
            sys.exit("scoring stage needs --model and --processor")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        run_scoring(args, device)


if __name__ == "__main__":
    main()
