#!/usr/bin/env python3
"""
assemble_external_pool.py — merge the gate-surviving kept-manifests into one
training-ready external pool, applying (in order):

  1. DURATION CEILING (--max-sec, default 30): clips longer than the training
     feature window are excluded (ledger reason=too_long). Match this to
     whatever 01_extract_features does with over-length clips.
  2. DEDUPE: rows sharing the same afri_text-standardised transcript AND
     duration within --dup-dur-tol seconds are duplicates ONLY when
     (a) they come from DIFFERENT origins (the same recording surfacing in
     two corpora — the Maseno clip-reuse risk), or (b) they share origin AND
     speaker (a re-submission). Same-origin different-speaker re-reads of a
     shared prompt are the corpus design (Common Voice records each sentence
     across many contributors) and are KEPT. Highest-align copy wins
     (reason=dup_suspect).
  3. PER-SPEAKER CAP (--cap-hours, default 6): per speaker, rows are ranked
     tier-first (--prefer-origins, e.g. validated over other), then by
     align_score, and kept until the cap; the rest drop (reason=speaker_cap).
     Speakers whose id ends in '_unk' are EXEMPT — that label means UNKNOWN
     (possibly many) speakers, not one voice; capping it would amputate a
     source. (Optional later: cluster_speakers.py the _unk sources to recover
     real structure, then re-assemble.)

Inputs: --kept manifests (gate survivors, standard 8-column schema; extra
columns are dropped in the pool output) and --scores files (merged on utt_id
for align_score ranking). Outputs: the pool tsv, an exclusion ledger
(<pool>_excluded.tsv with reasons), and a per-origin summary.

Example:
  python assemble_external_pool.py --lang luo \
    --kept  $S26/kept_cv26_validated.tsv $S26/kept_cv26_other.tsv \
            $ST/kept_thiomi.tsv $SW/kept_waxal.tsv $SO/kept_openbible_cap6h.tsv \
    --scores $S26/mog_scores.tsv $ST/mog_scores.tsv \
             $SW/mog_scores.tsv $SO/mog_scores.tsv \
    --prefer-origins cv26_validated \
    --out $M/luo_external_pool.tsv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

try:
    from afri_text import standardise
except ImportError:
    sys.exit("ERROR: run from the hackathon repo root so afri_text imports.")

POOL_COLS = ["utt_id", "audio", "sentence", "duration", "speaker_id",
             "dialect", "type", "origin"]


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kept", nargs="+", required=True,
                    help="gate-surviving manifests (kept_*.tsv)")
    ap.add_argument("--scores", nargs="+", required=True,
                    help="mog_scores.tsv files (merged on utt_id)")
    ap.add_argument("--lang", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-sec", type=float, default=30.0)
    ap.add_argument("--dup-dur-tol", type=float, default=0.3)
    ap.add_argument("--cap-hours", type=float, default=6.0)
    ap.add_argument("--prefer-origins", nargs="*", default=[],
                    help="origins ranked ABOVE the rest inside the speaker "
                         "cap (listed order = priority)")
    args = ap.parse_args()

    frames = []
    for p in args.kept:
        df = pd.read_csv(p, sep="\t", dtype=str)
        missing = [c for c in POOL_COLS if c not in df.columns]
        if missing:
            sys.exit(f"ERROR: {p} lacks {missing}")
        frames.append(df[POOL_COLS])
    pool = pd.concat(frames, ignore_index=True)
    pool["duration"] = pool["duration"].astype(float)
    if pool["utt_id"].duplicated().any():
        sys.exit("ERROR: duplicate utt_ids across kept manifests — same "
                 "source ingested twice?")

    sc = pd.concat([pd.read_csv(p, sep="\t", dtype={"utt_id": str})
                    for p in args.scores], ignore_index=True)
    sc = sc.drop_duplicates("utt_id")[["utt_id", "align_score", "model_cer"]]
    pool = pool.merge(sc, on="utt_id", how="left")
    n_noscore = int(pool["align_score"].isna().sum())
    if n_noscore:
        print(f"WARNING: {n_noscore} pool rows have no score (rank last)")

    excluded = []

    # 1. duration ceiling ---------------------------------------------------
    too_long = pool["duration"] > args.max_sec
    for r in pool[too_long].itertuples(index=False):
        excluded.append((r.utt_id, r.origin, "too_long", f"{r.duration:.1f}s"))
    pool = pool[~too_long].copy()
    print(f"duration ceiling {args.max_sec}s: dropped {int(too_long.sum())} "
          f"clips ({pool['duration'].sum()/3600:.1f} h remain)")

    # 2. cross-source dedupe ------------------------------------------------
    pool["std"] = pool["sentence"].map(
        lambda s: standardise(str(s), args.lang))
    pool = pool.sort_values("align_score", ascending=False,
                            na_position="last").reset_index(drop=True)
    drop_idx = set()
    for _, grp in pool.groupby("std", sort=False):
        if len(grp) < 2 or not grp["std"].iloc[0]:
            continue
        kept = []   # (duration, origin, speaker) of survivors, align-desc order
        for idx, dur, org, spk in zip(grp.index, grp["duration"],
                                      grp["origin"], grp["speaker_id"]):
            dup = any(abs(dur - kd) <= args.dup_dur_tol
                      and (ko != org or ks == spk)
                      for kd, ko, ks in kept)
            if dup:
                drop_idx.add(idx)
            else:
                kept.append((dur, org, spk))
    for r in pool.loc[sorted(drop_idx)].itertuples(index=False):
        excluded.append((r.utt_id, r.origin, "dup_suspect", r.std[:60]))
    pool = pool.drop(index=drop_idx)
    print(f"dedupe (same text, duration ±{args.dup_dur_tol}s, cross-origin "
          f"or same-speaker only): dropped {len(drop_idx)} clips")

    # 3. per-speaker cap ----------------------------------------------------
    rank = {o: i for i, o in enumerate(args.prefer_origins)}
    pool["tier"] = pool["origin"].map(lambda o: rank.get(o, len(rank)))
    pool = pool.sort_values(["speaker_id", "tier", "align_score"],
                            ascending=[True, True, False],
                            na_position="last")
    exempt = pool["speaker_id"].str.endswith("_unk")
    cum_h = pool.groupby("speaker_id")["duration"].cumsum() / 3600
    over = (cum_h > args.cap_hours) & ~exempt
    for r in pool[over].itertuples(index=False):
        excluded.append((r.utt_id, r.origin, "speaker_cap", r.speaker_id))
    n_exempt_spk = pool.loc[exempt, "speaker_id"].nunique()
    if n_exempt_spk:
        h_ex = pool.loc[exempt, "duration"].sum() / 3600
        print(f"cap exemption: {n_exempt_spk} '_unk' speaker group(s), "
              f"{h_ex:.1f} h (unknown != single voice)")
    pool = pool[~over]
    print(f"speaker cap {args.cap_hours}h: dropped {int(over.sum())} clips")

    # write -----------------------------------------------------------------
    pool = pool.sort_values("utt_id")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pool[POOL_COLS].to_csv(out, sep="\t", index=False)
    led = out.with_name(out.stem + "_excluded.tsv")
    pd.DataFrame(excluded, columns=["utt_id", "origin", "reason", "detail"]
                 ).to_csv(led, sep="\t", index=False)

    print(f"\nwrote {out}: {len(pool):,} clips / "
          f"{pool['duration'].sum()/3600:.1f} h")
    for origin, g in pool.groupby("origin"):
        print(f"  {origin:<20} {len(g):>7,} clips  "
              f"{g['duration'].sum()/3600:6.1f} h  "
              f"{g['speaker_id'].nunique():>4} speakers")
    print(f"exclusion ledger: {led} ({len(excluded)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
