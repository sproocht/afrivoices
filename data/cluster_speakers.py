#!/usr/bin/env python3
"""
cluster_speakers.py — recover honest speaker structure for a manifest whose
speaker metadata is missing or untrustworthy (e.g. OpenBible's global
SPEAKER_00 that human listening contradicts), and check a pool against
reference speakers (e.g. DhoNam vs the ANV luo val speakers).

Pipeline:
  1. EMBED   every clip with ECAPA-TDNN (speechbrain spkrec-ecapa-voxceleb),
             L2-normalised; cached to --save-embeddings (.npy + .ids.txt) so
             the expensive step never reruns.
  2. CLUSTER agglomerative (average-link, cosine) on a stratified sample
             (--cluster-sample; AHC is O(n^2)); threshold either fixed
             (--distance-threshold) or picked by silhouette over a small grid.
  3. ASSIGN  every clip to its nearest cluster centroid (cosine); low-sim
             assignments (< --min-assign-sim) become spk_unk.
  4. REPORT  clips/hours per pseudo-speaker + cross-tab against
             --crosstab-cols (e.g. book,testament): narrator-per-book shows as
             high per-book purity; dramatised audio shows mixed clusters
             within a book.
  5. REWRITE speaker_id -> {prefix}_spk{NN} into --out-manifest (never
             in-place).

Reference-overlap mode (--ref-embeddings + --ref-labels): report, per cluster,
the max centroid-vs-reference-clip cosine and the matching reference speaker;
matches above --ref-flag-sim are flagged LEAK-RISK. Build the reference side
with --embed-only on the ANV val manifest first.

Examples:
  # 1) embed + cluster OpenBible, rewrite speakers
  python cluster_speakers.py --manifest $M/openbible.tsv \
      --save-embeddings $BASE/Dholuo/external/emb/openbible \
      --crosstab-cols book,testament --speaker-prefix openbible \
      --out-manifest $M/openbible_spk.tsv

  # 2) embed ANV luo val clips once (reference side)
  python cluster_speakers.py --manifest $BASE/Dholuo/manifests_clean/dev.tsv \
      --embed-only --save-embeddings $BASE/Dholuo/external/emb/anv_val

  # 3) DhoNam vs ANV val speakers (the mandatory leak check)
  python cluster_speakers.py --manifest $M/dhonam_unlab.tsv \
      --save-embeddings $BASE/Dholuo/external/emb/dhonam \
      --speaker-prefix dhonam --out-manifest $M/dhonam_spk.tsv \
      --ref-embeddings $BASE/Dholuo/external/emb/anv_val.npy \
      --ref-labels    $BASE/Dholuo/external/emb/anv_val.labels.txt
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SR = 16000


# --------------------------------------------------------------------------- embed
def embed_manifest(df, out_prefix, batch_size=32, max_sec=20.0, device=None):
    """ECAPA embeddings for every manifest row, cached to
    {out_prefix}.npy / .ids.txt / .labels.txt (labels = manifest speaker_id,
    used when this run is the REFERENCE side)."""
    npy = Path(f"{out_prefix}.npy")
    ids_f = Path(f"{out_prefix}.ids.txt")
    if npy.exists() and ids_f.exists():
        ids = [l.rstrip("\n") for l in open(ids_f)]
        if ids == df["utt_id"].tolist():
            print(f"embeddings cache hit: {npy}")
            return np.load(npy)
        print("cache exists but ids differ -> recomputing")

    import torch
    import soundfile as sf
    from speechbrain.inference import EncoderClassifier
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    enc = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        run_opts={"device": device})
    max_n = int(max_sec * SR)

    embs = np.zeros((len(df), 192), dtype=np.float32)
    batch, idxs = [], []

    def flush():
        nonlocal batch, idxs
        if not batch:
            return
        lens = np.array([len(x) for x in batch], dtype=np.float32)
        T = int(lens.max())
        # every dtype explicit: speechbrain's encode_batch casts wavs to
        # float32 but NOT wav_lens, and ECAPA's length_to_mask builds the
        # SE/ASP mask with the LENGTHS dtype — float64 lengths promote the
        # pooled stats to double and conv1d crashes ("Input type (double)
        # and bias type (float)"). Shared/foreign envs can promote implicit
        # tensor creation, so nothing here is left to defaults.
        wavs = torch.zeros(len(batch), T, dtype=torch.float32)
        for i, x in enumerate(batch):
            wavs[i, :len(x)] = torch.from_numpy(
                np.ascontiguousarray(x, dtype=np.float32))
        rel = torch.tensor(lens / T, dtype=torch.float32)
        with torch.no_grad():
            e = enc.encode_batch(wavs.to(device=device, dtype=torch.float32),
                                 rel.to(device=device, dtype=torch.float32))
        e = e.squeeze(1).cpu().numpy()
        e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-9
        for i, j in enumerate(idxs):
            embs[j] = e[i]
        batch, idxs = [], []

    for j, r in enumerate(df.itertuples(index=False)):
        try:
            y, sr = sf.read(r.audio, dtype="float32")
            if y.ndim > 1:
                y = y.mean(axis=1)
            if sr != SR:
                raise ValueError(f"expected {SR} Hz FLAC, got {sr}")
            batch.append(y[:max_n])
            idxs.append(j)
        except Exception as e:
            print(f"  SKIP {r.utt_id}: {type(e).__name__}: {e}", file=sys.stderr)
            embs[j] = 0.0  # zero vector -> lands in spk_unk at assignment
        if len(batch) >= batch_size:
            flush()
        if (j + 1) % 2000 == 0:
            print(f"  embedded {j + 1}/{len(df)}", flush=True)
    flush()

    npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(npy, embs)
    ids_f.write_text("\n".join(df["utt_id"]) + "\n")
    Path(f"{out_prefix}.labels.txt").write_text(
        "\n".join(df["speaker_id"].astype(str)) + "\n")
    print(f"saved {npy}  ({embs.shape})")
    return embs


# --------------------------------------------------------------------------- cluster
def pick_clusters(sample, thresholds):
    """AHC over a threshold grid; return (labels, threshold) with best
    silhouette (ties -> fewer clusters). Requires >=2 clusters to score."""
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_score
    best = None
    print("threshold sweep (cosine distance):")
    for t in thresholds:
        lab = AgglomerativeClustering(
            n_clusters=None, distance_threshold=t,
            metric="cosine", linkage="average").fit_predict(sample)
        k = lab.max() + 1
        if k < 2 or k >= len(sample):
            print(f"  t={t:.2f}: k={k} (unscorable)")
            continue
        s = silhouette_score(sample, lab, metric="cosine")
        print(f"  t={t:.2f}: k={k:>3}  silhouette={s:.3f}")
        if best is None or s > best[0] + 1e-9 or (abs(s - best[0]) <= 1e-9
                                                  and k < best[2]):
            best = (s, lab, k, t)
    if best is None:
        sys.exit("ERROR: no threshold produced 2..n-1 clusters — set "
                 "--distance-threshold manually after inspecting similarities.")
    print(f"chosen: t={best[3]:.2f}, k={best[2]}, silhouette={best[0]:.3f}")
    return best[1], best[3]


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--save-embeddings", required=True,
                    help="prefix for the .npy/.ids.txt/.labels.txt cache")
    ap.add_argument("--embed-only", action="store_true",
                    help="compute+cache embeddings and exit (reference side)")
    ap.add_argument("--out-manifest", default=None,
                    help="rewritten manifest (required unless --embed-only)")
    ap.add_argument("--speaker-prefix", default="spk")
    ap.add_argument("--cluster-sample", type=int, default=4000,
                    help="AHC sample size (0 = all rows; O(n^2)!)")
    ap.add_argument("--distance-threshold", type=float, default=0.0,
                    help="fixed AHC cosine-distance threshold; 0 = pick by "
                         "silhouette over --threshold-grid")
    ap.add_argument("--threshold-grid", default="0.40,0.45,0.50,0.55,0.60,0.65,0.70")
    ap.add_argument("--min-assign-sim", type=float, default=0.40,
                    help="clips whose best centroid cosine similarity is below "
                         "this become spk_unk")
    ap.add_argument("--crosstab-cols", default=None,
                    help="manifest columns to cross-tab clusters against, "
                         "e.g. 'book,testament'")
    ap.add_argument("--ref-embeddings", default=None)
    ap.add_argument("--ref-labels", default=None)
    ap.add_argument("--ref-flag-sim", type=float, default=0.60,
                    help="centroid-vs-reference cosine above this is LEAK-RISK")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-sec", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    df = pd.read_csv(args.manifest, sep="\t", dtype=str)
    df["duration"] = df["duration"].astype(float)
    print(f"{len(df):,} clips / {df['duration'].sum()/3600:.1f} h")

    embs = embed_manifest(df, args.save_embeddings,
                          batch_size=args.batch_size, max_sec=args.max_sec)
    if args.embed_only:
        return 0
    if not args.out_manifest:
        sys.exit("ERROR: --out-manifest required unless --embed-only")

    valid = np.linalg.norm(embs, axis=1) > 0.5
    rng = np.random.default_rng(args.seed)
    vidx = np.flatnonzero(valid)
    n_s = (len(vidx) if not args.cluster_sample
           else min(args.cluster_sample, len(vidx)))
    sidx = rng.choice(vidx, size=n_s, replace=False)
    sample = embs[sidx]

    # structure diagnostic: median nearest-neighbour cosine on the sample.
    # Same-speaker ECAPA pairs typically sit ~0.55-0.8; a median much below
    # 0.45 means weak speaker structure and clustering will fragment.
    S = sample @ sample.T
    np.fill_diagonal(S, -1.0)
    nn_med = float(np.median(S.max(axis=1)))
    print(f"sample nearest-neighbour cosine: median {nn_med:.2f}")
    if nn_med < 0.45:
        print("  WARNING: weak neighbour structure — expect fragmentation; "
              "inspect embeddings before trusting any clustering.")

    if args.distance_threshold > 0:
        from sklearn.cluster import AgglomerativeClustering
        lab = AgglomerativeClustering(
            n_clusters=None, distance_threshold=args.distance_threshold,
            metric="cosine", linkage="average").fit_predict(sample)
        thr = args.distance_threshold
        print(f"fixed t={thr}: k={lab.max()+1}")
    else:
        thresholds = [float(x) for x in args.threshold_grid.split(",")]
        lab, thr = pick_clusters(sample, thresholds)

    k = lab.max() + 1
    sizes = np.bincount(lab, minlength=k)
    singleton_frac = float((sizes == 1).mean())
    if singleton_frac > 0.3 or k > 0.2 * len(sample):
        print(f"  WARNING: degenerate clustering ({k} clusters, "
              f"{singleton_frac:.0%} singletons) — these labels are NOT "
              f"reliable speakers. Do not ship this speaker map; inspect the "
              f"similarity distribution / threshold instead.")
    cents = np.stack([sample[lab == c].mean(axis=0) for c in range(k)])
    cents /= np.linalg.norm(cents, axis=1, keepdims=True) + 1e-9

    sims = embs @ cents.T
    best = sims.argmax(axis=1)
    best_sim = sims.max(axis=1)
    assign = np.where(valid & (best_sim >= args.min_assign_sim), best, -1)

    names = {c: f"{args.speaker_prefix}_spk{c:02d}" for c in range(k)}
    names[-1] = f"{args.speaker_prefix}_spk_unk"
    df["speaker_id"] = [names[int(a)] for a in assign]

    print(f"\n{'cluster':<22}{'clips':>8}{'hours':>8}{'med-sim':>9}")
    for c in list(range(k)) + [-1]:
        m = assign == c
        if not m.any():
            continue
        print(f"{names[c]:<22}{int(m.sum()):>8,}"
              f"{df.loc[m, 'duration'].sum()/3600:>8.1f}"
              f"{np.median(best_sim[m]):>9.2f}")

    if args.crosstab_cols:
        for col in args.crosstab_cols.split(","):
            col = col.strip()
            if col not in df.columns:
                print(f"(crosstab: '{col}' not in manifest — re-run prep with "
                      f"--keep-cols to carry it)")
                continue
            ct = pd.crosstab(df[col], df["speaker_id"])
            purity = (ct.max(axis=1) / ct.sum(axis=1))
            print(f"\ncross-tab vs {col}: mean per-{col} purity "
                  f"{purity.mean():.2f} (1.0 = one voice per {col})")
            if ct.shape[1] <= 12:
                print(ct.to_string(max_rows=25))
            else:
                summ = pd.DataFrame({
                    "clips": ct.sum(axis=1),
                    "dominant": ct.idxmax(axis=1),
                    "purity": purity.round(2)})
                print(summ.to_string(max_rows=25))

    if args.ref_embeddings:
        ref = np.load(args.ref_embeddings)
        ref /= np.linalg.norm(ref, axis=1, keepdims=True) + 1e-9
        ref_lab = [l.rstrip("\n") for l in open(args.ref_labels)] \
            if args.ref_labels else [f"ref{i}" for i in range(len(ref))]
        rs = cents @ ref.T                       # k x n_ref
        best_j = rs.argmax(axis=1)
        best_s = rs.max(axis=1)
        order = np.argsort(-best_s)
        show = [c for c in range(k) if best_s[c] >= args.ref_flag_sim]
        show += [c for c in order[:5] if c not in show]
        print(f"\nreference overlap (flag >= {args.ref_flag_sim}; showing "
              f"flagged + top 5 of {k}):")
        any_flag = False
        for c in show:
            flag = best_s[c] >= args.ref_flag_sim
            any_flag |= flag
            print(f"  {names[c]:<22} max-sim {best_s[c]:.3f} vs "
                  f"{ref_lab[int(best_j[c])]:<24}"
                  f"{'  << LEAK-RISK' if flag else ''}")
        if any_flag:
            print("  -> drop flagged clusters from any training pool (val-"
                  "speaker disjointness), or ear-verify before keeping.")

    df.to_csv(args.out_manifest, sep="\t", index=False)
    print(f"\nwrote {args.out_manifest} (speaker_id rewritten; original "
          f"manifest untouched)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
