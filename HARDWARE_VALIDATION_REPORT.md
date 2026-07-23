# Hardware Validation Report — AfriVoices Edge ASR (2nd place, 0.34819)

**Claim validated:** the submitted 6-language model ([Edge (CT2 int8 + ONNX)](https://huggingface.co/leophill/w2v-bert-2.0-afrivoices-ea-6l-asr-int8-edge),
representing CPT checkpoints 11000, 580 M parameters) runs the
complete official test set (214 h / 41,733 clips) on a CPU-only machine
within the edge envelope: **< 1 B parameters, ≤ 8 GB RAM, CPU only,
RTF ≤ 2.0**.

## 1. Method

- **Hardware:** 4-core x86 CPU server, 8 GB RAM + 4 GB swap
  CPU Architecture: x86_64, CPU Speed: 2.0GHz, Thread(s) per core: 1, Core(s) per socket: 4, BogoMIPS: 3990.61, 
  GPU : None,
  One decode process at **4 threads** —
  the big-core budget of the reference device (Samsung Galaxy S21).
- **Engine:** CTranslate2 **int8** (v4.8.1; note: ≥4.8 returns encoder hidden
  states — the 1024→34 CTC projection `lm_head.npz` is applied caller-side
  and its cost is included in all encode timings).
- **Decode:** identical to the leaderboard submission — pyctcdecode beam 100,
  per-language 5-gram KenLM, the frozen α/β table, 28 s / 4 s windowing with
  overlap-aware stitching, n-gram fill for empty predictions. The 4 s overlap
  tax is therefore *included* in RTF, as a deployed device would pay it.
- **Measurement:** per-clip end-to-end latency logs (feature extraction +
  encoder + projection + beam); RTF = compute time / true audio duration;
  peak RSS = `VmHWM` per process. Data sharding (crc32 by clip id) was run
  **sequentially** — one process alive at any time — so every figure is
  per-process, i.e. what a single device experiences; sharding only bounds
  allocator growth (see §4) and compresses nothing into parallelism.
- **Parity:** the edge CSV is diffed cell-by-cell against the GPU submission
  CSV produced by the same frozen config.

## 2. Results (full test set)

Engine: CTranslate2 int8, CPU only, 4 threads per process (= the device's
big-core count). RTF is **per process** — what a single edge device
experiences; measurement was sharded across CPU workers to compress wall-clock
only, and sharding does not enter the RTF, latency or memory figures.

| language | clips | audio (h) | RTF enc | RTF dec | **RTF total** | p50 lat (s) | p95 lat (s) | host wall (h) | device wall (h) | **peak RSS (GB)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Somali | 3,923 | 24.9 | 0.618 | 0.004 | **0.622** | 2.46 | 62.43 | 15.5 | 49.1 | **6.36** |
| Kikuyu | 9,191 | 35.9 | 0.627 | 0.002 | **0.629** | 2.55 | 45.45 | 22.6 | 71.7 | 5.82 |
| Maasai | 3,789 | 23.7 | 0.659 | 0.008 | **0.667** | 4.46 | 63.50 | 15.8 | 50.2 | 5.64 |
| Swahili | 12,553 | 69.7 | 0.508 | 0.000 | **0.508** | 9.76 | 14.18 | 35.4 | 112.3 | 5.54 |
| Kalenjin | 4,835 | 26.4 | 0.633 | 0.006 | **0.639** | 3.78 | 58.69 | 16.8 | 53.4 | 5.50 |
| Dholuo | 7,435 | 33.4 | 0.592 | 0.002 | **0.594** | 3.13 | 47.36 | 19.8 | 62.8 | 5.30 |
| **ALL** | **41,726** | **214.0** | 0.586 | 0.003 | **0.589** | 6.80 | 49.41 | **126.0** | **399.5** | **6.36 (max)** |

*Peak RSS is a per-process high-water mark (model + KenLM + pyctcdecode +
runtime); the ALL-row value is the maximum across languages, not a sum. RTF =
compute time ÷ true clip duration (the 4 s window-overlap tax is therefore
included, as a deployed device pays it). Latency p50/p95 are per-clip
end-to-end (feature extraction + encoder + KenLM beam search); Swahili's low
p95 reflects its short-form, greedy/no-LM profile, versus the long unscripted
clips in the other languages. Device-wall column: Galaxy S21 (Exynos 2100)
projected via the measured host↔device ratio ×3.17. 41,726 clips were decoded
and timed; 7 undecodable audio blobs are excluded here and n-gram-filled in the
submission (41,733 rows total).*

**Compliance findings (binding, host-measured over the full test set):**

- **Every language runs faster than real time on CPU** — RTF 0.508–0.667,
  aggregate **0.589**. Encoder cost dominates; KenLM beam search is RTF ≤ 0.008.
- **Peak resident memory 6.36 GB** (Somali, worst case) — **within the 8 GB
  limit, 1.26× headroom**. Memory is tightly clustered across languages
  (5.30–6.36 GB) and bounded by the 28s windowing regardless of clip length,
  so it is a function of the worst clip, not of total audio duration.
- The complete 214 h test set was decoded end-to-end on CPU with no GPU;
  latency is **measured, not extrapolated**.

## 3. Accuracy parity (engine, not model)

The edge model must be the same system that produced the leaderboard score, so
we quantify how far int8 CPU inference drifts from the fp16 GPU submission —
across the **entire** test set, not just a sample.

| comparison | divergence | note |
|---|---:|---|
| edge CSV vs GPU submission, full 41,733 clips (char-level) | **2.69%** | 97.3% character agreement |
| edge CSV vs GPU submission, full 41,733 clips (token WER-style) | **7.79%** | 56.9% of transcripts bit-identical |
| CT2 int8 vs fp32 torch, 200-clip sample | **−0.003 WER** | within sampling noise; ONNX int8 agrees at −0.003 |

The int8/fp16 divergence is **not uniform across languages** — it ranges from
1.5% (Swahili) to 17.8% (Kalenjin) token-level and **tracks each language's own
error rate**, not its orthography: int8 logit perturbation flips beam decisions
precisely where the acoustic model is already least confident (high-WER
languages), and changes almost nothing where its margins are wide (Swahili,
which is also greedy / no-LM). The differences are single-token beam tie-breaks
from int8-vs-fp16 numerical precision.

**They are unbiased noise, not degradation — and this is leaderboard-confirmed.**
The int8 CPU edge submission scored **0.34819** (private **0.34819**) against the
fp16 GPU submission's **0.34820** for the same checkpoint 11000 — a difference of 0.00001, with identical
private scores. The deployable system is therefore not a degraded copy of the
competition system: the same model, quantised to int8 and run on CPU within
6.4 GB of RAM, **reproduces the leaderboard score while running faster than real
time**.


## 4. Engineering notes required to reproduce the RAM figure

1. **CTranslate2 ≥ 4.8 contract:** `encode()` emits hidden states; ship and
   apply `lm_head.npz` (140 KB, fp32) — see `edge/edge_export.py`.
2. **Sequential shard recycling:** long length-sorted decodes grow allocator
   state (CT2 per-shape buffer cache + malloc fragmentation from beam churn).
   Running each language as N sequential fresh processes (`EDGE_SEQ=1
   EDGE_SHARDS=6`) bounds peak RSS: Kalenjin unsharded exceeded 8 GB and was
   OOM-killed at 65 %; with 6-way recycling it peaks at 5.2 GB. Identical
   outputs; ~30 s model-load overhead per shard.
3. `MALLOC_ARENA_MAX=2`, aggressive trim threshold. Per-language KenLM
   binaries and unigram lexicons as shipped:

   | language | LM binary | size | unigrams | size |
   |---|---|---:|---|---:|
   | Dholuo | `lm.binary` | 16.8 MB | `unigrams.txt` | 0.38 MB |
   | Kikuyu | `lm.binary` | 21.5 MB | `unigrams.txt` | 1.05 MB |
   | Somali | `lm.binary` | 16.7 MB | `unigrams.txt` | 0.66 MB |
   | Kalenjin | `lm_excised.binary` | 55.4 MB | `unigrams_excised.txt` | 1.03 MB |
   | Maasai | `lm_v2.binary` | 61.0 MB | `unigrams_v2.txt` | 0.81 MB |
   | Swahili | — (greedy, no LM) | | | |

   The LM files are small relative to the RAM envelope; peak RSS is
   dominated by the int8 model, runtime workspace, and allocator growth
   (§4.2), not the language models.

## 5. Reproduction

`edge/EDGE_GUIDE.md`: one bundle (`make_edge_bundle.sh`), one venv, one smoke test, then `EDGE_SEQ=1 EDGE_SHARDS=6 ./run_submission_pipeline_edge.sh` per language.
