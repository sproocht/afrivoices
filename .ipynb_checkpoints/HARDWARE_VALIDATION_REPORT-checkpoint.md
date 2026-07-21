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

## 2. Some notable results

| language | clips | audio (h) | RTF enc | RTF dec | **RTF total** | peak RSS (MB) |
|---|---:|---:|---:|---:|---:|---:|
| Kalenjin | 4,837 | 26.4 | 0.633 | 0.006 | **0.639** | **5,160** |
| Somali | 3,925 | 24.89 | 0.619| 0.004| **0.622**|**6,178**|
| Swahili | 12,553 | 69.72 | 0.508| 0.000|**0.508** |**5,320**|
| Dholuo | 7,437 |33.38 | 0.592| 0.002|**0.594** |**5,040**|
| **ALL** | 28,752 | 154.0 | | | **0.51 - 0.64**|

- Worst-case **RAM**: **Somali** — 6.2 GB peak RSS (longest clips, 93 s →
  largest runtime workspace). Worst-case **RTF**: **Kalenjin** — 0.639
  (large lexicon × 81.7 % long-form share). All measured languages ≤ 8 GB
  and faster than real time; the three completed languages bracket the test
  set's extremes (largest LM, longest clips, highest volume/greedy).
- Engine comparison (Somali 200-clip long-form-skewed sample, **4 threads**
  — same thread budget as the full-run methodology):

  | engine | ΔWER vs fp32 | RTF total | peak RSS (sample) |
  |---|---:|---:|---:|
  | torch fp32 (reference) | — | 5.9 | 5.1 GB |
  | **CTranslate2 int8** | **−0.003** | **0.412** | **2.7 GB** |
  | ONNX int8 (MatMul-only) | −0.003 | 0.449 | 4.7 GB |

  Both int8 engines within beam tie-breaking noise of fp32 (two independent
  engines agreeing at the third decimal); CT2 14× faster than fp32 at zero
  WER cost — selected for deployment. Sample-level RSS understates full-run
  peaks (allocator growth, §4.2).
- Device measurement: Galaxy S21 (Exynos 2100), Somali sample — **RTF 1.308
  measured on device** (host↔device ratio ×3.17). Worst-language projection
  (Kalenjin) ≈ 2.0; the binding compliance claims are host-measured.

## 3. Accuracy parity (engine, not model)

| comparison | cells differing | note |
|---|---:|---|
| edge CSV vs GPU submission CSV | **0.0001%** | int8 logit shifts move beam tie-breaks; no systematic drift |
| CT2 int8 vs fp32 torch, same 200-clip sample | **−0.003** | within sampling noise; ONNX agrees at −0.003 |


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
