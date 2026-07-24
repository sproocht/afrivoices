# Technical Report — AfriVoices East Africa ASR (2nd place, 0.34819)

*Companion documents: [`DATA_CARD.md`](DATA_CARD.md) (data provenance &
licenses), [`HARDWARE_VALIDATION_REPORT.md`](HARDWARE_VALIDATION_REPORT.md)
(edge compliance & measurements), [`TRANSPARENCY_NOTE.md`](TRANSPARENCY_NOTE.md)
(LM-corpus exclusions & disclosures). This report covers the method; those
cover compliance, and are referenced rather than duplicated here.*

**Final score: 0.34819 macro-WER (2nd place; winner 0.34778)**

## 1. System summary

A single joint CTC model covers all six languages: **facebook/w2v-bert-2.0**
(580M, conformer) fine-tuned with a character CTC head over a **union
character set (34 tokens)** spanning Somali, Swahili, Dholuo, Kalenjin,
Kikuyu (with ĩ/ũ preserved) and Maasai. Inference uses **pyctcdecode beam
search with per-language 5-gram KenLM** models (Swahili: greedy, no LM), a
**28s window / 4s overlap** long-form path with overlap-aware stitching, and
per-language decode parameters selected by test-composition-weighted sweeps.
The submitted model is a **low-learning-rate continued fine-tune (1 epoch,
lr 5e-6) of our best checkpoint-averaged joint model on an external-data-
extended mix**, single checkpoint 11000; the earlier checkpoint 9000 scored 0.34866).

## 2. Data

**Base:** the competition ANV corpora, with transcript quality handled
empirically. For Somali we measured (rather than assumed) label noise in the
Mogadishu spontaneous subset using a **two-instrument agreement gate**:
MMS_FA forced-alignment score plus an independent model-CER judge; the
C-strict filtered pool (79,237 utterances) replaced the raw subset.

**External audio (rules-cleared: public, free, reasonably available; all
licences cited in the release):**

| pool | sources | post-gate |
|---|---|---|
| Dholuo +108.1 h | Common Voice 26.0 (CC0), OpenBible (capped 6 h/voice), Thiomi-5k (CC-BY), WaxalNLP (CC-BY-SA) | 73,612 clips |
| Kikuyu +26.0 h | OpenBible (2 narrators, ECAPA-verified, 6 h each), Thiomi-5k, WaxalNLP | 12,052 clips |

Every source went through the same pipeline: transcode to 16 kHz FLAC →
text screening (digits dropped; **dev-overlap transcripts excised** for dev
honesty) → the agreement gate at **per-source fresh percentiles** with
ten-clip ear audits → per-speaker caps (6 h) → cross-source dedupe
(cross-origin or same-speaker duration-close matches only) → duration
ceiling (30s). Speaker metadata was never trusted blind: ECAPA-TDNN
clustering exposed OpenBible-Dholuo's "SPEAKER_00" as one narrator and
confirmed Kikuyu's two; one WaxalNLP Kikuyu voice (KIKF1) was dropped
wholesale after an 85% gate-failure rate revealed a defective export.

**LM text:** per-language corpora from training transcripts; Kalenjin adds
the Mbogho corpus (dev-overlap excised from the shipped LM; the overlap was
discovered, measured — a 17.9-point recitation effect on the overlap slice —
and disclosed); Maasai adds the MADLAD-400 clean split.

## 3. Training

Recipe:

| hyperparameter | main joint runs | continued fine-tune (CPT) |
|---|---|---|
| init | facebook/w2v-bert-2.0 | best averaged joint checkpoint |
| objective | character CTC, 34-token union vocab | same |
| effective batch | 64 (16×1×4 or 8×1×8) | 64 |
| peak LR / schedule | 5e-5, cosine, warmup 0.1 | **5e-6 constant**, warmup 0.02 |
| epochs | 12 | 1 (12,524 steps) |
| precision / memory | bf16, gradient checkpointing | same |
| SpecAugment | time-mask 0.05 | same |
| language sampling | temperature, p ∝ n^0.3, interleave all-exhausted | same |
| clip length | ≤ 30 s (train); long test audio windowed at decode | same |
| hardware / wall | 4×A100 (77h); 4×H100 (37h)| 4×H100 (3h) |

Model lineage (leaderboard-verified points only):

| model | description | macro-WER |
|---|---|---|
| joint v1, averaged (3 ckpt) | base data, 12 epochs | 0.34996–0.34985 (with swept decode) |
| joint v2 (full retrain, +ext) | luo −0.61 but som +0.65 → net worse | not submitted |
| CPT ckpt-9000 | 1-epoch lr 5e-6 from v1-averaged on ext mix | 0.34866 |
| **CPT 11000** | **submitted** | **0.34819** |

Sequence of models:
1. **Joint v1** on base data; **3-checkpoint uniform averaging** reliably
   beat single checkpoints and became standard.
2. **Joint v2 (+external pools)**: Dholuo improved strongly (−0.6 pts
   weighted) but Somali regressed (+0.65) — the full retrain traded
   languages rather than stacking gains.
3. **Final model:** 1-epoch continued fine-tune of the v1 averaged
   checkpoint on the extended mix at 10× lower LR. This imported a fraction
   of the Dholuo/Kikuyu gains (−0.16/−0.31 greedy) and improved Swahili
   (−0.09) while nearly preserving Somali — checkpoint selected from the
   drift curve by per-language offline evaluation.

## 4. Decoding

- Test composition was measured from the test parquet headers (e.g. Somali
  18/82% scripted/unscripted by duration; Dholuo/Kikuyu 33/67). All decode
  parameters were selected by **test-weighted composites** over per-register
  dev sweeps — dev composition differs wildly from test (Dholuo dev is ~85%
  scripted by word mass) and pooled-dev optima mis-set α.
- Shipped decode configuration (frozen in `configs/submission_settings.conf`):

  | lang | LM | α | β |
  |---|---|---:|---:|
  | luo | 5-gram, transcripts | per-type: scripted 0.5 / unscripted 0.1 | 0.0 |
  | kik | 5-gram, transcripts | 0.5 | 0.0 |
  | som | 5-gram, transcripts (C-strict) | 0.5 | 0.0 |
  | kln | 5-gram, transcripts + Mbogho (dev-excised) | 0.5 | 0.0 |
  | mas | 5-gram, transcripts + MADLAD clean | 0.25 | 0.0 |
  | swa | none (greedy) | — | — |

  β=0.0 won eleven consecutive sweeps across the family; word-insertion
  bonuses never shipped.
- Long-form: 28s windows, 4s overlap, word-level overlap reconciliation;
  empty predictions filled with a per-language n-gram prior (grader rejects
  empty cells).
- Engineering: cached-logits sweeps; fork-pool parallel beam
  (`decode_batch`) cut worst-case per-language decode from 106 to ~25 min.

## 5. What worked

- **Measuring label noise instead of assuming it** — the agreement gate, and
  reading raw-WER movements through a reference-noise "tax".
- **External data with a uniform QC pipeline** — datasheet → gate → cap →
  dedupe → ledger; every exclusion logged with a reason.
- **Test-weighted sweeps** and empirical test-composition measurement.
- **Checkpoint averaging (within-run)** and **low-LR continued fine-tuning**
  as a way to import new-data gains without a full retrain's trade-offs —
  the single largest end-game gain (0.34985 → 0.34866 → 0.34819 with the final checkpoint submitted).
- Leaderboard probes as designed experiments: one variable per probe.

## 6. What did not work

- **Full retrain with external data**: language trade, net negative.
- **Cross-run weight averaging (soups)**: interpolated models were worse
  than both parents (basin mismatch), despite shared initialisation.
- **2-gram LMs** (validating a prior competition's winning recipe): lost or
  tied everywhere; order-5's advantage lives almost entirely in the scripted
  register.
- **Per-type decoding beyond Dholuo**: sub-millipoint dev gains did not
  survive dev→test reference differences.
- Wave-two pseudo-labelling for Somali: gains too small to route.

## 7. Improvements with more time

Unused gated audio (Mbogho Dholuo ~90 h field recordings — the spontaneous-
register counterweight our read-speech pools lacked; Kencorpus Dholuo;
DhoNam 51 h pending transcripts); a long-form-native α/β re-sweep for
Somali (80 s test clips vs short-clip dev); per-language LoRA adapters over
the shared encoder; reference-normalisation-aware training for
high-spelling-variance languages (Kalenjin).

**Post-deadline measurement: whole-clip decoding (−0.0089 macro-WER).**
After the deadline, a single-variable late submission re-decoded the test set
with the submitted checkpoint and the frozen decode configuration, changing
only the windowing: `CHUNK_SEC` raised above the longest test clip (150 s vs
28 s), overlap removed, batch sample-budget raised to fit single-window clips
(1.8 M samples). Every clip — up to 101.2 s — was encoded in one pass and
decoded with one continuous KenLM beam. Result: **0.33930 macro-WER** vs the
official 0.34819 (public = private), a **−0.0089** improvement from decoding
alone. Two findings follow. (1) The gain isolates the *decode-side* cost of
windowing — per-window LM-state resets, overlap-region stitch errors, and the
4 s overlap tax — since the model itself is unchanged; notably it exceeds the
winners' −0.87-point whole-clip gain even though their model was
length-curriculum-trained to 60 s and ours saw only ≤30 s clips. (2) The
W2v-BERT Conformer's relative-position attention extrapolates to **3.4× its
training length with no observed tail degeneration** — whole-clip decoding at
101 s is safe for this architecture without any long-form fine-tuning. The
official competition result (2nd, 0.34819) predates this measurement; it is
reported here as a post-mortem, not a leaderboard claim. A residual question
remains open: the α/β table was swept under windowed decoding, so the
continuous-context optimum may differ — the frozen table is likely not the
floor of the whole-clip configuration.

**Comparison with the winning solution** (0.34778, Meta omniASR-CTC-1B v2,
971M): the margin was 0.00041 macro-WER at 60 % of the parameter count,
suggesting encoder capacity was the binding difference; the same pipeline on
the larger encoder is the natural next experiment. The winners also decoded
long clips whole (> 38 s, no windowing) where this solution windowed at
28 s / 4 s — an unrun A/B, likely interacting with train-time clip-length
exposure (this solution trained on ≤ 30 s only).

## 8. Reproducibility

Single 580M model for all six languages. Edge: CTranslate2 int8 — sample
benchmark RTF 0.412 / ΔWER −0.003 vs fp32 (4 threads); full-test per-language
RTF 0.51–0.64, worst-case peak RSS 6.2 GB incl. KenLM; Galaxy S21 measured
RTF 1.31 — details and methodology in `HARDWARE_VALIDATION_REPORT.md`. Released repo contains the frozen
submission config (LM table, decode parameters), all data-preparation
scripts (gating, capping, dedupe, speaker clustering), the exclusion
ledgers, and per-source licences/citations.
