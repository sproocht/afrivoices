# AfriVoices East Africa ASR — 2nd Place Solution

Single 580M **W2v-BERT 2.0 + CTC** model for six East African languages —
Swahili, Kikuyu, Dholuo, Kalenjin, Maasai, Somali — decoded with per-language
5-gram KenLM shallow fusion, deployed to CPU/edge as **CTranslate2 int8**.

**Final result: 0.34819 macro-WER (2nd of 26 teams), AfriVoices East
Africa ASR Hackathon (Kaggle · Digital Umuganda & Maseno CAAI).** Submitted
model: Checkpoint 11000 of a 1-epoch low-LR continued fine-tune of a previously averaged checkpoint, on an external-data-extended mix.

| | |
|---|---|
| **Model** | [leophill/w2v-bert-2.0-afrivoices-ea-6l-asr](https://huggingface.co/leophill/w2v-bert-2.0-afrivoices-ea-6l-asr) |
| **Edge (CT2 int8 + ONNX)** | [leophill/w2v-bert-2.0-afrivoices-ea-6l-asr-int8-edge](https://huggingface.co/leophill/w2v-bert-2.0-afrivoices-ea-6l-asr-int8-edge) |
| **Technical report** | [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md) |
| **Hardware validation** | [`HARDWARE_VALIDATION_REPORT.md`](HARDWARE_VALIDATION_REPORT.md) |
| **Data card** | [`DATA_CARD.md`](DATA_CARD.md) |
| **Transparency note** | [`TRANSPARENCY_NOTE.md`](TRANSPARENCY_NOTE.md) |

## Edge compliance

| Requirement | Limit | Measured | Status |
|---|---|---|---|
| Parameters | < 1 B | **0.58 B** | ✅ |
| Peak RAM | ≤ 8 GB | **6.2 GB** worst-case (Somali, int8 + KenLM, sequential shard recycling) | ✅ |
| Compute | CPU only | CPU only (CTranslate2 int8, 4 threads) | ✅ |
| Latency (RTF) | ≤ 2.0 | **0.51–0.64** per measured language (4-core x86; S21 measured 1.31 on Somali) | ✅ |

## Repository layout

```
├── TECHNICAL_REPORT.md              training approach, what worked / didn't
├── HARDWARE_VALIDATION_REPORT.md    edge methodology + measured latency/memory tables
├── DATA_CARD.md                     organisers' data card + external-data addendum
├── TRANSPARENCY_NOTE.md             LM-corpus provenance, dev-overlap excision, exclusions
├── requirements.txt                 GPU/training environment (edge deps listed separately in edge/)
│
├── data                             data preparation: raw sources → gated, capped, deduped training pool
│   ├── 00_build_charset.py          build the frozen 34-token union vocab from transcripts (inspect-don't-assume)
│   ├── 01_extract_features.py       audio → w2v-bert features + char labels against the frozen union vocab
│   ├── afri_text.py                 per-language text normalisation (shared by charset, features, decode, eval)
│   ├── assemble_external_pool.py    duration ceiling, per-speaker caps, cross-source dedupe, exclusion ledgers
│   ├── audio_qc.py                  audio integrity/format checks (resample to 16 kHz, mono, decodability)
│   ├── cluster_speakers.py          ECAPA-TDNN speaker clustering — verifies metadata, enforces per-speaker caps
│   ├── convention_gap.py            orthographic-variance analysis (spelling-convention WER ceiling per language)
│   └── score_mog_agreement.py       two-instrument quality gate: MMS_FA forced-alignment + model-CER judge
│
├── edge                             CPU / int8 deployment and the hardware-validation toolchain
│   ├── edge_bench.py                3-engine benchmark (torch fp32 / CT2 int8 / ONNX int8) on an identical decode path
│   ├── edge_export.py               convert the checkpoint to CT2 int8 (+ ONNX int8), with fp32 parity check
│   ├── edge_latency_report.py       assemble the per-language hardware-validation table from latency logs
│   └── edge_bundle_16072026.tar.gz  edge bundle containing CT2 int8 version of the model, processor files and EDGE_GUIDE.md
│
├── eval                             offline evaluation, decode-parameter selection, submission assembly
│   ├── afri_text.py                 (same normaliser as data/ — kept alongside for standalone eval use)
│   ├── dump_hyps.py                 per-utterance ref/hyp/WER/CER dump (pooled + macro), canonical decode path
│   ├── eval_kenlm.py                cached-logits α/β sweeps, per-register + test-weighted parameter selection
│   ├── eval_kenlm_luo.py            Dholuo per-type variant (scripted/unscripted split, composite selection)
│   ├── eval_longclip.py             long-form (>30 s) degradation measurement, windowing + stitch
│   ├── eval_slices.py               sliced WER/CER by type/dialect/domain, incl. synthetic long-form
│   ├── longform_decode.py           canonical decode core: pyctcdecode+KenLM, window, overlap-aware stitch
│   ├── qc_wer_analysis.py           error-bucket profiling (merge/split/edit/OOV/deletion/insertion)
│   └── submissions                  frozen per-language submission CSVs + the merged submission
│
├── ledgers                          machine-readable exclusion ledgers (one subtree per language w/ external data)
│   ├── Dholuo                       per-stage drop logs + _reconciliation.txt (raw N → kept N accounts exactly)
│   ├── Kalenjin                     "
│   └── Kikuyu                       "
│
├── logs                            reproducibility artefacts: SLURM stdout/stderr for the shipped training runs
│   ├── Launch_w2v2-Bert_CTC_Finetuning_Part_1_4801063.err
│   ├── Launch_w2v2-Bert_CTC_Finetuning_Part_1_4801063.out
│   ├── Launch_w2v2-Bert_CTC_Finetuning_Part_2_4809018.err
│   └── Launch_w2v2-Bert_CTC_Finetuning_Part_2_4809018.out
│
└── train                            model training
    ├── build_kenlm.py               per-language 5-gram KenLM build (corpus assembly, lmplz, unigram list)
    ├── sample_training_job_launcher_script.sh   reference SLURM launcher (accelerate multi-GPU/​multi-node)
    ├── train_ctc_cft_joint.py       low-LR continued fine-tune (1 epoch) — imports external-data gains
    ├── train_ctc_joint.py           joint 6-language CTC fine-tuning (the primary training script)
    └── train_ctc_lang.py            single-language CTC fine-tuning (per-language experiments / ablations)
```

## Reproduce the submission (3 steps)

```bash
# 1. features (frozen union vocab; per-language manifests as in DATA_CARD.md)
python scripts/01_extract_features.py --lang <code> ...

# 2. train: 12-epoch joint run, then 1-epoch CPT at lr 5e-6 from the averaged
# Sample run parameters on a 4xA100 GPU node:

export BASE=<base directory>
accelerate launch --mixed_precision="bf16" train_ctc_joint.py \
  --langs \
    som:$BASE/Somali/w2vbert/features_cstrict \
    swa:$BASE/Swahili/w2vbert/features \
    luo:$BASE/Dholuo/w2vbert/features \
    kln:$BASE/Kalenjin/w2vbert/features \
    kik:$BASE/Kikuyu/w2vbert/features \
    mas:$BASE/Maasai/w2vbert/features \
  --union-vocab $BASE/_union/charset/vocab.json \
  --out-dir $BASE/_joint/w2vbert/joint_ctc_run_mlx_2 \
  --alpha 0.3 --lr 5e-5 --epochs 12 --per-device-batch 8 --grad-accum 2 \
  --mask-time-prob 0.05 \
  --gradient-checkpointing \
  --save-total-limit 12 \
  --num-workers 12 \
  --resume-from-checkpoint latest \
  --wandb-project AfriVoices_joint_w2vbert --run-name joint_ctc_run_mlx_2


# 3. decode the test set with the frozen config and merge (here for luo language). These may be run in parallel on GPUs.
./eval/submissions/run_submission_pipeline_luo.sh          # sources configs/submission_settings.conf

# 4. decode the test set with the frozen config and merge on the edge device. This is a serial run.
./eval/submissions/run_submission_pipeline_edge.sh          # sources configs/submission_settings.conf
```

Edge reproduction: `edge/EDGE_GUIDE.md` (bundle → 8 GB CPU server → identical CSV up to int8 beam tie-breaks; parity figure in the hardware report).

## Key ingredients (details in the report)

- **External audio for Dholuo (+108 h) and Kikuyu (+26 h)** — Common Voice 26.0 (CC0), OpenBible, Thiomi-5k (CC-BY), WaxalNLP (CC-BY-SA) — through a uniform pipeline: two-instrument agreement gate (forced alignment + model CER, fresh per-source thresholds, ear audits), ECAPA speaker verification, 6 h/speaker caps, cross-origin dedupe, full exclusion ledgers.
- **Low-LR continued fine-tuning** to import new-data gains without a full retrain's language trade-offs (the retrain lost on net; the CPT won).
- **Test-composition-weighted decode selection**: per-register dev sweeps re-weighted to the measured test duration mix; per-type decode for Dholuo.
- **Checkpoint averaging** (uniform, within-run) at every stage.

## License & citation

Base model - **W2v-BERT 2.0** : MIT
Code: Apache-2.0. Model weights: CC-BY-4.0. 
Dataset: AfriVoices-KE (CC-BY-4.0) — cite Wanzare et al., 2026 (arXiv:2604.08448);
full attribution in `DATA_CARD.md`.
