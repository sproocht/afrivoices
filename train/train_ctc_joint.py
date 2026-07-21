#!/usr/bin/env python
"""
train_ctc_joint.py — Joint Wav2Vec2-BERT CTC over all six AfriVoices languages,
on ONE shared union character head. The per-language KenLMs are applied at decode time.
Uses temperature sampling and macro-WER checkpoint selection.
Training draws from each language with probability proportional-to-hours.
Prereq: build the union vocab from individual per-language vocabs first:
    python 00_build_charset.py --union som/vocab.json swa/vocab.json \
        luo/vocab.json kln/vocab.json mas/vocab.json kik/vocab.json \
        --out union/vocab.json
The union processor is taken from --union-processor (built from Wav2Vec2BertProcessor).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np

# Filled in main(), consumed by compute_metrics (eval runs in dataset order).
EVAL_LANGS: list[str] = []
EVAL_INPUT_LENGTHS: list[int] = []   # eval-order input lengths, for trimming predictions
TOKENIZER = None
ADD_ADAPTER = True                   # set in main(); needed to size CTC output frames
ADAPTER_K, ADAPTER_S, ADAPTER_NL = 3, 2, 1   # adapter conv: kernel / stride / num_layers


# --------------------------------------------------------------------------- #
# Dependency-free WER / CER (identical to train_ctc_lang.py).
# --------------------------------------------------------------------------- #
def _levenshtein(ref: list, hyp: list) -> int:
    if len(ref) < len(hyp):
        ref, hyp = hyp, ref
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def _rate(refs: list[str], hyps: list[str], char: bool) -> float:
    dist = tot = 0
    for r, h in zip(refs, hyps):
        r_u = list(r) if char else r.split()
        h_u = list(h) if char else h.split()
        dist += _levenshtein(r_u, h_u)
        tot += len(r_u)
    return dist / tot if tot else 0.0


def _norm(s: str) -> str:
    return " ".join(s.split())


# --------------------------------------------------------------------------- #
# Adapter-aware CTC output length (mirrors _get_feat_extract_output_lengths).
# --------------------------------------------------------------------------- #
def out_frames(in_len: int, add_adapter: bool, kernel: int, stride: int,
               n_layers: int) -> int:
    L = in_len
    if add_adapter:
        pad = kernel // 2
        for _ in range(n_layers):
            L = (L + 2 * pad - kernel) // stride + 1
    return L


@dataclass
class DataCollatorCTCWithPadding:
    processor: object

    def __call__(self, features):
        input_feats = [{"input_features": np.asarray(f["input_features"],
                                                      dtype=np.float32)}
                       for f in features]
        label_feats = [{"input_ids": f["labels"]} for f in features]
        batch = self.processor.feature_extractor.pad(
            input_feats, padding=True, return_tensors="pt")
        labels_batch = self.processor.tokenizer.pad(
            label_feats, padding=True, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100)
        batch["labels"] = labels
        return batch


def compute_metrics(pred):
    """Per-language dev WER + their unweighted mean (the leaderboard objective)."""
    pred_ids = pred.predictions
    label_ids = np.asarray(pred.label_ids)
    label_ids = np.where(label_ids == -100, TOKENIZER.pad_token_id, label_ids)

    # No length-trimming (DDP-unsafe — see train_ctc_lang.py). Pooled WER below is
    # order-independent and valid for selection; the per-language slices are NOT
    # reliable under multi-GPU eval (gather reorders predictions vs EVAL_LANGS), so
    # treat them as indicative only and use eval_kenlm (single-process) for the true
    # per-language / macro numbers.
    hyp = [_norm(s) for s in TOKENIZER.batch_decode(pred_ids, group_tokens=True)]
    ref = [_norm(s) for s in TOKENIZER.batch_decode(label_ids, group_tokens=False)]

    n = len(ref)
    metrics = {"wer": _rate(ref, hyp, char=False),   # pooled (micro), for reference
               "cer": _rate(ref, hyp, char=True)}
    langs = EVAL_LANGS[:n]
    per = {}
    if len(langs) == n:
        for L in sorted(set(langs)):
            idx = [i for i, l in enumerate(langs) if l == L]
            per[L] = _rate([ref[i] for i in idx], [hyp[i] for i in idx], char=False)
            metrics[f"wer_{L}"] = per[L]
        # macro-WER = unweighted mean across languages == the leaderboard metric
        metrics["macro_wer"] = sum(per.values()) / len(per)
    else:
        metrics["macro_wer"] = metrics["wer"]  # fallback if tags misaligned
    return metrics


# --------------------------------------------------------------------------- #
# Label remap: per-language vocab id -> union vocab id, by character.
# --------------------------------------------------------------------------- #
def build_id_remap(src_tok, union_tok) -> dict:
    src = src_tok.get_vocab()          # token -> src id
    uni = union_tok.get_vocab()        # token -> union id
    unk = union_tok.unk_token_id
    remap = {}
    missing = set()
    for tok, sid in src.items():
        if tok in uni:
            remap[sid] = uni[tok]
        else:
            remap[sid] = unk
            missing.add(tok)
    if missing:
        # Should never happen if the union was built from these vocabs.
        print(f"  WARNING: {sorted(missing)} not in union vocab -> <unk>")
    return remap


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--langs", nargs="+", required=True,
                    help="lang:features_dir pairs, e.g. "
                         "som:/.../Somali/combined/w2vbert/features "
                         "kik:/.../Kikuyu/w2vbert/features ... Each dir must hold "
                         "train/, val/ and processor/ from 01_extract_features.py.")
    ap.add_argument("--union-processor", default=None,
                    help="Dir with a saved Wav2Vec2BertProcessor on the UNION "
                         "vocab. If omitted, rebuilt from --union-vocab + --model.")
    ap.add_argument("--union-vocab", default=None,
                    help="union/vocab.json (used if --union-processor is absent).")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default="facebook/w2v-bert-2.0")
    # sampling
    ap.add_argument("--alpha", type=float, default=0.3,
                    help="Temperature for language sampling: p_l ∝ n_l**alpha. "
                         "0.3–0.5 upsamples small languages (macro-WER objective).")
    ap.add_argument("--interleave-seed", type=int, default=42)
    # optimisation (same recipe as train_ctc_lang.py)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=float, default=12.0)
    ap.add_argument("--per-device-batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--eval-batch", type=int, default=8)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--scheduler", default="cosine",
                    choices=["linear", "cosine", "constant_with_warmup"])
    # model knobs
    ap.add_argument("--add-adapter", action="store_true", default=True)
    ap.add_argument("--no-adapter", dest="add_adapter", action="store_false")
    ap.add_argument("--mask-time-prob", type=float, default=0.05,
                    help="Light SpecAugment-style masking; helps the small langs.")
    ap.add_argument("--gradient-checkpointing", action="store_true")
    # infra
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--save-total-limit", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--wandb-project", default=None)
    ap.add_argument("--run-name", default="w2vbert_ctc_joint")
    ap.add_argument("--resume-from-checkpoint", default=None,
                    help="Resume training from a checkpoint dir (restores weights, "
                         "optimizer, LR schedule and RNG/dataloader state). Pass a "
                         "checkpoint-XXXX path, or 'latest'/'true' to auto-pick the "
                         "newest checkpoint in --out-dir. Safe across the "
                         "compute_metrics trimming patch (weights/optimizer unchanged).")
    ap.add_argument("--ignore-data-skip", action="store_true",
                    help="On resume, don't fast-forward the dataloader to the exact "
                         "step — start the resumed epoch fresh. Skips a slow ~30k-step "
                         "replay; the epoch counter is still restored, so for a long "
                         "run the re-seen data is negligible.")
    args = ap.parse_args()

    import os
    from pathlib import Path

    from datasets import concatenate_datasets, interleave_datasets, load_from_disk
    from transformers import (SeamlessM4TFeatureExtractor, Trainer,
                              TrainingArguments, Wav2Vec2BertForCTC,
                              Wav2Vec2BertProcessor, Wav2Vec2CTCTokenizer)

    global TOKENIZER, EVAL_LANGS, EVAL_INPUT_LENGTHS, ADD_ADAPTER

    # --- union processor ---------------------------------------------------
    if args.union_processor:
        processor = Wav2Vec2BertProcessor.from_pretrained(args.union_processor)
    elif args.union_vocab:
        fe = SeamlessM4TFeatureExtractor.from_pretrained(args.model)
        tok = Wav2Vec2CTCTokenizer(args.union_vocab, unk_token="<unk>",
                                   pad_token="<pad>", word_delimiter_token="|")
        processor = Wav2Vec2BertProcessor(feature_extractor=fe, tokenizer=tok)
    else:
        raise SystemExit("pass --union-processor DIR or --union-vocab vocab.json")
    TOKENIZER = processor.tokenizer
    union_vocab_size = len(TOKENIZER)
    pad_id = TOKENIZER.pad_token_id
    print(f"union vocab {union_vocab_size} | pad/blank id {pad_id}")

    # --- adapter-aware CTC feasibility filter knobs ------------------------
    ADD_ADAPTER = args.add_adapter   # module global; compute_metrics reuses it

    def feasible(in_len, lab_len):
        return out_frames(int(in_len), ADD_ADAPTER, ADAPTER_K, ADAPTER_S,
                          ADAPTER_NL) >= int(lab_len)

    # --- load + remap each language ---------------------------------------
    def relabel(ds, remap, lang):
        return ds.map(
            lambda ex: {"labels": [remap[int(i)] for i in ex["labels"]],
                        "language": lang},
            desc=f"remap+tag {lang}", num_proc=args.num_workers)

    train_sets, val_sets, counts = [], [], {}
    for spec in args.langs:
        if ":" not in spec:
            raise SystemExit(f"--langs entry must be lang:dir (got {spec!r})")
        lang, fdir = spec.split(":", 1)
        fdir = Path(fdir)
        src_proc = Wav2Vec2BertProcessor.from_pretrained(fdir / "processor")
        remap = build_id_remap(src_proc.tokenizer, TOKENIZER)

        tr = load_from_disk(str(fdir / "train"))
        va = load_from_disk(str(fdir / "val"))
        # CTC feasibility (adapter-aware) on the stored lengths.
        n0 = len(tr)
        tr = tr.filter(feasible, input_columns=["input_length", "label_length"],
                       num_proc=args.num_workers)
        va = va.filter(feasible, input_columns=["input_length", "label_length"],
                       num_proc=args.num_workers)
        if len(tr) != n0:
            print(f"  [{lang}] dropped {n0 - len(tr)} train rows violating "
                  f"output>=label (add_adapter={args.add_adapter})")
        tr = relabel(tr, remap, lang)
        va = relabel(va, remap, lang)
        train_sets.append(tr)
        val_sets.append(va)
        counts[lang] = len(tr)
        print(f"  [{lang}] train {len(tr):,} | val {len(va):,}")

    # --- temperature sampling probabilities --------------------------------
    langs_order = [spec.split(":", 1)[0] for spec in args.langs]
    n = np.array([counts[l] for l in langs_order], dtype=np.float64)
    w = n ** args.alpha
    probs = (w / w.sum()).tolist()
    print("\nlanguage sampling (alpha={:.2f}):".format(args.alpha))
    for l, cnt, p in zip(langs_order, n.astype(int), probs):
        print(f"  {l}: {cnt:>7,} utts -> p={p:.3f}")

    # interleave_datasets with all_exhausted cycles the small languages until the
    # largest is exhausted -> temperature upsampling, as a normal map-style set.
    train_ds = interleave_datasets(
        train_sets, probabilities=probs, seed=args.interleave_seed,
        stopping_strategy="all_exhausted")
    eval_ds = concatenate_datasets(val_sets)
    EVAL_LANGS = list(eval_ds["language"])
    EVAL_INPUT_LENGTHS = list(eval_ds["input_length"])   # for prediction trimming
    print(f"\njoint train {len(train_ds):,} (interleaved) | "
          f"joint val {len(eval_ds):,}")

    # --- model -------------------------------------------------------------
    model = Wav2Vec2BertForCTC.from_pretrained(
        args.model,
        vocab_size=union_vocab_size,
        pad_token_id=pad_id,
        ctc_loss_reduction="mean",
        ctc_zero_infinity=True,
        add_adapter=args.add_adapter,
        layerdrop=0.0,
        mask_time_prob=args.mask_time_prob,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        feat_proj_dropout=0.0,
    )

    collator = DataCollatorCTCWithPadding(processor=processor)

    report_to = "none"
    if args.wandb_project:
        os.environ.setdefault("WANDB_PROJECT", args.wandb_project)
        report_to = "wandb"

    targs = TrainingArguments(
        output_dir=args.out_dir,
        per_device_train_batch_size=args.per_device_batch,
        per_device_eval_batch_size=args.eval_batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        lr_scheduler_type=args.scheduler,
        bf16=True,
        gradient_checkpointing=args.gradient_checkpointing,
        # use_reentrant=False is required for gradient checkpointing under DDP here
        # (the reentrant default hides params from DDP's gradient bookkeeping).
        gradient_checkpointing_kwargs=({"use_reentrant": False}
                                       if args.gradient_checkpointing else None),
        train_sampling_strategy="group_by_length",  # group_by_length=True,
        length_column_name="input_length",
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        load_best_model_at_end=True,
        # Select on POOLED wer: it's order-independent under multi-GPU eval, whereas
        # macro_wer depends on the per-language slices that DDP gather scrambles.
        # (Pooled is clip-weighted, so favours the high-count languages slightly —
        # do the FINAL macro-best pick post-hoc with eval_kenlm across saved
        # checkpoints; raise --save-total-limit so enough survive.)
        metric_for_best_model="wer",
        greater_is_better=False,
        save_total_limit=args.save_total_limit,
        dataloader_num_workers=args.num_workers,
        optim="adamw_torch_fused",
        # With gradient checkpointing under DDP, some params aren't seen as used in
        # the backward graph traversal, so DDP needs find_unused_parameters=True.
        # (Off otherwise — it adds a small per-step overhead.)
        ddp_find_unused_parameters=bool(args.gradient_checkpointing),
        ignore_data_skip=args.ignore_data_skip,
        seed=args.seed,
        run_name=args.run_name,
        report_to=report_to,
        remove_unused_columns=False,
    )

    def preprocess_logits_for_metrics(logits, labels):
        return logits.argmax(dim=-1)

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
        compute_metrics=compute_metrics,
        preprocess_logits_for_metrics=preprocess_logits_for_metrics,
        processing_class=processor,
    )

    resume = args.resume_from_checkpoint
    if isinstance(resume, str) and resume.lower() in ("latest", "true", "auto", "1"):
        resume = True   # let the Trainer pick the newest checkpoint in --out-dir
    if resume:
        print(f"resuming from checkpoint: {resume}")
    trainer.train(resume_from_checkpoint=resume)
    trainer.save_model(args.out_dir)
    processor.save_pretrained(args.out_dir)

    final = trainer.evaluate()
    print("\n=== final eval (best checkpoint) ===")
    for kk in sorted(final):
        if kk.startswith("eval_") and ("wer" in kk or "cer" in kk):
            print(f"  {kk}: {final[kk]:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
