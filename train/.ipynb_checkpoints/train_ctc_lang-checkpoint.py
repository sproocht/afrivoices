#!/usr/bin/env python
"""
train_ctc_lang.py — Fine-tune Wav2Vec2-BERT (facebook/w2v-bert-2.0) with a CTC head
on the combined Somali corpus.

Consumes the sharded features written by 01_extract_features.py and the processor
saved alongside them.

Build order: 00_build_charset.py -> 01_extract_features.py -> train_ctc_lang.py
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np

# Captured (in dataset order) for per-slice eval; filled in main().
EVAL_DIALECTS: list[str] = []
EVAL_TYPES: list[str] = []
EVAL_INPUT_LENGTHS: list[int] = []   # eval-order input lengths, for trimming predictions
TOKENIZER = None  # set in main() for compute_metrics
ADD_ADAPTER = True                   # set in main(); needed to size CTC output frames
ADAPTER_K, ADAPTER_S, ADAPTER_NL = 3, 2, 1   # adapter conv: kernel / stride / num_layers


# ---------------------------------------------------------------------------
# Edit-distance based WER/CER (no external metric dependency).
# ---------------------------------------------------------------------------
def _levenshtein(ref: list, hyp: list) -> int:
    if len(ref) < len(hyp):
        ref, hyp = hyp, ref
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (r != h)))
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


# ---------------------------------------------------------------------------
# Adapter-aware CTC output-length (mirrors _get_feat_extract_output_lengths).
# ---------------------------------------------------------------------------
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
    """pred.predictions are already argmax ids (see preprocess_logits_for_metrics)."""
    pred_ids = pred.predictions
    label_ids = np.asarray(pred.label_ids)
    label_ids = np.where(label_ids == -100, TOKENIZER.pad_token_id, label_ids)

    # CTC collapse on predictions (group_tokens=True); literal on labels.
    hyp = [_norm(s) for s in TOKENIZER.batch_decode(pred_ids, group_tokens=True)]
    ref = [_norm(s) for s in TOKENIZER.batch_decode(label_ids, group_tokens=False)]

    metrics = {"wer": _rate(ref, hyp, char=False),
               "cer": _rate(ref, hyp, char=True)}

    # Per-slice (dialect / type) — only if eval order/length align.
    n = len(ref)
    if len(EVAL_DIALECTS) >= n:
        for key, tags in (("dialect", EVAL_DIALECTS[:n]), ("type", EVAL_TYPES[:n])):
            for val in sorted(set(tags)):
                idx = [i for i, t in enumerate(tags) if t == val]
                if not idx:
                    continue
                metrics[f"wer_{key}_{val}"] = _rate(
                    [ref[i] for i in idx], [hyp[i] for i in idx], char=False)
    return metrics


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features-dir", required=True,
                    help="Output of 01_extract_features.py (has train/, val/, processor/).")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default="facebook/w2v-bert-2.0")
    # Optimisation.
    ap.add_argument("--lr", type=float, default=5e-5, help="CTC heads train fast; 5e-5..1e-4.")
    ap.add_argument("--epochs", type=float, default=10.0)
    ap.add_argument("--per-device-batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--eval-batch", type=int, default=8)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--scheduler", default="cosine",
                    choices=["linear", "cosine", "constant_with_warmup"])
    # Model knobs.
    ap.add_argument("--add-adapter", action="store_true", default=True,
                    help="On by default (proven recipe, better RTF). Halves output "
                         "frames — turn OFF for very long clips.")
    ap.add_argument("--no-adapter", dest="add_adapter", action="store_false")
    ap.add_argument("--mask-time-prob", type=float, default=0.0,
                    help="In-model SpecAugment-style masking. 0.0 = HF blog recipe; "
                         "try 0.05 for light regularisation on 212h.")
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--freeze-base", action="store_true",
                    help="NOT recommended (consistent with the no-freeze finding).")
    # Infra.
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--save-total-limit", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--wandb-project", default=None)
    ap.add_argument("--run-name", default="w2vbert_ctc_so")
    args = ap.parse_args()

    import torch
    from datasets import load_from_disk
    from transformers import (Trainer, TrainingArguments, Wav2Vec2BertForCTC,
                              Wav2Vec2BertProcessor)

    global TOKENIZER, EVAL_DIALECTS, EVAL_TYPES, EVAL_INPUT_LENGTHS, ADD_ADAPTER
    from pathlib import Path
    fdir = Path(args.features_dir)
    processor = Wav2Vec2BertProcessor.from_pretrained(fdir / "processor")
    TOKENIZER = processor.tokenizer
    vocab_size = len(TOKENIZER)
    pad_id = TOKENIZER.pad_token_id

    train_ds = load_from_disk(str(fdir / "train"))
    eval_ds = load_from_disk(str(fdir / "val"))

    # --- CTC feasibility filter (adapter-aware) ----------------------------
    # Need output_frames >= label_length, else infinite CTC loss.
    ADD_ADAPTER = args.add_adapter   # module global; compute_metrics reuses it

    def feasible(in_len, lab_len):
        return out_frames(int(in_len), ADD_ADAPTER, ADAPTER_K, ADAPTER_S,
                          ADAPTER_NL) >= int(lab_len)

    for name, ds in (("train", train_ds), ("val", eval_ds)):
        n0 = len(ds)
        kept = ds.filter(feasible, input_columns=["input_length", "label_length"],
                         num_proc=args.num_workers)
        dropped = n0 - len(kept)
        if dropped:
            print(f"[{name}] dropped {dropped}/{n0} rows violating CTC "
                  f"output>=label (add_adapter={args.add_adapter})")
        if name == "train":
            train_ds = kept
        else:
            eval_ds = kept

    # Capture per-slice tags in eval order (eval uses a sequential sampler).
    EVAL_DIALECTS = list(eval_ds["dialect"])
    EVAL_TYPES = list(eval_ds["type"])
    EVAL_INPUT_LENGTHS = list(eval_ds["input_length"])   # for prediction trimming

    print(f"train {len(train_ds):,} utts | val {len(eval_ds):,} utts | "
          f"vocab {vocab_size} | pad/blank id {pad_id}")

    # --- model -------------------------------------------------------------
    model = Wav2Vec2BertForCTC.from_pretrained(
        args.model,
        vocab_size=vocab_size,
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
    # No freeze_feature_encoder() — w2v-bert-2.0 has no conv frontend.
    if args.freeze_base:
        model.freeze_base_model()
    # Gradient checkpointing is enabled by the Trainer via TrainingArguments
    # (with use_reentrant=False), so no manual enable() here.

    collator = DataCollatorCTCWithPadding(processor=processor)

    report_to = "none"
    if args.wandb_project:
        import os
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
        gradient_checkpointing_kwargs=({"use_reentrant": False}
                                       if args.gradient_checkpointing else None),
        group_by_length=True,
        length_column_name="input_length",
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="eval_wer",
        greater_is_better=False,
        save_total_limit=args.save_total_limit,
        dataloader_num_workers=args.num_workers,
        optim="adamw_torch_fused",
        ddp_find_unused_parameters=False,
        seed=args.seed,
        run_name=args.run_name,
        report_to=report_to,
        remove_unused_columns=False,  # keep input_length/dialect/type for our use
    )

    def preprocess_logits_for_metrics(logits, labels):
        # Reduce CTC logits to argmax ids ON DEVICE before accumulation (else OOM).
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

    trainer.train()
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
