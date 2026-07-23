#!/usr/bin/env python
"""edge_export.py — convert the joint W2V-BERT CTC checkpoint for CPU edge
inference: CTranslate2 int8 (primary) and ONNX + ONNX-Runtime dynamic int8
(fallback). Run on x86; ship the artefacts to the device.

CT2 contract (MEASURED, not assumed — it drifted between versions):
  * older ctranslate2 builds returned final CTC logits (T, vocab) from
    encode(); ctranslate2 4.8.1 returns encoder hidden states (T, 1024) and
    leaves lm_head to the caller. This script therefore exports lm_head.npz
    (fp32, ~140 KB) alongside the artefacts; edge_bench.py auto-detects the
    contract and projects caller-side only when needed.
  * the converter reads the tokenizer from the model dir, so the checkpoint
    must contain the union processor files (use --processor to stage them in).

Usage:
  python edge_export.py \
      --model $BASE/_joint/w2vbert/ctc_h100 \
      --processor $BASE/_union/processor \
      --out-dir $BASE/_edge/ctc_h100 \
      --engines ct2,onnx
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np


def stage_checkpoint(model_dir: str, processor_dir: str | None, staging: Path):
    """CT2's converter wants weights + config + tokenizer in ONE dir. If the
    checkpoint lacks the processor files, stage a merged copy (symlinks for
    the big weight files, copies for the small json/txt)."""
    staging.mkdir(parents=True, exist_ok=True)
    for f in Path(model_dir).iterdir():
        dst = staging / f.name
        if not dst.exists():
            if f.suffix in (".safetensors", ".bin", ".pt"):
                os.symlink(f.resolve(), dst)
            elif f.is_file():
                shutil.copy2(f, dst)
    if processor_dir:
        for f in Path(processor_dir).iterdir():
            dst = staging / f.name
            if f.is_file() and not dst.exists():
                shutil.copy2(f, dst)
    needed = ["config.json"]
    missing = [n for n in needed if not (staging / n).exists()]
    has_tok = any((staging / n).exists()
                  for n in ("tokenizer_config.json", "vocab.json"))
    if missing or not has_tok:
        sys.exit(f"ERROR: staged checkpoint incomplete (missing {missing}, "
                 f"tokenizer present: {has_tok}). Pass --processor.")
    if not (staging / "preprocessor_config.json").exists():
        print("WARNING: preprocessor_config.json not staged — edge_bench's "
              "feature extractor will fail; pass --processor.")
    return staging


def export_lm_head(staged: Path, out_dir: Path):
    """Standalone CTC head (fp32, ~140 KB) so devices running a hidden-state
    CT2 build don't need the 2.3 GB safetensors just for the projection."""
    from safetensors.torch import load_file
    sd = load_file(str(staged / "model.safetensors"))
    W = sd["lm_head.weight"].numpy().astype(np.float32)
    b = sd["lm_head.bias"].numpy().astype(np.float32)
    for dst in (out_dir / "lm_head.npz", staged / "lm_head.npz"):
        np.savez(dst, weight=W, bias=b)
    print(f"[head] lm_head.npz ({W.shape[1]}->{W.shape[0]}) written to "
          f"out-dir and staged_hf")


def export_ct2(staged: Path, out_dir: Path):
    from ctranslate2.converters import TransformersConverter
    dst = out_dir / "ct2_int8"
    print(f"[ct2] converting {staged} -> {dst} (int8)")
    TransformersConverter(str(staged)).convert(
        str(dst), quantization="int8", force=True)
    size = sum(f.stat().st_size for f in dst.rglob("*") if f.is_file()) / 1e6
    print(f"[ct2] done: {size:.0f} MB")
    return dst


def export_onnx(staged: Path, out_dir: Path, opset: int):
    import torch
    from transformers import Wav2Vec2BertForCTC

    model = Wav2Vec2BertForCTC.from_pretrained(str(staged)).eval()

    class Wrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_features, attention_mask):
            return self.m(input_features=input_features,
                          attention_mask=attention_mask).logits

    w = Wrapper(model)
    feats = torch.randn(1, 200, 160)
    mask = torch.ones(1, 200, dtype=torch.long)
    fp32_path = out_dir / "model_fp32.onnx"
    print(f"[onnx] exporting -> {fp32_path} (opset {opset})")
    torch.onnx.export(
        w, (feats, mask), str(fp32_path),
        input_names=["input_features", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={"input_features": {0: "batch", 1: "time"},
                      "attention_mask": {0: "batch", 1: "time"},
                      "logits": {0: "batch", 1: "frames"}},
        opset_version=opset)

    # parity check fp32 torch vs fp32 ORT on the sample input
    import onnxruntime as ort
    sess = ort.InferenceSession(str(fp32_path),
                                providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = w(feats, mask).numpy()
    out = sess.run(["logits"], {"input_features": feats.numpy(),
                                "attention_mask": mask.numpy()})[0]
    diff = float(np.abs(ref - out).max())
    print(f"[onnx] fp32 parity max|diff| = {diff:.2e} "
          f"({'OK' if diff < 1e-3 else 'SUSPICIOUS — inspect before trusting'})")

    from onnxruntime.quantization import quantize_dynamic, QuantType
    int8_path = out_dir / "model_int8.onnx"
    print(f"[onnx] dynamic int8 -> {int8_path}")
    # MatMul/Gemm ONLY: quantising Conv produces ConvInteger(s8) nodes that
    # many onnxruntime CPU builds do not implement (NOT_IMPLEMENTED at session
    # init on stock ORT). Conformer weight mass is overwhelmingly in the
    # attention/FFN matmuls, so excluding the small conv modules costs little
    # size/speed and makes the artefact portable across ORT builds.
    quantize_dynamic(str(fp32_path), str(int8_path),
                     weight_type=QuantType.QInt8,
                     op_types_to_quantize=["MatMul", "Gemm"])
    sess8 = ort.InferenceSession(str(int8_path),
                                 providers=["CPUExecutionProvider"])
    out8 = sess8.run(["logits"], {"input_features": feats.numpy(),
                                  "attention_mask": mask.numpy()})[0]
    # int8 shifts logits; what matters for CTC is the argmax path
    agree = float((ref.argmax(-1) == out8.argmax(-1)).mean())
    print(f"[onnx] int8 parity: max|diff| {float(np.abs(ref-out8).max()):.3f}, "
          f"frame-argmax agreement {agree:.1%} "
          f"({'OK' if agree > 0.98 else 'LOW — run the WER bench before trusting'})")
    for p in (fp32_path, int8_path):
        print(f"[onnx] {p.name}: {p.stat().st_size/1e6:.0f} MB")
    return int8_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="HF CTC checkpoint dir")
    ap.add_argument("--processor", default=None,
                    help="union processor dir (staged in if the checkpoint "
                         "lacks tokenizer/feature-extractor files)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--engines", default="ct2,onnx")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    staged = stage_checkpoint(args.model, args.processor, out_dir / "staged_hf")

    export_lm_head(staged, out_dir)
    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    if "ct2" in engines:
        export_ct2(staged, out_dir)
    if "onnx" in engines:
        export_onnx(staged, out_dir, args.opset)
    # the bench + device need the feature extractor + tokenizer beside the model
    print(f"\nartefacts in {out_dir}; ship ct2_int8/ (or model_int8.onnx) + "
          f"lm_head.npz + "
          f"staged_hf/{{preprocessor_config.json,tokenizer files}} + the "
          f"per-language lm.binary/unigrams.txt to the device.")


if __name__ == "__main__":
    main()
