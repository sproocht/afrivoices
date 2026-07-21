#!/usr/bin/env python3
"""
qc_wer_analysis.py — relate ASR errors to audio quality.

Joins eval hypotheses (from eval_asr.py's hyps_*.csv) with per-clip quality
metrics (from audio_qc.py's metrics.csv) and reports corpus WER bucketed by a
quality metric (SNR by default).

Two uses:
  * one run   -> does WER get worse on low-quality clips? (quality predicts error)
  * two runs  -> raw vs enhanced: WER delta per bucket (did enhancement help,
                 and for which clips?). Negative delta = enhancement helped.

Join key is the audio filename stem, so a raw run and an enhanced run of the
same clips line up even though their paths differ.

Examples
  # single run: WER by SNR quartile
  python qc_wer_analysis.py --hyps eval_results/hyps_so_mogadishu.csv \\
      --metrics qc_eval/metrics.csv

  # A/B: raw vs enhanced, fixed SNR edges
  python qc_wer_analysis.py --hyps res_raw/hyps_raw.csv \\
      --hyps-enhanced res_enh/hyps_enh.csv --metrics qc_eval/metrics.csv \\
      --snr-bins 0,15,25,35
"""

import argparse
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_WS_RE = re.compile(r"\s+")


def normalize_text(s, drop_diacritics=False):
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    s = unicodedata.normalize("NFKC", str(s)).lower().strip()
    if drop_diacritics:
        s = "".join(c for c in unicodedata.normalize("NFD", s)
                    if unicodedata.category(c) != "Mn")
    s = _PUNCT_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s).strip()
    return s


def _stem(p):
    return Path(str(p)).stem


def load_hyps(path):
    """eval_asr hyps_*.csv -> DataFrame[stem, reference, hypothesis]."""
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    fcol = cols.get("file") or cols.get("audio") or list(df.columns)[0]
    rcol = cols.get("reference") or cols.get("ref") or cols.get("sentence")
    hcol = cols.get("hypothesis") or cols.get("hyp") or cols.get("prediction")
    out = pd.DataFrame({
        "stem": df[fcol].map(_stem),
        "reference": df[rcol].fillna("").astype(str),
        "hypothesis": df[hcol].fillna("").astype(str),
    })
    return out


def load_metrics(path, metric_col):
    df = pd.read_csv(path)
    key = "audio" if "audio" in df.columns else df.columns[0]
    if metric_col not in df.columns:
        raise ValueError(f"--metric-col '{metric_col}' not in {path}. Available: {list(df.columns)}")
    return pd.DataFrame({"stem": df[key].map(_stem), "metric": df[metric_col]})


def corpus_wer(refs, hyps, drop_diacritics=False):
    import jiwer
    refs = [normalize_text(r, drop_diacritics) for r in refs]
    hyps = [normalize_text(h, drop_diacritics) for h in hyps]
    pairs = [(r, h) for r, h in zip(refs, hyps) if r]
    if not pairs:
        return float("nan")
    return float(jiwer.wer([r for r, _ in pairs], [h for _, h in pairs]))


def make_bins(values, snr_bins):
    if snr_bins:
        edges = [float(x) for x in snr_bins.split(",")]
        edges = [-np.inf] + edges + [np.inf]
        return pd.cut(values, bins=edges, include_lowest=True)
    # quartiles, deduped (handles capped/degenerate distributions)
    try:
        return pd.qcut(values, q=4, duplicates="drop")
    except Exception:
        return pd.cut(values, bins=4)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hyps", required=True, help="eval_asr hyps CSV (raw run).")
    p.add_argument("--hyps-enhanced", default=None, help="second hyps CSV (enhanced run) for A/B.")
    p.add_argument("--metrics", required=True, help="audio_qc metrics.csv.")
    p.add_argument("--metric-col", default="snr_db", help="quality column to bucket on.")
    p.add_argument("--snr-bins", default=None, help="comma edges, e.g. 0,15,25,35 (default: quartiles).")
    p.add_argument("--drop-diacritics", action="store_true")
    p.add_argument("--output", default=None, help="optional CSV path for the table.")
    return p.parse_args()


def main():
    args = parse_args()
    metrics = load_metrics(args.metrics, args.metric_col)
    raw = load_hyps(args.hyps).merge(metrics, on="stem", how="inner")
    if raw.empty:
        raise SystemExit("[error] no overlap between hyps and metrics on filename stem.")
    raw["bin"] = make_bins(raw["metric"], args.snr_bins)

    enh = None
    if args.hyps_enhanced:
        enh = load_hyps(args.hyps_enhanced).merge(metrics, on="stem", how="inner")
        enh["bin"] = pd.cut(enh["metric"], bins=raw["bin"].cat.categories) \
            if hasattr(raw["bin"], "cat") else raw["bin"]

    rows = []
    for b, grp in raw.groupby("bin", observed=True):
        row = {"bucket": str(b), "n": len(grp),
               f"{args.metric_col}_mean": round(float(grp["metric"].mean()), 2),
               "wer_raw": round(corpus_wer(grp["reference"], grp["hypothesis"], args.drop_diacritics), 4)}
        if enh is not None:
            e = enh[enh["bin"].astype(str) == str(b)]
            we = corpus_wer(e["reference"], e["hypothesis"], args.drop_diacritics) if len(e) else float("nan")
            row["wer_enh"] = round(we, 4)
            row["delta"] = round(we - row["wer_raw"], 4) if not np.isnan(we) else float("nan")
        rows.append(row)

    # overall line
    overall = {"bucket": "ALL", "n": len(raw),
               f"{args.metric_col}_mean": round(float(raw["metric"].mean()), 2),
               "wer_raw": round(corpus_wer(raw["reference"], raw["hypothesis"], args.drop_diacritics), 4)}
    if enh is not None:
        we = corpus_wer(enh["reference"], enh["hypothesis"], args.drop_diacritics)
        overall["wer_enh"] = round(we, 4)
        overall["delta"] = round(we - overall["wer_raw"], 4)
    rows.append(overall)

    table = pd.DataFrame(rows)
    print(f"\nWER by {args.metric_col} bucket  (clips joined: {len(raw)})\n")
    with pd.option_context("display.width", 140):
        print(table.to_string(index=False))
    if enh is not None:
        print("\n(delta = wer_enh - wer_raw; negative means enhancement reduced WER)")
    if args.output:
        table.to_csv(args.output, index=False)
        print(f"\nsaved -> {args.output}")


if __name__ == "__main__":
    main()
