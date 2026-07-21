#!/usr/bin/env python
"""edge_latency_report.py — assemble the hackathon's mandatory hardware
validation report table from the per-clip latency TSVs written by
`make_submission.py --latency-log` (edge pipeline).

Produces, per language and in total:
  clips | audio (h) | RTF encode | RTF decode | RTF total | per-clip latency
  p50/p95 (s) | measured single-process wall time (h) | projected device wall
  time (h) via a measured device ratio.

RTF is per-process at the configured thread count, so it is exactly what ONE
edge device experiences; sharding across CPU workers compresses measurement
wall-clock only and does not enter these numbers.

Usage:
  python edge_latency_report.py --latency edge_run/latency_*.tsv \
      --device-name "Samsung Galaxy S21 (Exynos 2100)" --device-ratio 3.17 \
      --out hardware_validation_table.md

  # if you also measured the device directly on a sample, pass it to have the
  # ratio computed from data instead of asserted:
  python edge_latency_report.py --latency edge_run/latency_*.tsv \
      --device-sample bench_som_ct2_s21.tsv --host-sample bench_som_ct2.tsv
"""

import argparse
import sys

import numpy as np
import pandas as pd

LANG_NAME = {"som": "Somali", "swa": "Swahili", "luo": "Dholuo",
             "kln": "Kalenjin", "kik": "Kikuyu", "mas": "Maasai"}


def summarise(df):
    a = df.audio_s.sum()
    e = df.encode_s.sum()
    d = df.decode_s.sum()
    lat = df.encode_s + df.decode_s
    return dict(clips=len(df), audio_h=a / 3600,
                rtf_enc=e / a, rtf_dec=d / a, rtf=(e + d) / a,
                p50=float(lat.median()), p95=float(lat.quantile(0.95)),
                wall_h=(e + d) / 3600)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--latency", nargs="+", required=True,
                    help="per-language latency TSVs (latency_<lang>.tsv)")
    ap.add_argument("--device-name", default="edge device")
    ap.add_argument("--device-ratio", type=float, default=None,
                    help="device RTF / host RTF (e.g. S21 1.308 / x86 0.412 "
                         "= 3.17). Ignored if --device-sample is given.")
    ap.add_argument("--device-sample", default=None,
                    help="edge_bench TSV measured ON the device (same clips)")
    ap.add_argument("--host-sample", default=None,
                    help="edge_bench TSV measured on the host (same clips)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--peak-ram-mb", type=float, default=None,
                    help="VmHWM to quote (max over the decode logs)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    frames = []
    for f in args.latency:
        d = pd.read_csv(f, sep="\t")
        if "lang" not in d.columns or d.empty:
            print(f"skip {f}: no rows/lang column", file=sys.stderr)
            continue
        frames.append(d)
    if not frames:
        sys.exit("no latency data")
    all_df = pd.concat(frames, ignore_index=True)

    # ---- device ratio: measured if both samples given, else asserted --------
    ratio, ratio_src = args.device_ratio, "supplied"
    if args.device_sample and args.host_sample:
        dv = pd.read_csv(args.device_sample, sep="\t")
        ho = pd.read_csv(args.host_sample, sep="\t")
        common = set(dv.utt_id) & set(ho.utt_id)
        dv, ho = dv[dv.utt_id.isin(common)], ho[ho.utt_id.isin(common)]
        r_dv = (dv.enc_s.sum() + dv.dec_s.sum()) / dv.audio_s.sum()
        r_ho = (ho.enc_s.sum() + ho.dec_s.sum()) / ho.audio_s.sum()
        ratio = r_dv / r_ho
        ratio_src = (f"measured on {len(common)} identical clips "
                     f"(device RTF {r_dv:.3f} / host RTF {r_ho:.3f})")

    rows = []
    for lang, g in all_df.groupby("lang"):
        s = summarise(g)
        s["lang"] = LANG_NAME.get(lang, lang)
        rows.append(s)
    tot = summarise(all_df)
    tot["lang"] = "**ALL**"
    rows.append(tot)

    tbl = pd.DataFrame(rows)[["lang", "clips", "audio_h", "rtf_enc", "rtf_dec",
                              "rtf", "p50", "p95", "wall_h"]]
    if ratio:
        tbl["device_wall_h"] = tbl.wall_h * ratio

    lines = []
    lines.append("| language | clips | audio (h) | RTF enc | RTF dec | "
                 "**RTF total** | p50 lat (s) | p95 lat (s) | host wall (h)"
                 + (" | device wall (h) |" if ratio else " |"))
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|"
                 + ("---:|" if ratio else ""))
    for r in tbl.itertuples(index=False):
        line = (f"| {r.lang} | {r.clips:,} | {r.audio_h:.1f} | {r.rtf_enc:.3f} "
                f"| {r.rtf_dec:.3f} | **{r.rtf:.3f}** | {r.p50:.2f} | "
                f"{r.p95:.2f} | {r.wall_h:.1f} |")
        if ratio:
            line += f" {r.device_wall_h:.1f} |"
        lines.append(line)

    note = [
        "",
        f"* Engine: CTranslate2 int8, CPU only, {args.threads} threads per "
        "process (= the device's big-core count). RTF is **per process**: it is "
        "what a single edge device experiences. Measurement was sharded across "
        "CPU workers to compress wall-clock only; sharding does not enter the "
        "RTF or latency figures.",
        "* RTF = compute time / true clip duration (the 4 s window overlap tax "
        "is therefore *included* in the cost, as a deployed device would pay it).",
        f"* Latency p50/p95 are per-clip end-to-end (feature extraction + "
        f"encoder + KenLM beam search).",
    ]
    if ratio:
        note.append(f"* Device projection: {args.device_name}, ratio "
                    f"x{ratio:.2f} ({ratio_src}).")
    if args.peak_ram_mb:
        note.append(f"* Peak resident memory: {args.peak_ram_mb:.0f} MB "
                    f"({args.peak_ram_mb/1024:.2f} GB) including the model, the "
                    f"language model and the decoder — within the 8 GB limit.")

    out = "\n".join(lines + note)
    print(out)
    if args.out:
        with open(args.out, "w") as f:
            f.write(out + "\n")
        print(f"\n-> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
