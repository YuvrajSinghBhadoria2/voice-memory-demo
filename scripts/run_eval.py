#!/usr/bin/env python3
from __future__ import annotations
import argparse
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jiwer import wer as calc_wer
from voice_memory.pipeline import VoiceMemoryPipeline


def load_manifest(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        rows.append(json.loads(line))
    return rows


def main():
    p = argparse.ArgumentParser(description="Run eval harness over a manifest")
    p.add_argument("--manifest", required=True, help="JSONL manifest with audio/ref_text[/ref_rttm]")
    p.add_argument("--out", default="out/eval.json")
    p.add_argument("--baseline", help="Baseline eval JSON for regression check")
    p.add_argument("--max-wer-regression", type=float, default=0.03)
    p.add_argument("--max-rtf", type=float, default=1.0)
    p.add_argument("--asr", default="faster-whisper", choices=["faster-whisper", "whisper", "none"])
    p.add_argument("--asr-model", default="small")
    args = p.parse_args()

    pipe = VoiceMemoryPipeline(asr_backend=args.asr, asr_model=args.asr_model)
    rows = load_manifest(Path(args.manifest))
    results = []
    for row in rows:
        pred = pipe.process(row["audio"])
        ref = row.get("ref_text", "")
        hyp = pred["transcript"]
        sample_wer = float(calc_wer(ref, hyp)) if ref else None
        results.append({
            "audio": row["audio"],
            "wer": round(sample_wer, 6) if sample_wer is not None else None,
            "rtf": pred["metrics"]["rtf"],
            "latency_ms_total": pred["metrics"]["latency_ms_total"],
            "num_segments": pred["metrics"]["num_segments"],
        })

    wer_vals = [r["wer"] for r in results if r["wer"] is not None]
    rtf_vals = [r["rtf"] for r in results if r["rtf"] is not None]
    summary = {
        "num_samples": len(results),
        "avg_wer": round(sum(wer_vals) / len(wer_vals), 4) if wer_vals else None,
        "avg_rtf": round(sum(rtf_vals) / len(rtf_vals), 4) if rtf_vals else None,
        "avg_latency_ms": round(sum(r["latency_ms_total"] for r in results) / len(results), 2) if results else None,
    }
    out = {
        "summary": summary,
        "config": {
            "asr_backend": args.asr,
            "asr_model": args.asr_model,
            "manifest": args.manifest,
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "results": results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(json.dumps(summary, indent=2))

    failed = False
    if summary["avg_rtf"] is not None and summary["avg_rtf"] > args.max_rtf:
        print(f"REGRESSION: avg_rtf {summary['avg_rtf']} > {args.max_rtf}")
        failed = True
    if args.baseline and summary["avg_wer"] is not None:
        base = json.loads(Path(args.baseline).read_text())
        base_wer = base.get("summary", {}).get("avg_wer")
        if base_wer is not None and summary["avg_wer"] - base_wer > args.max_wer_regression:
            print(f"REGRESSION: avg_wer {summary['avg_wer']} - baseline {base_wer} > {args.max_wer_regression}")
            failed = True
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
