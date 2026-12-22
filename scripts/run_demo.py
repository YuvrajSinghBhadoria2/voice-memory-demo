#!/usr/bin/env python3
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voice_memory.pipeline import VoiceMemoryPipeline


def main():
    p = argparse.ArgumentParser(description="Run voice-memory demo on an audio file")
    p.add_argument("--audio", required=True, help="Path to wav/mp3/flac audio")
    p.add_argument("--out", default="out/result.json", help="Output JSON path")
    p.add_argument("--asr", default="faster-whisper", choices=["faster-whisper", "whisper", "none"])
    p.add_argument("--asr-model", default="small")
    p.add_argument("--silero-vad", action="store_true")
    p.add_argument("--pyannote", action="store_true")
    args = p.parse_args()

    pipe = VoiceMemoryPipeline(
        prefer_silero_vad=args.silero_vad,
        asr_backend=args.asr,
        asr_model=args.asr_model,
        prefer_pyannote=args.pyannote,
    )
    result = pipe.process(args.audio)
    result["config"] = {
        "asr_backend": args.asr,
        "asr_model": args.asr_model,
        "silero_vad": args.silero_vad,
        "pyannote": args.pyannote,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))

    m = result["metrics"]
    print(json.dumps({
        "out": str(out),
        "transcript_preview": result["transcript"][:120],
        "num_segments": m["num_segments"],
        "rtf": m["rtf"],
        "latency_ms_total": m["latency_ms_total"],
        "latency_ms": {k: v for k, v in m.items() if k.startswith("latency_ms_")},
    }, indent=2))


if __name__ == "__main__":
    main()
