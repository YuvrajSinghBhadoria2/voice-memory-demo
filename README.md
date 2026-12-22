# voice-memory-demo

Small voice-memory prototype for Pocket-style real-time conversation capture:
streaming audio -> VAD -> ASR -> diarization -> LLM post-processing (summary + action items), with a regression eval harness.

## What this demonstrates
- Real-time/streaming pipeline shape (VAD speech-region detection, incremental ASR, speaker-turn heuristic)
- Explicit metrics: WER (transcript), RTF/latency (runtime), per-stage latency breakdown
- Offline eval + regression check (`scripts/run_eval.py`)
- Graceful fallbacks (heuristic turn diarization, heuristic summary/action extraction)

## Measured baseline (real run)

Measured on **macOS CPU** (local machine), `faster-whisper` **tiny**, energy-VAD fallback, heuristic pause-gap diarization fallback. Dataset: 5 clean single-speaker TTS clips + 1 synthetic 2-speaker conversation clip (16 kHz WAV, known ground truth). Reproduce with the commands below.

From `out/eval.json`:

| Metric | Value |
|---|---:|
| Samples | 6 |
| Avg WER | 0.0333 |
| Avg RTF | 0.1214 |
| Avg end-to-end latency | 805.25 ms |

Per-sample:

| Audio | WER | RTF | Latency (ms) | Segments |
|---|---:|---:|---:|---:|
| sample1.wav | 0.0000 | 0.1213 | 700.72 | 1 |
| sample2.wav | 0.0000 | 0.1229 | 580.29 | 1 |
| sample3.wav | 0.0000 | 0.1654 | 591.40 | 1 |
| sample4.wav | 0.0000 | 0.1153 | 527.57 | 1 |
| sample5.wav | 0.0000 | 0.1066 | 621.38 | 1 |
| conversation1.wav (2-speaker) | 0.2000 | 0.0971 | 1810.15 | 2 |

> Notes: this is a small clean-speech baseline (synthetic TTS, not noisy real-world conversation). For stronger numbers, run with `--silero-vad --pyannote` and a labeled real-conversation set (add `ref_rttm` for DER).

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Optional (better models):
```bash
pip install faster-whisper pyannote.audio torch torchaudio
export HF_TOKEN=...   # needed for pyannote diarization models
```

## Run demo
```bash
python scripts/run_demo.py --audio eval/audio/conversation1.wav --out out/result.json --asr-model tiny
```

Example output includes transcript, speaker turns, summary, action items, and per-stage latency metrics:

```json
{
  "metrics": {
    "latency_ms_total": 2114.8,
    "latency_ms_vad": 2.29,
    "latency_ms_asr": 2097.52,
    "latency_ms_diarize": 0.02,
    "rtf": 0.1134,
    "num_segments": 2,
    "num_speech_regions": 3
  }
}
```

## Eval harness
Manifest (`eval/manifest.jsonl`):
```json
{"audio":"eval/audio/sample1.wav","ref_text":"..."}
```

Run:
```bash
python scripts/run_eval.py --manifest eval/manifest.jsonl --out out/eval.json --asr-model tiny
cp out/eval.json out/baseline.json
```

Regression gate (fails non-zero on threshold breach):
```bash
python scripts/run_eval.py --manifest eval/manifest.jsonl --baseline out/baseline.json --max-wer-regression 0.03 --max-rtf 1.0 --asr-model tiny
```

## Metrics
- `wer`: word error rate vs `ref_text` (jiwer)
- `rtf`: realtime factor = processing_time / audio_duration
- `latency_ms`: end-to-end and per-stage timings (load/VAD/ASR/diarize)
- `der`: diarization error rate when `ref_rttm` + pyannote/scoring deps are available

## Notes
- Default ASR/VAD/diarization use lightweight fallbacks so the skeleton runs without GPU.
- For production-quality numbers, run with `faster-whisper` + `silero-vad` + `pyannote` on a labeled real conversation set and commit the measured `out/eval.json`.
