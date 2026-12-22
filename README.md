# voice-memory-demo

Small voice-memory prototype for Pocket-style real-time conversation capture:
streaming audio -> VAD -> ASR -> diarization -> LLM post-processing (summary + action items), with a regression eval harness.

## What this demonstrates
- Real-time/streaming pipeline shape (chunked audio, incremental transcripts)
- Explicit metrics: WER (transcript), RTF/latency (runtime), diarization hook (DER-ready)
- Offline eval + regression check (`scripts/run_eval.py`)
- Graceful fallbacks (single-speaker diarization fallback, heuristic post-process fallback)

## Measured baseline (real run)

Measured on **macOS (Apple Silicon/Intel host CPU)**, `faster-whisper` **tiny**, energy-VAD fallback, heuristic single-speaker diarization fallback, 5 synthetic TTS clips (16 kHz WAV, known ground truth). Reproduce with the commands below.

From `out/eval.json`:

| Metric | Value |
|---|---:|
| Samples | 5 |
| Avg WER | 0.2595 |
| Avg RTF | 0.4293 |
| Avg end-to-end latency | 2102.52 ms |

Per-sample:

| Audio | WER | RTF | Latency (ms) |
|---|---:|---:|---:|
| sample1.wav | 0.2353 | 0.4393 | 2538.16 |
| sample2.wav | 0.2000 | 0.4224 | 1995.12 |
| sample3.wav | 0.1538 | 0.4314 | 1542.48 |
| sample4.wav | 0.3750 | 0.4310 | 1972.69 |
| sample5.wav | 0.3333 | 0.4226 | 2464.14 |

> Notes: this is a small clean-speech baseline (not noisy real-world conversation). For stronger numbers, run with `--silero-vad --pyannote` and a labeled real-conversation set (add `ref_rttm` for DER).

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
python scripts/run_demo.py --audio eval/audio/sample1.wav --out out/result.json --asr-model tiny
```

Output JSON contains segments, transcript, speaker turns, summary, action items, and latency metrics.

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
- For real numbers, run with `faster-whisper` + `silero-vad` + `pyannote` on a labeled set and commit the measured `out/eval.json`.
