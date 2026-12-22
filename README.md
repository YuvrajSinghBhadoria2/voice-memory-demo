# Voice Memory

Real-time voice-memory pipeline prototype: **chunked audio -> VAD -> ASR -> diarization -> summary/action-item extraction**, with per-stage latency metrics and a CI regression gate.

Built as a focused systems demo for real-time conversation capture (Pocket-style): streaming-shaped processing, measurable latency/quality tradeoffs, and fallback-first reliability.

## Why this exists

Voice products fail in two places: latency and trust. This project shows the core loop end-to-end:

- **Streaming pipeline shape**: audio is processed in speech regions (VAD-gated), not as a single offline blob.
- **Latency you can inspect**: per-stage timings (`load / VAD / ASR / diarize`) + RTF.
- **Quality you can measure**: manifest-driven WER eval with a baseline regression gate (CI-friendly).
- **Fallbacks by default**: runs without GPU; optional Silero VAD / pyannote diarization / stronger ASR models plug in behind the same interface.

## Architecture

```text
Audio (wav/mp3/flac)
  -> VAD (energy / Silero)          : detect speech regions
  -> ASR (faster-whisper/whisper)   : transcribe regions
  -> Diarization (turn-heuristic / pyannote)
  -> Post-process                   : merge turns, action items, summary
  -> Metrics                        : WER, RTF, per-stage latency
```

## Measured baseline (real run)

Measured locally (macOS CPU, `faster-whisper` `tiny`, energy-VAD fallback, heuristic turn diarization).  
Dataset: 6 labeled clips (5 single-speaker + 1 synthetic 2-speaker conversation), 16 kHz WAV, known ground truth.  
Repro command is below; raw artifact is committed at [`out/eval.json`](out/eval.json).

| Metric | Value |
|---|---:|
| Samples | 6 |
| Avg WER | 0.0333 |
| Avg RTF | 0.1477 |
| Avg end-to-end latency | 975.75 ms |

<details>
<summary>Per-sample results</summary>

| Audio | WER | RTF | Latency (ms) | Segments |
|---|---:|---:|---:|---:|
| sample1.wav | 0.0000 | 0.1602 | 925.53 | 1 |
| sample2.wav | 0.0000 | 0.1900 | 897.47 | 1 |
| sample3.wav | 0.0000 | 0.1488 | 531.98 | 1 |
| sample4.wav | 0.0000 | 0.1562 | 714.92 | 1 |
| sample5.wav | 0.0000 | 0.1189 | 693.05 | 1 |
| conversation1.wav (2-speaker) | 0.2000 | 0.1121 | 2091.54 | 2 | 0.1102 | 2142.65 | 2 |

</details>

> **Interpretation:** WER is near-zero on clean single-speaker clips and higher on the 2-speaker conversation clip (real ASR errors on a longer multi-turn sample). RTF < 1 means faster-than-real-time on this CPU baseline. Numbers are measured, not estimated.

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install faster-whisper   # ASR backend used for the baseline
```

Run the demo:

```bash
python scripts/run_demo.py --audio eval/audio/conversation1.wav --out out/result.json --asr-model tiny
```

Run the eval harness:

```bash
python scripts/run_eval.py --manifest eval/manifest.jsonl --out out/eval.json --asr-model tiny
```

Run the regression gate (fails on WER/RTF regression):

```bash
python scripts/run_eval.py \
  --manifest eval/manifest.jsonl \
  --baseline out/baseline.json \
  --out out/eval.json \
  --max-wer-regression 0.03 \
  --max-rtf 1.0 \
  --asr-model tiny
```

## CI regression gate

GitHub Actions runs unit tests + eval + regression gate on every push (`.github/workflows/ci.yml`). This mirrors the "offline eval + CI regression gate" pattern used in production inference systems: measure, compare to baseline, fail on regression.

## Real-human sanity check (measured, not redistributed)

To validate on real spontaneous speech (not synthetic TTS), I ran the same pipeline on a 27s clip from a real two-person American English conversation (Spirelight / SpeechDataAI `american-english-speech-dataset`, sample eval license; audio not redistributed in this repo).

- Source (public sample): `SpeechDataAI/american-english-speech-dataset`, `conversation/american-english-conversation-02.flac` (speaker 1 channel, 278s–305s)
- Reference: dataset machine transcript (word-level timestamps; not human-verified) — WER is therefore an approximate indicator
- Result (faster-whisper tiny, CPU, energy-VAD): **WER 0.4561** (noisy ref), **RTF 0.1548**, **e2e latency 4179.74 ms**, 5 segments

This confirms the pipeline runs on real human conversational speech end-to-end; the higher WER vs clean TTS reflects spontaneous disfluencies + machine-reference noise + tiny model + no Silero/pyannote tuning. Production next step: run on a human-labeled noisy conversation set with Silero VAD + pyannote diarization and report DER.

## Demo output (shape)

```json
{
  "transcript": "...",
  "segments": [{"start": 0.0, "end": 9.1, "speaker": "SPEAKER_00", "text": "..."}],
  "action_items": [{"speaker": "SPEAKER_01", "text": "..."}],
  "summary": "...",
  "metrics": {
    "latency_ms_total": 2114.8,
    "latency_ms_load": 14.24,
    "latency_ms_vad": 2.29,
    "latency_ms_asr": 2097.52,
    "latency_ms_diarize": 0.02,
    "rtf": 0.1134,
    "num_segments": 2,
    "num_speech_regions": 3
  }
}
```

## Design decisions

- **VAD-gated regions before ASR**: merge contiguous speech frames into regions, then transcribe regions (better context than fixed 1.5s chunks; fewer ASR calls).
- **Per-stage latency**: separates load/VAD/ASR/diarize so bottlenecks are visible.
- **Fallback-first**: energy VAD + heuristic diarization keep the pipeline runnable without GPU/keys; Silero + pyannote are drop-in upgrades.
- **Manifest-driven eval**: JSONL manifest makes datasets explicit and versionable; baseline JSON enables regression gating.

## Limitations / next steps

- Current baseline uses **synthetic clean TTS audio** (labeled). Next: run on real noisy 2+ speaker conversation recordings.
- Diarization fallback is a **pause-gap heuristic** (not speaker embeddings). Next: enable `--pyannote` and report DER with `ref_rttm`.
- Post-processing is heuristic. Next: plug an LLM for summary/action-item extraction and evaluate with task-level metrics.
- No live microphone/WebSocket streaming loop yet. Next: stream mic chunks through the same pipeline and report TTFT / partial-transcript latency.

## Repo layout

```text
src/voice_memory/    # pipeline, VAD, ASR, diarization, postprocess
scripts/             # run_demo.py, run_eval.py
eval/                # manifest + labeled audio
out/                 # measured eval.json / baseline.json / result.json
tests/               # unit tests
.github/workflows/   # CI regression gate
```

## License

MIT
