from __future__ import annotations
import time
import numpy as np

from .audio import load_audio, chunk_audio
from .vad import build_vad
from .asr import build_asr
from .diarize import build_diarizer
from .postprocess import merge_segments, build_transcript, extract_action_items, summarize
from .types import Segment


class VoiceMemoryPipeline:
    def __init__(
        self,
        prefer_silero_vad: bool = False,
        asr_backend: str = "faster-whisper",
        asr_model: str = "small",
        prefer_pyannote: bool = False,
        chunk_ms: int = 1500,
        overlap_ms: int = 150,
    ):
        self.vad = build_vad(prefer_silero=prefer_silero_vad)
        self.asr = build_asr(prefer=asr_backend, model_size=asr_model)
        self.diarizer = build_diarizer(prefer_pyannote=prefer_pyannote)
        self.chunk_ms = chunk_ms
        self.overlap_ms = overlap_ms

    def process(self, audio_path: str) -> dict:
        t0 = time.perf_counter()
        audio, sr = load_audio(audio_path)
        t_load = time.perf_counter()

        # 1) VAD: collect speech regions using small frames, then merge contiguous speech
        speech_regions: list[tuple[float, float]] = []
        vad_time = 0.0
        vad_chunk_ms = 400
        vad_overlap_ms = 100
        for start, end, chunk in chunk_audio(audio, sr, vad_chunk_ms, vad_overlap_ms):
            tv0 = time.perf_counter()
            is_speech = self.vad.is_speech(chunk, sr)
            vad_time += time.perf_counter() - tv0
            if not is_speech:
                continue
            if speech_regions and start <= speech_regions[-1][1] + 0.2:
                speech_regions[-1] = (speech_regions[-1][0], max(speech_regions[-1][1], end))
            else:
                speech_regions.append((start, end))

        # 2) ASR: transcribe each speech region
        speech_segments: list[Segment] = []
        asr_time = 0.0
        for start, end in speech_regions:
            i0, i1 = int(start * sr), int(end * sr)
            region = audio[i0:i1]
            if len(region) == 0:
                continue
            ta0 = time.perf_counter()
            text = self.asr.transcribe(region, sr)
            asr_time += time.perf_counter() - ta0
            if text:
                speech_segments.append(Segment(start=start, end=end, text=text))

        # 3) Diarization
        td0 = time.perf_counter()
        speech_segments = self.diarizer.diarize(audio, sr, speech_segments)
        diarize_time = time.perf_counter() - td0

        merged = merge_segments(speech_segments)
        transcript = build_transcript(merged)
        actions = extract_action_items(merged)
        summary = summarize(merged)
        total = time.perf_counter() - t0
        audio_dur = len(audio) / sr if sr else 0.0

        return {
            "audio_path": audio_path,
            "audio_duration_s": round(audio_dur, 3),
            "transcript": transcript,
            "segments": [s.to_dict() for s in merged],
            "action_items": actions,
            "summary": summary,
            "metrics": {
                "latency_ms_total": round(total * 1000, 2),
                "latency_ms_load": round((t_load - t0) * 1000, 2),
                "latency_ms_vad": round(vad_time * 1000, 2),
                "latency_ms_asr": round(asr_time * 1000, 2),
                "latency_ms_diarize": round(diarize_time * 1000, 2),
                "rtf": round(total / audio_dur, 4) if audio_dur else None,
                "num_segments": len(merged),
                "num_speech_regions": len(speech_regions),
            },
        }
