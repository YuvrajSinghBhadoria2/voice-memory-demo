from __future__ import annotations
import numpy as np
from .types import Segment


class HeuristicDiarizer:
    """Fallback diarizer: assigns speakers by alternating on pause gaps.

    This is a lightweight heuristic (no speaker embeddings). It splits turns
    when the gap between speech segments exceeds `turn_gap_s` and alternates
    speaker labels. Good enough for a runnable demo; use pyannote for real DER.
    """

    def __init__(self, turn_gap_s: float = 0.5):
        self.turn_gap_s = turn_gap_s

    def diarize(self, audio: np.ndarray, sr: int, speech_segments: list[Segment]) -> list[Segment]:
        if not speech_segments:
            return speech_segments
        speaker_idx = 0
        speech_segments[0].speaker = f"SPEAKER_{speaker_idx:02d}"
        for prev, seg in zip(speech_segments, speech_segments[1:]):
            gap = seg.start - prev.end
            if gap >= self.turn_gap_s:
                speaker_idx = 1 - speaker_idx  # alternate (2-speaker heuristic)
            seg.speaker = f"SPEAKER_{speaker_idx:02d}"
        return speech_segments


class PyannoteDiarizer:
    """Optional pyannote diarizer. Requires pyannote.audio + HF_TOKEN."""

    def __init__(self, model: str = "pyannote/speaker-diarization-3.1"):
        from pyannote.audio import Pipeline
        import os

        token = os.environ.get("HF_TOKEN")
        self.pipeline = Pipeline.from_pretrained(model, use_auth_token=token)

    def diarize(self, audio: np.ndarray, sr: int, speech_segments: list[Segment]) -> list[Segment]:
        import torch

        waveform = torch.from_numpy(audio[None, :]).float()
        diarization = self.pipeline({"waveform": waveform, "sample_rate": sr})
        turns = [(t.start, t.end, spk) for t, _, spk in diarization.itertracks(yield_label=True)]
        for seg in speech_segments:
            mid = (seg.start + seg.end) / 2
            speaker = "SPEAKER_00"
            for start, end, spk in turns:
                if start <= mid <= end:
                    speaker = spk
                    break
            seg.speaker = speaker
        return speech_segments


def build_diarizer(prefer_pyannote: bool = False):
    if prefer_pyannote:
        try:
            return PyannoteDiarizer()
        except Exception:
            pass
    return HeuristicDiarizer()
