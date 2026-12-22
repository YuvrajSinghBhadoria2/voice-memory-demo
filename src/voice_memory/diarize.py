from __future__ import annotations
import numpy as np
from .types import Segment


class SingleSpeakerDiarizer:
    """Fallback diarizer: assigns all speech to SPEAKER_00."""

    def diarize(self, audio: np.ndarray, sr: int, speech_segments: list[Segment]) -> list[Segment]:
        for s in speech_segments:
            s.speaker = "SPEAKER_00"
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
    return SingleSpeakerDiarizer()
