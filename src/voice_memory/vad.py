from __future__ import annotations
import numpy as np


class EnergyVAD:
    """Lightweight fallback VAD (no model). Swap with SileroVAD for real use."""

    def __init__(self, threshold: float = 0.01, min_speech_ms: int = 200):
        self.threshold = threshold
        self.min_speech_ms = min_speech_ms

    def is_speech(self, chunk: np.ndarray, sr: int) -> bool:
        rms = float(np.sqrt(np.mean(np.square(chunk)) + 1e-9))
        dur_ms = len(chunk) * 1000 / sr
        return rms >= self.threshold and dur_ms >= self.min_speech_ms


class SileroVAD:
    """Optional Silero VAD wrapper. Requires torch + silero-vad model."""

    def __init__(self, threshold: float = 0.5):
        import torch

        self.torch = torch
        self.model, utils = torch.hub.load("snakers4/silero-vad", "silero_vad", trust_repo=True)
        (self.get_speech_timestamps, _, self.read_audio, _, _) = utils
        self.threshold = threshold

    def is_speech(self, chunk: np.ndarray, sr: int) -> bool:
        t = self.torch.from_numpy(chunk).float()
        prob = self.model(t, sr).item()
        return prob >= self.threshold


def build_vad(prefer_silero: bool = False):
    if prefer_silero:
        try:
            return SileroVAD()
        except Exception:
            pass
    return EnergyVAD()
