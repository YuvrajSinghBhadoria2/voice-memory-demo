from __future__ import annotations
import numpy as np


class FasterWhisperASR:
    """Optional faster-whisper backend."""

    def __init__(self, model_size: str = "small", device: str = "cpu", compute_type: str = "int8"):
        from faster_whisper import WhisperModel

        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)

    def transcribe(self, audio: np.ndarray, sr: int) -> str:
        segments, _ = self.model.transcribe(audio, language="en", vad_filter=False)
        return " ".join(s.text.strip() for s in segments).strip()


class WhisperASR:
    """Optional openai-whisper backend."""

    def __init__(self, model_size: str = "small"):
        import whisper

        self.model = whisper.load_model(model_size)

    def transcribe(self, audio: np.ndarray, sr: int) -> str:
        result = self.model.transcribe(audio.astype(np.float32), language="en", fp16=False)
        return (result.get("text") or "").strip()


class NullASR:
    """Fallback when no ASR model is installed. Returns empty text."""

    def transcribe(self, audio: np.ndarray, sr: int) -> str:
        return ""


def build_asr(prefer: str = "faster-whisper", model_size: str = "small"):
    if prefer == "faster-whisper":
        try:
            return FasterWhisperASR(model_size=model_size)
        except Exception:
            pass
    if prefer in ("whisper", "faster-whisper"):
        try:
            return WhisperASR(model_size=model_size)
        except Exception:
            pass
    return NullASR()
