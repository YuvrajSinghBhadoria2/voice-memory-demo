from __future__ import annotations
import numpy as np


def load_audio(path: str, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    import soundfile as sf

    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if sr != target_sr:
        audio = resample(audio, sr, target_sr)
        sr = target_sr
    return audio.astype(np.float32), sr


def resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return audio
    duration = len(audio) / orig_sr
    target_len = max(1, int(duration * target_sr))
    x_old = np.linspace(0.0, duration, num=len(audio), endpoint=False)
    x_new = np.linspace(0.0, duration, num=target_len, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def chunk_audio(audio: np.ndarray, sr: int, chunk_ms: int = 500, overlap_ms: int = 100):
    chunk = int(sr * chunk_ms / 1000)
    overlap = int(sr * overlap_ms / 1000)
    step = max(1, chunk - overlap)
    for start in range(0, len(audio), step):
        end = min(len(audio), start + chunk)
        if end - start < int(sr * 0.1):
            break
        yield start / sr, end / sr, audio[start:end]
        if end == len(audio):
            break
