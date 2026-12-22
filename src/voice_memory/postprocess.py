from __future__ import annotations
import re
from .types import Segment

ACTION_CUES = ("will", "todo", "action", "follow up", "remind", "please", "need to", "let's", "schedule")


def merge_segments(segments: list[Segment], max_gap: float = 0.6) -> list[Segment]:
    if not segments:
        return []
    merged = [segments[0]]
    for seg in segments[1:]:
        last = merged[-1]
        if seg.speaker == last.speaker and seg.start - last.end <= max_gap:
            last.end = seg.end
            last.text = (last.text + " " + seg.text).strip()
        else:
            merged.append(seg)
    return merged


def build_transcript(segments: list[Segment]) -> str:
    return " ".join(s.text.strip() for s in segments if s.text.strip()).strip()


def extract_action_items(segments: list[Segment]) -> list[dict]:
    items = []
    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        low = text.lower()
        if any(cue in low for cue in ACTION_CUES):
            items.append({"speaker": seg.speaker, "text": text, "start": seg.start, "end": seg.end})
    # fallback: split into sentences and look for cues
    if not items:
        for seg in segments:
            for sent in re.split(r"(?<=[.!?])\s+", seg.text.strip()):
                low = sent.lower()
                if any(cue in low for cue in ACTION_CUES):
                    items.append({"speaker": seg.speaker, "text": sent, "start": seg.start, "end": seg.end})
    return items


def summarize(segments: list[Segment], max_sentences: int = 3) -> str:
    transcript = build_transcript(segments)
    if not transcript:
        return ""
    # Heuristic fallback summary (replace with LLM call in production)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", transcript) if s.strip()]
    if not sentences:
        sentences = [transcript]
    # prefer sentences with action/decision cues
    scored = []
    for i, s in enumerate(sentences):
        low = s.lower()
        score = sum(1 for cue in ("decide", "agreed", "ship", "next", "need", "follow") if cue in low)
        scored.append((score, i, s))
    scored.sort(key=lambda x: (-x[0], x[1]))
    picked = sorted(scored[:max_sentences], key=lambda x: x[1])
    return " ".join(s for _, _, s in picked)
