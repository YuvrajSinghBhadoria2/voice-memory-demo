from voice_memory.types import Segment
from voice_memory.postprocess import merge_segments, extract_action_items, summarize


def test_merge_segments_same_speaker():
    segs = [Segment(0.0, 1.0, "hello", "S0"), Segment(1.2, 2.0, "world", "S0")]
    merged = merge_segments(segs, max_gap=0.5)
    assert len(merged) == 1
    assert merged[0].text == "hello world"


def test_extract_action_items():
    segs = [Segment(0.0, 1.0, "We should follow up tomorrow", "S0")]
    items = extract_action_items(segs)
    assert len(items) == 1
    assert "follow up" in items[0]["text"].lower()


def test_summarize_non_empty():
    segs = [Segment(0.0, 1.0, "We discussed the roadmap.", "S0"), Segment(1.0, 2.0, "We agreed to ship next week.", "S0")]
    s = summarize(segs)
    assert "ship next week" in s.lower()
