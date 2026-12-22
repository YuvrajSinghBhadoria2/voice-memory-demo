from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Any


@dataclass
class Segment:
    start: float
    end: float
    text: str = ""
    speaker: str = "SPEAKER_00"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
