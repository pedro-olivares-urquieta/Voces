"""Métricas de latencia por turno."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field


@dataclass
class TurnMetrics:
    turn_id: int = 0
    utterance_duration_sec: float = 0.0
    vad_endpoint_ms: float = 0.0
    speaker_ms: float = 0.0
    speaker_score: float | None = None
    asr_ms: float = 0.0
    asr_rtf: float | None = None
    llm_ttft_ms: float | None = None
    llm_ms: float = 0.0
    llm_tokens: int = 0
    llm_tokens_per_sec: float | None = None
    tts_first_audio_ms: float | None = None
    tts_ms: float = 0.0
    tts_rtf: float | None = None
    total_ms: float = 0.0
    profile: str = ""
    asr_model: str = ""
    llm_model: str = ""
    tts_voice: str = ""
    vram_strategy: str = ""
    peak_ram_mb: float | None = None
    peak_vram_mb: float | None = None
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        data = asdict(self)
        data.pop("extra", None)
        data.update(self.extra)
        return data


class Stopwatch:
    def __init__(self) -> None:
        self.start = time.perf_counter()
        self.marks: dict[str, float] = {}

    def mark(self, name: str) -> float:
        elapsed = (time.perf_counter() - self.start) * 1000.0
        self.marks[name] = elapsed
        return elapsed

    def since_mark_ms(self, name: str) -> float:
        if name not in self.marks:
            return 0.0
        return (time.perf_counter() - self.start) * 1000.0 - self.marks[name]

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.start) * 1000.0
