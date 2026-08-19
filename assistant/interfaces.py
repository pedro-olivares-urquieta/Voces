"""Contratos reemplazables entre módulos. Nada aquí asume un motor concreto."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Iterator, Optional, Protocol, runtime_checkable

import numpy as np

from assistant.turn import TurnContext


SAMPLE_RATE = 16_000
MONO = 1


class AudioSourceKind(str, Enum):
    MICROPHONE = "microphone"
    FILE = "file"
    WASAPI_LOOPBACK = "wasapi_loopback"
    APPLICATION = "application"
    TELEPHONY = "telephony"


@dataclass(frozen=True)
class AudioChunk:
    """Bloque PCM mono float32 en sample_rate (normalmente 16 kHz)."""

    samples: np.ndarray
    sample_rate: int
    timestamp_sec: float
    native_sample_rate: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "samples", np.asarray(self.samples, dtype=np.float32).reshape(-1))


@dataclass
class Utterance:
    audio: np.ndarray
    sample_rate: int
    started_at: float
    ended_at: float
    speech_ms: float
    pre_roll_ms: float
    post_roll_ms: float
    native_audio: np.ndarray | None = None
    native_sample_rate: int | None = None

    @property
    def duration_sec(self) -> float:
        if self.sample_rate <= 0:
            return 0.0
        return float(len(self.audio)) / float(self.sample_rate)


@dataclass(frozen=True)
class SpeakerDecision:
    score: float
    accepted: bool
    threshold: float
    reason: str
    embedding: np.ndarray | None = None


@dataclass(frozen=True)
class Transcript:
    raw: str
    normalized: str
    language: str
    avg_logprob: float | None
    no_speech_prob: float | None
    compression_ratio: float | None
    duration_sec: float
    rejected: bool = False
    reject_reason: str = ""
    partial: bool = False


@dataclass(frozen=True)
class ChatDelta:
    text: str
    done: bool = False
    first_token: bool = False


@dataclass(frozen=True)
class SynthesizedAudio:
    samples: np.ndarray
    sample_rate: int
    text: str
    sentence_index: int = 0


AudioCallback = Callable[[AudioChunk], None]


class AudioSource(ABC):
    """Captura. El MVP usa micrófono; archivos y loopback caben aquí más adelante."""

    kind: AudioSourceKind = AudioSourceKind.MICROPHONE

    @abstractmethod
    def start(self, callback: AudioCallback) -> None:
        ...

    @abstractmethod
    def stop(self) -> None:
        ...

    @property
    @abstractmethod
    def sample_rate(self) -> int:
        ...

    def flush(self) -> None:
        return None


class AudioSink(ABC):
    @abstractmethod
    def play(self, samples: np.ndarray, sample_rate: int, turn: TurnContext | None = None) -> None:
        ...

    @abstractmethod
    def stop(self) -> None:
        ...

    @abstractmethod
    def is_busy(self) -> bool:
        ...


@runtime_checkable
class VoiceActivityDetector(Protocol):
    name: str

    def probability(self, frame: np.ndarray, sample_rate: int) -> float:
        ...

    def reset(self) -> None:
        ...


@runtime_checkable
class SpeakerVerifier(Protocol):
    name: str
    enabled: bool
    threshold: float

    def embed(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        ...

    def verify(self, audio: np.ndarray, sample_rate: int) -> SpeakerDecision:
        ...


@runtime_checkable
class ASREngine(Protocol):
    name: str
    model_id: str

    def transcribe(self, audio: np.ndarray, sample_rate: int, turn: TurnContext | None = None) -> Transcript:
        ...

    def unload(self) -> None:
        ...


@runtime_checkable
class LocalLLMProvider(Protocol):
    name: str
    model_id: str

    def chat(self, messages: list[dict], turn: TurnContext | None = None) -> Iterator[ChatDelta]:
        ...

    def available(self) -> bool:
        ...


@runtime_checkable
class TTSProvider(Protocol):
    name: str
    voice_id: str

    def synthesize(self, text: str, turn: TurnContext | None = None) -> SynthesizedAudio:
        ...


class EventBus(Protocol):
    def emit(self, event: str, **payload: object) -> None:
        ...
