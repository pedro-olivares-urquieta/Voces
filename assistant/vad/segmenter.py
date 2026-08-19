"""Segmentación de utterance con pre-roll, post-roll y endpointing inteligente.

No corta por pausas internas cortas. El umbral min_silence_ms (p.ej. 700 ms)
diferencia pausa intra-frase vs fin de turno.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from assistant.audio.ring_buffer import RingBuffer
from assistant.interfaces import SAMPLE_RATE, AudioChunk, Utterance, VoiceActivityDetector
from assistant.logging_setup import log_event


@dataclass
class SegmenterConfig:
    threshold: float = 0.5
    neg_threshold: float = 0.35
    min_speech_ms: int = 250
    min_silence_ms: int = 700
    pre_roll_ms: int = 350
    post_roll_ms: int = 150
    max_utterance_seconds: float = 45.0
    min_utterance_ms: int = 280
    frame_ms: int = 32


class UtteranceSegmenter:
    def __init__(self, vad: VoiceActivityDetector, config: SegmenterConfig | None = None, sample_rate: int = SAMPLE_RATE):
        self.vad = vad
        self.cfg = config or SegmenterConfig()
        self.sample_rate = sample_rate
        pre_samples = max(1, int(self.sample_rate * (max(self.cfg.pre_roll_ms, 1000) / 1000.0)))
        self.pre_roll = RingBuffer(pre_samples)
        self._in_speech = False
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._utt = bytearray()
        self._utt_samples: list[np.ndarray] = []
        self._started_at = 0.0
        self._ended_at = 0.0
        self._speech_started_logged = False

    def reset(self) -> None:
        self.vad.reset()
        self.pre_roll.clear()
        self._in_speech = False
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._utt_samples = []
        self._speech_started_logged = False

    def feed(self, chunk: AudioChunk) -> Utterance | None:
        frame = np.asarray(chunk.samples, dtype=np.float32).reshape(-1)
        if frame.size == 0:
            return None
        self.pre_roll.write(frame)
        dur_ms = 1000.0 * frame.size / float(chunk.sample_rate or self.sample_rate)
        prob = self.vad.probability(frame, chunk.sample_rate or self.sample_rate)
        speaking = prob >= (self.cfg.threshold if not self._in_speech else self.cfg.neg_threshold)

        if speaking:
            if not self._in_speech:
                # Arranque: pre-roll para no perder la primera sílaba.
                pre = self.pre_roll.last(int(self.sample_rate * (self.cfg.pre_roll_ms / 1000.0)))
                self._utt_samples = [pre.copy()] if pre.size else []
                self._in_speech = True
                self._speech_ms = 0.0
                self._silence_ms = 0.0
                self._started_at = chunk.timestamp_sec
                if not self._speech_started_logged:
                    log_event("VAD speech_start")
                    self._speech_started_logged = True
            self._utt_samples.append(frame.copy())
            self._speech_ms += dur_ms
            self._silence_ms = 0.0
            max_ms = self.cfg.max_utterance_seconds * 1000.0
            if self._speech_ms >= max_ms:
                return self._close(chunk.timestamp_sec, reason="max_utterance")
            return None

        # silencio
        if self._in_speech:
            self._utt_samples.append(frame.copy())
            self._silence_ms += dur_ms
            if self._silence_ms >= self.cfg.min_silence_ms and self._speech_ms >= self.cfg.min_speech_ms:
                return self._close(chunk.timestamp_sec, reason="silence")
            return None

        return None

    def _close(self, timestamp: float, reason: str) -> Utterance | None:
        audio = np.concatenate(self._utt_samples) if self._utt_samples else np.zeros(0, dtype=np.float32)
        # post-roll ya está incluido porque seguimos copiando frames de silencio
        post_samples = int(self.sample_rate * (self.cfg.post_roll_ms / 1000.0))
        if post_samples > 0 and audio.size > post_samples:
            # recortar silencio extra más allá del post-roll, conservando padding
            silence_samples = int(self.sample_rate * (self._silence_ms / 1000.0))
            extra = max(0, silence_samples - post_samples)
            if extra > 0 and extra < audio.size:
                audio = audio[: audio.size - extra]
        duration_ms = 1000.0 * audio.size / float(self.sample_rate)
        self._in_speech = False
        self._speech_started_logged = False
        self.vad.reset()
        self._utt_samples = []
        log_event("VAD speech_end", reason=reason, speech_ms=int(self._speech_ms), silence_ms=int(self._silence_ms))
        if duration_ms < self.cfg.min_utterance_ms:
            self._speech_ms = 0.0
            self._silence_ms = 0.0
            return None
        utt = Utterance(
            audio=audio.astype(np.float32),
            sample_rate=self.sample_rate,
            started_at=self._started_at,
            ended_at=timestamp,
            speech_ms=self._speech_ms,
            pre_roll_ms=float(self.cfg.pre_roll_ms),
            post_roll_ms=float(self.cfg.post_roll_ms),
        )
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        return utt
