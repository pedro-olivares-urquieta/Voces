"""Reproducción. Durante SPEAKING el pipeline no crea turnos nuevos (half-duplex)."""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np

from assistant.audio.devices import resolve_device
from assistant.audio.preprocessing import resample, to_float32, to_mono
from assistant.errors import DeviceError
from assistant.interfaces import AudioSink
from assistant.logging_setup import get_logger
from assistant.turn import TurnContext


class SpeakerSink(AudioSink):
    def __init__(self, device: str | int | None = "auto", gain: float = 1.0) -> None:
        self.device_spec = device
        self.gain = float(gain)
        self._lock = threading.Lock()
        self._busy = False
        self._stop = threading.Event()
        self._active_turn: int | None = None

    def is_busy(self) -> bool:
        return self._busy

    def stop(self) -> None:
        self._stop.set()
        try:
            import sounddevice as sd

            sd.stop()
        except Exception:
            pass
        self._busy = False

    def play(self, samples: np.ndarray, sample_rate: int, turn: TurnContext | None = None) -> None:
        if turn is not None and turn.is_cancelled:
            return
        pcm = to_mono(to_float32(samples)) * self.gain
        if pcm.size == 0:
            return
        try:
            import sounddevice as sd
        except Exception as exc:
            raise DeviceError("sounddevice no está disponible para reproducción.", cause=exc) from exc

        info = resolve_device(self.device_spec, want_input=False)
        device_index = info.index if info else None
        out_sr = int(info.default_samplerate) if info else sample_rate
        try:
            if device_index is not None:
                sd.check_output_settings(device=device_index, samplerate=sample_rate, channels=1)
                out_sr = sample_rate
        except Exception:
            pcm = resample(pcm, sample_rate, out_sr)
            sample_rate = out_sr

        self._stop.clear()
        with self._lock:
            if turn is not None and turn.is_cancelled:
                return
            self._busy = True
            self._active_turn = turn.turn_id if turn else None
            try:
                sd.play(pcm, samplerate=sample_rate, device=device_index, blocking=True)
            except Exception:
                get_logger().exception("falló la reproducción")
            finally:
                self._busy = False


class BrowserSink(AudioSink):
    """Reproduce en el navegador de TU PC: PCM + texto para speechSynthesis local."""

    def __init__(self, await_client: bool = False) -> None:
        self._emit = None
        self._busy = False
        self._lock = threading.Lock()
        self._done = threading.Event()
        self._expect_s = 0.8
        self.await_client = await_client
        self.played: list[np.ndarray] = []

    def bind(self, emit) -> None:
        self._emit = emit

    def set_expected_speech(self, text: str) -> None:
        n = len((text or "").strip())
        self._expect_s = min(40.0, max(0.8, n / 12.0 + 0.6))

    def notify_client_done(self) -> None:
        self._done.set()

    def is_busy(self) -> bool:
        return self._busy

    def stop(self) -> None:
        self._busy = False
        self._done.set()

    def play(self, samples: np.ndarray, sample_rate: int, turn: TurnContext | None = None) -> None:
        if turn is not None and turn.is_cancelled:
            return
        pcm = to_mono(to_float32(samples))
        duration = float(pcm.size) / float(sample_rate or 16000) if pcm.size and sample_rate else 0.35
        payload: dict[str, Any] = {
            "sample_rate": int(sample_rate or 16000),
            "turn_id": turn.turn_id if turn else None,
            "duration_sec": duration,
        }
        if pcm.size:
            import base64

            from assistant.audio.preprocessing import to_int16

            payload["pcm_b64"] = base64.b64encode(to_int16(pcm).tobytes()).decode("ascii")
            self.played.append(pcm)
        timeout = min(40.0, max(duration, self._expect_s, 0.4))
        self._busy = True
        self._done.clear()
        try:
            if self._emit is not None:
                self._emit("playback", **payload)
            if self.await_client:
                self._done.wait(timeout=timeout)
            else:
                time.sleep(min(max(duration, 0.15), 30.0))
        finally:
            self._busy = False


class NullSink(AudioSink):
    """Tests y entornos sin parlantes: no reproduce, no falla."""

    def __init__(self) -> None:
        self.played: list[np.ndarray] = []
        self._busy = False

    def play(self, samples: np.ndarray, sample_rate: int, turn: TurnContext | None = None) -> None:
        if turn is not None and turn.is_cancelled:
            return
        self._busy = True
        self.played.append(np.asarray(samples, dtype=np.float32))
        self._busy = False

    def stop(self) -> None:
        self._busy = False

    def is_busy(self) -> bool:
        return self._busy
