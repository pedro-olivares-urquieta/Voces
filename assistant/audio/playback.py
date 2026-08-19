"""Reproducción. Durante SPEAKING el pipeline no crea turnos nuevos (half-duplex)."""

from __future__ import annotations

import threading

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
