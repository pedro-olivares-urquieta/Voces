"""AudioSource de micrófono. El callback NUNCA hace inferencia pesada."""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np

from assistant.audio.devices import resolve_device
from assistant.audio.preprocessing import ensure_16k_mono_float32, to_float32, to_mono
from assistant.errors import DeviceError
from assistant.interfaces import SAMPLE_RATE, AudioCallback, AudioChunk, AudioSource, AudioSourceKind
from assistant.logging_setup import get_logger


class MicrophoneSource(AudioSource):
    kind = AudioSourceKind.MICROPHONE

    def __init__(
        self,
        device: str | int | None = "auto",
        *,
        target_sample_rate: int = SAMPLE_RATE,
        block_ms: int = 32,
        channels: int = 1,
    ) -> None:
        self.device_spec = device
        self.target_sample_rate = target_sample_rate
        self.block_ms = block_ms
        self.channels = channels
        self._callback: AudioCallback | None = None
        self._stream = None
        self._native_sr = target_sample_rate
        self._device_index: int | None = None
        self._t0 = time.monotonic()

    @property
    def sample_rate(self) -> int:
        return self.target_sample_rate

    def start(self, callback: AudioCallback) -> None:
        import sounddevice as sd

        self._callback = callback
        info = resolve_device(self.device_spec, want_input=True)
        if info is None:
            raise DeviceError(
                "No hay micrófono disponible.",
                hint="Conecta un micrófono y ejecuta python -m assistant.devices",
            )
        self._device_index = info.index
        native = int(info.default_samplerate) or 48000
        # Preferir 16 kHz nativo si el dispositivo lo permite; si no, nativo y un solo resample.
        try:
            sd.check_input_settings(device=info.index, samplerate=self.target_sample_rate, channels=1)
            self._native_sr = self.target_sample_rate
        except Exception:
            self._native_sr = native
        blocksize = max(1, int(self._native_sr * (self.block_ms / 1000.0)))
        self._t0 = time.monotonic()

        def _cb(indata, frames, time_info, status):  # noqa: ANN001
            if status:
                get_logger().warning("audio input status=%s", status)
            if self._callback is None:
                return
            raw = to_mono(to_float32(indata))
            pcm = ensure_16k_mono_float32(raw, self._native_sr)
            chunk = AudioChunk(
                samples=pcm,
                sample_rate=self.target_sample_rate,
                timestamp_sec=time.monotonic() - self._t0,
                native_sample_rate=self._native_sr,
            )
            try:
                self._callback(chunk)
            except Exception:
                get_logger().exception("callback de captura falló")

        self._stream = sd.InputStream(
            samplerate=self._native_sr,
            channels=1,
            dtype="float32",
            device=info.index,
            blocksize=blocksize,
            callback=_cb,
        )
        self._stream.start()
        get_logger().info(
            "Micrófono [%s] %s nativo=%s Hz -> interno=%s Hz",
            info.index,
            info.name,
            self._native_sr,
            self.target_sample_rate,
        )

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        self._callback = None


class NullAudioSource(AudioSource):
    """Sin hardware: la UI/demo inyectan texto. Start no falla."""

    kind = AudioSourceKind.MICROPHONE

    def __init__(self) -> None:
        self._callback: AudioCallback | None = None

    @property
    def sample_rate(self) -> int:
        return SAMPLE_RATE

    def start(self, callback: AudioCallback) -> None:
        self._callback = callback
        get_logger().info("AudioSource nulo (sin micrófono). Usa simulación de texto.")

    def stop(self) -> None:
        self._callback = None


class PushAudioSource(AudioSource):
    """Micrófono del navegador (u otro cliente) empuja PCM hacia el pipeline."""

    kind = AudioSourceKind.MICROPHONE

    def __init__(self, *, block_ms: int = 32) -> None:
        self._callback: AudioCallback | None = None
        self._block = max(1, int(SAMPLE_RATE * (block_ms / 1000.0)))
        self._pending = np.zeros(0, dtype=np.float32)
        self._t0 = time.monotonic()
        self._lock = threading.Lock()

    @property
    def sample_rate(self) -> int:
        return SAMPLE_RATE

    def start(self, callback: AudioCallback) -> None:
        self._callback = callback
        self._t0 = time.monotonic()
        get_logger().info("AudioSource web: el micrófono es el del navegador de tu PC")

    def stop(self) -> None:
        self._callback = None
        with self._lock:
            self._pending = np.zeros(0, dtype=np.float32)

    def push(self, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
        if self._callback is None:
            return
        pcm = ensure_16k_mono_float32(samples, sample_rate)
        if pcm.size == 0:
            return
        with self._lock:
            self._pending = np.concatenate([self._pending, pcm])
            pending = self._pending
            hop = self._block
            frames: list[np.ndarray] = []
            while pending.size >= hop:
                frames.append(pending[:hop].copy())
                pending = pending[hop:]
            self._pending = pending
        t = time.monotonic() - self._t0
        hop_s = hop / float(SAMPLE_RATE)
        for i, frame in enumerate(frames):
            self._callback(
                AudioChunk(samples=frame, sample_rate=SAMPLE_RATE, timestamp_sec=t + i * hop_s)
            )


class FileAudioSource(AudioSource):
    """Fuente WAV/PCM para depuración y tests. No requiere micrófono."""

    kind = AudioSourceKind.FILE

    def __init__(self, samples: np.ndarray, sample_rate: int, *, block_ms: int = 32) -> None:
        self._samples = ensure_16k_mono_float32(samples, sample_rate)
        self._block = max(1, int(SAMPLE_RATE * (block_ms / 1000.0)))
        self._stopped = False

    @property
    def sample_rate(self) -> int:
        return SAMPLE_RATE

    def start(self, callback: AudioCallback) -> None:
        self._stopped = False
        t = 0.0
        hop = self._block / SAMPLE_RATE
        for i in range(0, len(self._samples), self._block):
            if self._stopped:
                break
            frame = self._samples[i : i + self._block]
            if frame.size < self._block:
                frame = np.pad(frame, (0, self._block - frame.size))
            callback(AudioChunk(samples=frame, sample_rate=SAMPLE_RATE, timestamp_sec=t))
            t += hop

    def stop(self) -> None:
        self._stopped = True
