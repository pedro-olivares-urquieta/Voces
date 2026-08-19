"""Silero VAD encapsulado. API: silero_vad.load_silero_vad + model(chunk, sr).

Documentación oficial: https://github.com/snakers4/silero-vad
Paquete: pip install silero-vad
El modelo ONNX opera a 8 kHz o 16 kHz; ventanas de 512 muestras a 16 kHz.
"""

from __future__ import annotations

import numpy as np

from assistant.logging_setup import get_logger
from assistant.vad.energy import EnergyVAD


class SileroVAD:
    name = "silero"
    WINDOW = 512  # 32 ms @ 16 kHz, requisito de Silero v5

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold
        self._model = None
        self._pending = np.zeros(0, dtype=np.float32)
        self._load()

    def _load(self) -> None:
        try:
            from silero_vad import load_silero_vad

            self._model = load_silero_vad(onnx=True)
            get_logger().info("Silero VAD listo (ONNX)")
        except Exception as exc:
            get_logger().warning("Silero VAD no disponible (%s). Usando VAD de energía.", exc)
            self._model = None
            self._fallback = EnergyVAD()

    def probability(self, frame: np.ndarray, sample_rate: int) -> float:
        if self._model is None:
            return self._fallback.probability(frame, sample_rate)
        arr = np.asarray(frame, dtype=np.float32).reshape(-1)
        if sample_rate != 16000:
            from assistant.audio.preprocessing import resample

            arr = resample(arr, sample_rate, 16000)
        self._pending = np.concatenate([self._pending, arr])
        probs: list[float] = []
        while self._pending.size >= self.WINDOW:
            window = self._pending[: self.WINDOW]
            self._pending = self._pending[self.WINDOW :]
            try:
                import torch

                tensor = torch.from_numpy(window)
                out = self._model(tensor, 16000)
                if hasattr(out, "item"):
                    probs.append(float(out.item()))
                else:
                    probs.append(float(np.asarray(out).reshape(-1)[-1]))
            except Exception:
                try:
                    out = self._model(window, 16000)
                    probs.append(float(np.asarray(out).reshape(-1)[-1]))
                except Exception:
                    rms = float(np.sqrt(np.mean(np.square(window))))
                    probs.append(float(np.clip(rms * 8.0, 0.0, 1.0)))
        if not probs:
            return 0.0
        return float(max(probs))

    def reset(self) -> None:
        self._pending = np.zeros(0, dtype=np.float32)
        reset = getattr(self._model, "reset_states", None)
        if callable(reset):
            try:
                reset()
            except Exception:
                pass
