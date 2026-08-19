"""VAD por energía RMS. Fallback cuando Silero no está instalado; útil en tests."""

from __future__ import annotations

import numpy as np


class EnergyVAD:
    name = "energy"

    def __init__(self, threshold: float = 0.02) -> None:
        self.threshold = threshold

    def probability(self, frame: np.ndarray, sample_rate: int) -> float:
        arr = np.asarray(frame, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return 0.0
        rms = float(np.sqrt(np.mean(np.square(arr))))
        # Escala suave 0-1 alrededor del umbral.
        return float(np.clip(rms / (self.threshold * 3.0), 0.0, 1.0))

    def reset(self) -> None:
        return None
