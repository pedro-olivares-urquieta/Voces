"""Ring buffer PCM en memoria. No escribe WAV salvo debug explícito."""

from __future__ import annotations

import threading

import numpy as np


class RingBuffer:
    def __init__(self, max_samples: int) -> None:
        if max_samples < 1:
            raise ValueError("max_samples debe ser >= 1")
        self.max_samples = int(max_samples)
        self._buf = np.zeros(self.max_samples, dtype=np.float32)
        self._write = 0
        self._size = 0
        self._lock = threading.Lock()

    def write(self, samples: np.ndarray) -> None:
        data = np.asarray(samples, dtype=np.float32).reshape(-1)
        n = data.size
        if n == 0:
            return
        with self._lock:
            if n >= self.max_samples:
                self._buf[:] = data[-self.max_samples :]
                self._write = 0
                self._size = self.max_samples
                return
            end = self._write + n
            if end <= self.max_samples:
                self._buf[self._write : end] = data
            else:
                first = self.max_samples - self._write
                self._buf[self._write :] = data[:first]
                self._buf[: n - first] = data[first:]
            self._write = (self._write + n) % self.max_samples
            self._size = min(self.max_samples, self._size + n)

    def last(self, n_samples: int) -> np.ndarray:
        n = max(0, int(n_samples))
        with self._lock:
            n = min(n, self._size)
            if n == 0:
                return np.zeros(0, dtype=np.float32)
            start = (self._write - n) % self.max_samples
            if start + n <= self.max_samples:
                return self._buf[start : start + n].copy()
            first = self.max_samples - start
            return np.concatenate([self._buf[start:], self._buf[: n - first]])

    def clear(self) -> None:
        with self._lock:
            self._write = 0
            self._size = 0
            self._buf.fill(0)

    def __len__(self) -> int:
        with self._lock:
            return self._size
