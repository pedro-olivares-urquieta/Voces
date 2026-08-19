"""Normalización PCM y resampling único hacia 16 kHz mono float32."""

from __future__ import annotations

import math

import numpy as np

from assistant.interfaces import SAMPLE_RATE


def to_mono(samples: np.ndarray) -> np.ndarray:
    arr = np.asarray(samples)
    if arr.ndim == 1:
        return arr.astype(np.float32, copy=False)
    if arr.ndim == 2:
        axis = 1 if arr.shape[1] <= arr.shape[0] else 0
        return np.mean(arr, axis=axis).astype(np.float32)
    return arr.reshape(-1).astype(np.float32)


def to_float32(samples: np.ndarray) -> np.ndarray:
    arr = np.asarray(samples)
    if np.issubdtype(arr.dtype, np.floating):
        out = arr.astype(np.float32, copy=False)
        # Algunos drivers entregan int16-as-float ya escalado.
        peak = float(np.max(np.abs(out))) if out.size else 0.0
        if peak > 1.5:
            out = out / 32768.0
        return np.clip(out, -1.0, 1.0)
    if arr.dtype == np.int16:
        return (arr.astype(np.float32) / 32768.0).clip(-1.0, 1.0)
    if arr.dtype == np.int32:
        return (arr.astype(np.float32) / 2147483648.0).clip(-1.0, 1.0)
    return arr.astype(np.float32)


def to_int16(samples: np.ndarray) -> np.ndarray:
    arr = to_float32(samples)
    return np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)


def rms(samples: np.ndarray) -> float:
    arr = to_float32(samples)
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(arr))))


def peak_normalize(samples: np.ndarray, peak: float = 0.95) -> np.ndarray:
    arr = to_float32(samples)
    mag = float(np.max(np.abs(arr))) if arr.size else 0.0
    if mag < 1e-6:
        return arr
    return arr * (peak / mag)


def resample(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    arr = to_mono(to_float32(samples))
    if src_sr == dst_sr or arr.size == 0:
        return arr
    try:
        from scipy.signal import resample_poly

        g = math.gcd(int(src_sr), int(dst_sr))
        up, down = int(dst_sr) // g, int(src_sr) // g
        return resample_poly(arr, up, down).astype(np.float32)
    except Exception:
        duration = arr.size / float(src_sr)
        n_out = max(1, int(round(duration * dst_sr)))
        x_old = np.linspace(0.0, 1.0, arr.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
        return np.interp(x_new, x_old, arr).astype(np.float32)


def ensure_16k_mono_float32(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    return resample(to_mono(to_float32(samples)), sample_rate, SAMPLE_RATE)


def frame_size(sample_rate: int, block_ms: int) -> int:
    return max(1, int(sample_rate * (block_ms / 1000.0)))
