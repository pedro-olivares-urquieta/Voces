import numpy as np
import pytest

from assistant.audio.preprocessing import ensure_16k_mono_float32, resample, to_float32, to_int16, to_mono
from assistant.audio.ring_buffer import RingBuffer


def test_ring_buffer_wraps():
    rb = RingBuffer(8)
    rb.write(np.arange(5, dtype=np.float32))
    rb.write(np.arange(5, 10, dtype=np.float32))
    last = rb.last(8)
    assert last.tolist() == [2, 3, 4, 5, 6, 7, 8, 9]


def test_ring_buffer_last_less_than_size():
    rb = RingBuffer(32)
    rb.write(np.ones(10, dtype=np.float32))
    assert rb.last(4).tolist() == [1, 1, 1, 1]
    assert len(rb.last(100)) == 10


def test_resample_identity():
    x = np.linspace(-0.2, 0.2, 1600, dtype=np.float32)
    y = resample(x, 16000, 16000)
    assert y.shape == x.shape
    assert np.allclose(x, y)


def test_resample_48k_to_16k_length():
    x = np.zeros(48000, dtype=np.float32)
    y = resample(x, 48000, 16000)
    assert abs(len(y) - 16000) < 8


def test_int16_roundtrip():
    x = np.array([0.0, 0.5, -0.5], dtype=np.float32)
    back = to_float32(to_int16(x))
    assert np.allclose(x, back, atol=2e-4)


def test_to_mono_from_stereo():
    stereo = np.stack([np.ones(4), np.zeros(4)], axis=1)
    mono = to_mono(stereo)
    assert mono.shape == (4,)
    assert np.allclose(mono, 0.5)


def test_ensure_16k():
    x = np.ones(32000, dtype=np.float32)
    y = ensure_16k_mono_float32(x, 32000)
    assert abs(len(y) - 16000) < 8
