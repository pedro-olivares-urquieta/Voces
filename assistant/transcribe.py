"""python -m assistant.transcribe archivo.wav"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from assistant.audio.preprocessing import ensure_16k_mono_float32, to_float32
from assistant.config import load_config
from assistant.runtime import build_runtime


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    import wave

    with wave.open(str(path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sampwidth = wf.getsampwidth()
    if sampwidth == 2:
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    else:
        pcm = to_float32(np.frombuffer(raw, dtype=np.int16))
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    return to_float32(pcm), sr


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("wav")
    parser.add_argument("--dummy", action="store_true")
    args = parser.parse_args(argv)
    cfg = load_config()
    pcm, sr = read_wav(Path(args.wav))
    pcm = ensure_16k_mono_float32(pcm, sr)
    rt = build_runtime(cfg, force_dummy=args.dummy)
    tr = rt.asr.transcribe(pcm, 16000)
    print("RAW:", tr.raw)
    print("NORMALIZED:", tr.normalized)
    if tr.rejected:
        print("REJECTED:", tr.reject_reason)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
