"""python -m assistant.ask_audio archivo.wav  —  audio → ASR → LLM → texto (+ TTS si hay voz)."""

from __future__ import annotations

import argparse
from pathlib import Path

from assistant.config import load_config
from assistant.interfaces import Utterance
from assistant.pipeline import VoicePipeline
from assistant.runtime import build_runtime
from assistant.transcribe import read_wav
from assistant.audio.preprocessing import ensure_16k_mono_float32
from assistant.audio.playback import NullSink


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("wav")
    parser.add_argument("--dummy", action="store_true")
    parser.add_argument("--no-play", action="store_true")
    args = parser.parse_args(argv)
    cfg = load_config()
    pcm, sr = read_wav(Path(args.wav))
    pcm = ensure_16k_mono_float32(pcm, sr)
    rt = build_runtime(cfg, force_dummy=args.dummy, sink=NullSink() if args.no_play else None)
    pipe = VoicePipeline(rt)
    utt = Utterance(
        audio=pcm,
        sample_rate=16000,
        started_at=0.0,
        ended_at=len(pcm) / 16000.0,
        speech_ms=1000.0 * len(pcm) / 16000.0,
        pre_roll_ms=0,
        post_roll_ms=0,
    )
    answer = pipe.process_utterance_blocking(utt)
    print(answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
