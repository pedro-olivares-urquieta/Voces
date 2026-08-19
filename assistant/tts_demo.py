"""python -m assistant.tts_demo  —  misma frase en todas las voces candidatas LATAM."""

from __future__ import annotations

import argparse
from pathlib import Path

from assistant.config import PROJECT_ROOT, load_config
from assistant.tts.piper import CANDIDATE_VOICES, PiperTTS

PHRASE = "Hola. Estoy funcionando completamente de manera local. ¿Qué quieres hacer ahora?"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", default=PHRASE)
    parser.add_argument("--play", action="store_true")
    args = parser.parse_args(argv)
    cfg = load_config()
    out_dir = PROJECT_ROOT / "benchmarks" / "results" / "tts_demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("Comprueba siempre la MODEL_CARD y la licencia de cada voz antes de distribuirla.")
    print(f"Frase: {args.text}\n")
    for voice in CANDIDATE_VOICES:
        tts = PiperTTS(voice=voice, models_dir=PROJECT_ROOT / "models" / "piper", speed=float(cfg.get("tts.speed", 1.0)))
        try:
            audio = tts.synthesize(args.text)
        except Exception as exc:
            print(f"{voice}: NO DISPONIBLE  ({exc})")
            continue
        path = out_dir / f"{voice}.wav"
        _write_wav(path, audio.samples, audio.sample_rate)
        print(f"{voice}: {path}  samples={audio.samples.size} sr={audio.sample_rate}")
        if args.play:
            try:
                import sounddevice as sd

                sd.play(audio.samples, samplerate=audio.sample_rate, blocking=True)
            except Exception as exc:
                print("  no se pudo reproducir:", exc)
    print("\nNo elijas una voz solo por el locale. Escucha las tres y deja tts.voice en user.yaml.")
    return 0


def _write_wav(path: Path, samples, sample_rate: int) -> None:
    import wave

    import numpy as np

    from assistant.audio.preprocessing import to_int16

    pcm = to_int16(samples)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


if __name__ == "__main__":
    raise SystemExit(main())
