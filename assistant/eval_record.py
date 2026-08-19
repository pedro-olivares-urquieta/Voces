"""Grabar el dataset personal de evaluación (30–100 frases)."""

from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path

import numpy as np

from assistant.audio.preprocessing import to_int16
from assistant.config import PROJECT_ROOT


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mic", default="auto")
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args(argv)
    phrases = json.loads((PROJECT_ROOT / "data" / "eval" / "chilean_phrases.json").read_text(encoding="utf-8"))
    out = PROJECT_ROOT / "data" / "eval" / "recordings"
    out.mkdir(parents=True, exist_ok=True)

    import sounddevice as sd

    from assistant.audio.devices import resolve_device
    from assistant.audio.preprocessing import to_float32, to_mono

    mic = resolve_device(args.mic, want_input=True)
    if mic is None:
        raise SystemExit("No hay micrófono")
    sr = int(mic.default_samplerate) or 16000
    cases = phrases["cases"][args.start :]
    print(f"Vas a grabar {len(cases)} frases. ENTER para cada una. Escribe la transcripción real si cambias el texto.")
    for case in cases:
        print(f"\n[{case['id']}] ({case['tag']})\n  {case['text']}")
        input("  ENTER para grabar...")
        rec = sd.rec(int(args.seconds * sr), samplerate=sr, channels=1, dtype="float32", device=mic.index)
        sd.wait()
        pcm = to_int16(to_mono(to_float32(rec)))
        wav_path = out / f"{case['id']}.wav"
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())
        ref_path = out / f"{case['id']}.txt"
        custom = input("  Referencia ENTER=usar el prompt, o escribe la transcripción correcta: ").strip()
        ref_path.write_text(custom or case["text"], encoding="utf-8")
        print(f"  guardado {wav_path}")
    print("Listo. python scripts/benchmark.py --asr-eval")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
