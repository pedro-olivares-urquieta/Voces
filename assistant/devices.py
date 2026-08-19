"""python -m assistant.devices  —  lista y prueba micrófono/parlantes."""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Listar y probar dispositivos de audio")
    parser.add_argument("--test", action="store_true", help="Grabar 2 s y reproducir")
    parser.add_argument("--mic", default="auto")
    parser.add_argument("--speaker", default="auto")
    parser.add_argument("--seconds", type=float, default=2.0)
    args = parser.parse_args(argv)

    from assistant.audio.devices import format_device_table, resolve_device

    print(format_device_table())
    if not args.test:
        return 0

    import sounddevice as sd

    from assistant.audio.preprocessing import to_float32, to_mono

    mic = resolve_device(args.mic, want_input=True)
    spk = resolve_device(args.speaker, want_input=False)
    if mic is None:
        print("No hay micrófono.", file=sys.stderr)
        return 2
    print(f"Grabando {args.seconds:.1f}s desde [{mic.index}] {mic.name} ...")
    sr = int(mic.default_samplerate) or 16000
    rec = sd.rec(int(args.seconds * sr), samplerate=sr, channels=1, dtype="float32", device=mic.index)
    sd.wait()
    pcm = to_mono(to_float32(rec))
    peak = float(np.max(np.abs(pcm))) if pcm.size else 0.0
    print(f"Pico={peak:.3f}  samples={pcm.size}  sr={sr}")
    if peak < 0.001:
        print("Casi silencio. ¿Micrófono muteado o dispositivo incorrecto?")
    if spk is None:
        print("No hay parlante para reproducir.")
        return 0
    print(f"Reproduciendo en [{spk.index}] {spk.name} ...")
    sd.play(pcm, samplerate=sr, device=spk.index, blocking=True)
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
