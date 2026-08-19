"""python -m assistant.enroll  —  grabar 10–20 muestras de TU voz."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from assistant.audio.preprocessing import ensure_16k_mono_float32, peak_normalize
from assistant.config import PROJECT_ROOT, load_config
from assistant.speaker.enrollment import ENROLL_PROMPTS, next_prompts
from assistant.speaker.store import SpeakerProfile, centroid
from assistant.vad import SegmenterConfig, UtteranceSegmenter, make_vad


def _record_seconds(seconds: float, mic) -> np.ndarray:
    import sounddevice as sd

    from assistant.audio.devices import resolve_device
    from assistant.audio.preprocessing import to_float32, to_mono

    info = resolve_device(mic, want_input=True)
    if info is None:
        raise SystemExit("No hay micrófono.")
    sr = int(info.default_samplerate) or 16000
    print(f"  grabando {seconds:.0f}s ...", flush=True)
    rec = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="float32", device=info.index)
    sd.wait()
    return ensure_16k_mono_float32(to_mono(to_float32(rec)), sr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--mic", default="auto")
    parser.add_argument("--seconds", type=float, default=4.0)
    parser.add_argument("--from-wav", nargs="*", default=None, help="Usar WAVs en vez del micrófono")
    args = parser.parse_args(argv)

    cfg = load_config()
    out_dir = cfg.path("speaker.enrollment_dir")
    prompts = ENROLL_PROMPTS[: max(10, min(args.count, 20))]
    print("Enrollment de voz. Habla de forma natural. Varias frases, no una sola.")
    print("Estilos: normal, rápida, lenta, suave, fuerte.\n")

    from assistant.runtime import build_runtime

    # Cargamos el verificador solo para embed(); si SpeechBrain falta, abortamos con mensaje claro.
    try:
        from assistant.speaker.ecapa import EcapaSpeakerVerifier

        verifier = EcapaSpeakerVerifier(out_dir, enabled=False)
        verifier.load()
    except Exception as exc:
        print("No pude cargar ECAPA-TDNN / SpeechBrain.")
        print(exc)
        print("pip install -r requirements-ml.txt")
        return 2

    embeddings = []
    phrases = []
    if args.from_wav:
        import wave

        from assistant.audio.preprocessing import to_float32

        for path in args.from_wav:
            with wave.open(path, "rb") as wf:
                raw = wf.readframes(wf.getnframes())
                sr = wf.getframerate()
                pcm = to_float32(np.frombuffer(raw, dtype=np.int16))
            pcm = peak_normalize(ensure_16k_mono_float32(pcm, sr))
            embeddings.append(verifier.embed(pcm, 16000))
            phrases.append(Path(path).name)
            print(f"  {path}: embedding OK")
    else:
        for i, (style, phrase) in enumerate(prompts, start=1):
            print(f"[{i}/{len(prompts)}] ({style})\n  «{phrase}»")
            input("  ENTER para grabar...")
            pcm = _record_seconds(args.seconds, args.mic)
            pcm = peak_normalize(pcm)
            embeddings.append(verifier.embed(pcm, 16000))
            phrases.append(phrase)
            print("  muestra guardada.\n")

    if len(embeddings) < 3:
        print("Necesito al menos 3 muestras.")
        return 2
    profile = SpeakerProfile(
        name="user",
        centroid=centroid(embeddings),
        embeddings=embeddings,
        threshold=float(cfg.get("speaker.threshold", 0.35)),
        phrases=phrases,
        calibration={},
    )
    profile.save(out_dir)
    print(f"Guardado en {out_dir}")
    print("Siguiente paso: python -m assistant.calibrate_speaker")
    print("Luego: speaker.enabled: true en config/user.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
