"""python -m assistant.calibrate_speaker  —  umbral a partir de datos reales."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from assistant.config import USER_CONFIG_PATH, load_config
from assistant.speaker.calibration import approximate_eer, pairwise_positive_scores, random_noise_embeddings, scores_against
from assistant.speaker.store import SpeakerProfile


def _load_wav_embed(path: Path, verifier) -> np.ndarray:
    import wave

    from assistant.audio.preprocessing import ensure_16k_mono_float32, to_float32

    with wave.open(str(path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
        sr = wf.getframerate()
        pcm = to_float32(np.frombuffer(raw, dtype=np.int16))
    return verifier.embed(ensure_16k_mono_float32(pcm, sr), 16000)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--negatives", nargs="*", default=[], help="WAV de otras personas")
    parser.add_argument("--noise", action="store_true", default=True)
    args = parser.parse_args(argv)

    cfg = load_config()
    directory = cfg.path("speaker.enrollment_dir")
    profile = SpeakerProfile.load(directory)
    if profile is None or len(profile.embeddings) < 3:
        print("Primero ejecuta python -m assistant.enroll")
        return 2

    positives = pairwise_positive_scores(profile.embeddings)
    negatives: list[np.ndarray] = []
    if args.negatives:
        from assistant.speaker.ecapa import EcapaSpeakerVerifier

        verifier = EcapaSpeakerVerifier(directory, enabled=False)
        for p in args.negatives:
            negatives.append(_load_wav_embed(Path(p), verifier))
    noise = random_noise_embeddings(n=24, dim=profile.centroid.size)
    neg_scores = scores_against(profile.embeddings, (negatives or []) + noise)
    report = approximate_eer(positives, neg_scores)
    profile.threshold = report.threshold
    profile.calibration = {
        "threshold": report.threshold,
        "eer": report.eer,
        "far": report.far,
        "frr": report.frr,
        "positive_mean": report.positive_mean,
        "negative_mean": report.negative_mean,
        "n_positive": report.n_positive,
        "n_negative": report.n_negative,
        "note": "Filtro del asistente, no biometría bancaria.",
    }
    profile.save(directory)

    overlay = {}
    if USER_CONFIG_PATH.exists():
        overlay = yaml.safe_load(USER_CONFIG_PATH.read_text(encoding="utf-8")) or {}
    overlay.setdefault("speaker", {})
    overlay["speaker"]["threshold"] = report.threshold
    USER_CONFIG_PATH.write_text(yaml.safe_dump(overlay, sort_keys=False, allow_unicode=True), encoding="utf-8")

    print("=== Calibración speaker ===")
    print(f"positivos: mean={report.positive_mean:.3f} min={report.positive_min:.3f} n={report.n_positive}")
    print(f"negativos: mean={report.negative_mean:.3f} max={report.negative_max:.3f} n={report.n_negative}")
    print(f"FAR={report.far:.3f}  FRR={report.frr:.3f}  EER≈{report.eer:.3f}")
    print(f"threshold={report.threshold:.3f}  (guardado en {USER_CONFIG_PATH})")
    print("Limitaciones: replay por parlantes, voz cansada y ruido fuerte degradan el score.")
    print("Nunca autorices transferencias solo con este umbral.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
