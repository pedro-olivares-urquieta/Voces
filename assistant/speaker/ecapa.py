"""SpeakerVerifier con SpeechBrain ECAPA-TDNN.

API oficial:
  from speechbrain.inference.speaker import EncoderClassifier
  classifier = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb")
  embeddings = classifier.encode_batch(signal)  # 16 kHz mono
https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb

Esto NO es autenticación biométrica bancaria. Es un filtro del asistente.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from assistant.audio.preprocessing import ensure_16k_mono_float32, peak_normalize
from assistant.interfaces import SpeakerDecision
from assistant.logging_setup import get_logger, log_event
from assistant.speaker.store import SpeakerProfile, cosine, l2_normalize


class EcapaSpeakerVerifier:
    name = "ecapa"
    HF_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"

    def __init__(
        self,
        profile_dir: Path,
        *,
        enabled: bool = False,
        threshold: float = 0.35,
        savedir: Path | None = None,
    ) -> None:
        self.profile_dir = Path(profile_dir)
        self.enabled = enabled
        self.threshold = float(threshold)
        self.savedir = Path(savedir) if savedir else Path("models") / "ecapa"
        self._classifier = None
        self.profile = SpeakerProfile.load(self.profile_dir)
        if self.profile is not None and self.profile.threshold:
            # Preferir umbral calibrado localmente.
            self.threshold = float(self.profile.threshold)

    def load(self) -> None:
        if self._classifier is not None:
            return
        try:
            from speechbrain.inference.speaker import EncoderClassifier
        except Exception:
            try:
                from speechbrain.pretrained import EncoderClassifier  # type: ignore
            except Exception as exc:
                raise RuntimeError(
                    "SpeechBrain no está instalado. pip install speechbrain torch torchaudio"
                ) from exc
        self.savedir.mkdir(parents=True, exist_ok=True)
        self._classifier = EncoderClassifier.from_hparams(
            source=self.HF_SOURCE,
            savedir=str(self.savedir),
            run_opts={"device": "cpu"},
        )
        get_logger().info("ECAPA-TDNN listo")

    def embed(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        pcm = peak_normalize(ensure_16k_mono_float32(audio, sample_rate))
        self.load()
        assert self._classifier is not None
        import torch

        wavs = torch.from_numpy(pcm).float().unsqueeze(0)
        with torch.no_grad():
            emb = self._classifier.encode_batch(wavs)
        vec = emb.squeeze().cpu().numpy().astype(np.float32)
        return l2_normalize(vec)

    def _score_vec(self, vec: np.ndarray) -> float:
        if self.profile is None:
            return 0.0
        scores = [cosine(vec, self.profile.centroid)]
        for sample in self.profile.embeddings:
            scores.append(cosine(vec, sample))
        # Robusto: promedio del centroide y el mejor match representativo.
        return 0.5 * scores[0] + 0.5 * max(scores[1:] or [scores[0]])

    def verify(self, audio: np.ndarray, sample_rate: int) -> SpeakerDecision:
        if not self.enabled:
            return SpeakerDecision(score=1.0, accepted=True, threshold=self.threshold, reason="disabled")
        if self.profile is None:
            return SpeakerDecision(
                score=0.0,
                accepted=False,
                threshold=self.threshold,
                reason="not_enrolled",
            )
        try:
            vec = self.embed(audio, sample_rate)
            score = self._score_vec(vec)
        except Exception as exc:
            get_logger().exception("speaker embed failed")
            return SpeakerDecision(score=0.0, accepted=False, threshold=self.threshold, reason=f"error:{exc}")
        accepted = score >= self.threshold
        log_event("SPEAKER", score=f"{score:.3f}", accepted=str(accepted).lower(), threshold=f"{self.threshold:.3f}")
        return SpeakerDecision(
            score=score,
            accepted=accepted,
            threshold=self.threshold,
            reason="accepted" if accepted else "unknown_speaker",
            embedding=vec,
        )


class DummySpeakerVerifier:
    name = "dummy"

    def __init__(self, enabled: bool = False, threshold: float = 0.35, score: float = 0.9) -> None:
        self.enabled = enabled
        self.threshold = threshold
        self._score = score

    def embed(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        rng = np.random.default_rng(int(np.asarray(audio).size) % 10_000)
        return rng.normal(size=192).astype(np.float32)

    def verify(self, audio: np.ndarray, sample_rate: int) -> SpeakerDecision:
        if not self.enabled:
            return SpeakerDecision(score=1.0, accepted=True, threshold=self.threshold, reason="disabled")
        accepted = self._score >= self.threshold
        return SpeakerDecision(
            score=self._score,
            accepted=accepted,
            threshold=self.threshold,
            reason="accepted" if accepted else "unknown_speaker",
        )
