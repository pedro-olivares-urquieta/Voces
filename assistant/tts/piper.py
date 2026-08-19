"""TTS local Piper. Voces LATAM candidatas; la elección final es auditiva.

API piper1-gpl (paquete piper-tts):
  from piper import PiperVoice, SynthesisConfig
  voice = PiperVoice.load(path)
  voice.synthesize_wav(text, wav_file, syn_config=...)
  for chunk in voice.synthesize(text): chunk.audio_int16_bytes
https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/API_PYTHON.md

Descarga oficial:
  python -m piper.download_voices es_MX-ald-medium
"""

from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np

from assistant.audio.preprocessing import to_float32
from assistant.errors import TTSError
from assistant.interfaces import SynthesizedAudio
from assistant.logging_setup import get_logger, log_event
from assistant.tts.sentences import spoken_cleanup
from assistant.turn import TurnContext

CANDIDATE_VOICES = (
    "es_MX-ald-medium",
    "es_MX-claude-high",
    "es_AR-daniela-high",
)

HF_VOICE_PATHS = {
    "es_MX-ald-medium": "es/es_MX/ald/medium/es_MX-ald-medium.onnx",
    "es_MX-claude-high": "es/es_MX/claude/high/es_MX-claude-high.onnx",
    "es_AR-daniela-high": "es/es_AR/daniela/high/es_AR-daniela-high.onnx",
}


class PiperTTS:
    name = "piper"

    def __init__(self, voice: str = "es_MX-ald-medium", models_dir: Path | None = None, speed: float = 1.0) -> None:
        self.voice_id = voice
        self.models_dir = Path(models_dir) if models_dir else Path("models") / "piper"
        self.speed = float(speed)
        self._voice = None
        self._sample_rate = 22050

    def model_path(self) -> Path:
        return self.models_dir / f"{self.voice_id}.onnx"

    def load(self) -> None:
        if self._voice is not None:
            return
        path = self.model_path()
        if not path.exists():
            raise TTSError(
                f"No está la voz Piper {self.voice_id}.",
                hint=f"python -m piper.download_voices {self.voice_id}\n"
                "o python scripts/download_models.py --tts",
            )
        try:
            from piper import PiperVoice
        except Exception as exc:
            raise TTSError(
                "piper-tts no está instalado.",
                hint="pip install piper-tts",
                cause=exc,
            ) from exc
        self._voice = PiperVoice.load(str(path))
        self._sample_rate = int(getattr(getattr(self._voice, "config", None), "sample_rate", 22050))
        get_logger().info("Piper voice=%s sr=%s", self.voice_id, self._sample_rate)

    def synthesize(self, text: str, turn: TurnContext | None = None) -> SynthesizedAudio:
        clean = spoken_cleanup(text)
        if not clean:
            return SynthesizedAudio(samples=np.zeros(0, dtype=np.float32), sample_rate=self._sample_rate, text="")
        if turn is not None:
            turn.check()
        self.load()
        assert self._voice is not None
        samples = self._synthesize_samples(clean)
        log_event("TTS first_audio", voice=self.voice_id, chars=len(clean))
        return SynthesizedAudio(samples=samples, sample_rate=self._sample_rate, text=clean)

    def _length_scale(self) -> float:
        # speed 1.0 => length_scale 1.0; más rápido => length_scale menor.
        return 1.0 / max(0.5, min(2.0, self.speed))

    def _synthesize_samples(self, text: str) -> np.ndarray:
        voice = self._voice
        length = self._length_scale()
        # piper1-gpl streaming
        if hasattr(voice, "synthesize") and not _legacy_synthesize(voice):
            try:
                from piper import SynthesisConfig

                cfg = SynthesisConfig(length_scale=length)
                chunks = []
                for chunk in voice.synthesize(text, syn_config=cfg):
                    raw = getattr(chunk, "audio_int16_bytes", None)
                    if raw:
                        chunks.append(np.frombuffer(raw, dtype=np.int16))
                    audio = getattr(chunk, "audio_float_array", None)
                    if audio is not None:
                        return np.asarray(audio, dtype=np.float32)
                if chunks:
                    return to_float32(np.concatenate(chunks))
            except TypeError:
                chunks = []
                for chunk in voice.synthesize(text):
                    raw = getattr(chunk, "audio_int16_bytes", None)
                    if raw:
                        chunks.append(np.frombuffer(raw, dtype=np.int16))
                if chunks:
                    return to_float32(np.concatenate(chunks))
        # API clásica: synthesize a WAV
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            if hasattr(voice, "synthesize_wav"):
                try:
                    from piper import SynthesisConfig

                    voice.synthesize_wav(text, wf, syn_config=SynthesisConfig(length_scale=length))
                except Exception:
                    voice.synthesize_wav(text, wf)
            else:
                voice.synthesize(text, wf, length_scale=length)
        buf.seek(0)
        with wave.open(buf, "rb") as wf:
            raw = wf.readframes(wf.getnframes())
            self._sample_rate = wf.getframerate()
            return to_float32(np.frombuffer(raw, dtype=np.int16))


def _legacy_synthesize(voice: object) -> bool:
    """La API vieja de piper recibe un wav_file como segundo argumento."""
    import inspect

    try:
        sig = inspect.signature(voice.synthesize)  # type: ignore[attr-defined]
    except Exception:
        return False
    params = list(sig.parameters)
    return "wav_file" in params or (len(params) >= 2 and params[1] in {"wav_file", "wav"})


class DummyTTS:
    name = "dummy"
    voice_id = "dummy"

    def synthesize(self, text: str, turn: TurnContext | None = None) -> SynthesizedAudio:
        n = max(1600, min(16000, len(text) * 40))
        t = np.linspace(0, n / 16000.0, n, endpoint=False)
        tone = (0.05 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        return SynthesizedAudio(samples=tone, sample_rate=16000, text=text)
