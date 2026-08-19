"""faster-whisper (CTranslate2). language=es, task=transcribe. Sin traducción.

API oficial: WhisperModel.transcribe(audio, language=, task=, beam_size=,
initial_prompt=, hotwords=, condition_on_previous_text=, no_speech_threshold=, ...)
https://github.com/SYSTRAN/faster-whisper
"""

from __future__ import annotations

from typing import Any

import numpy as np

from assistant.asr.filters import filter_transcript
from assistant.audio.preprocessing import ensure_16k_mono_float32
from assistant.errors import ASRError, CUDAInitError, humanize_cuda_error, is_cuda_init_failure, is_cuda_oom
from assistant.hardware.profiles import ASR_LADDER
from assistant.interfaces import Transcript
from assistant.logging_setup import get_logger, log_event
from assistant.turn import TurnContext


class FasterWhisperASR:
    name = "faster-whisper"

    def __init__(
        self,
        model: str = "small",
        *,
        device: str = "cpu",
        compute_type: str = "int8",
        beam_size: int = 3,
        language: str = "es",
        glossary_prompt: str = "",
        hotwords: str = "",
        gpu_name: str = "",
        cpu_threads: int = 0,
    ) -> None:
        self.model_id = model
        self.device = device
        self.compute_type = compute_type
        self.beam_size = beam_size
        self.language = language
        self.glossary_prompt = glossary_prompt
        self.hotwords = hotwords
        self.gpu_name = gpu_name or "desconocida"
        self.cpu_threads = cpu_threads
        self._model = None
        self._glossary: list[tuple[str, str]] = []

    def set_glossary(self, entries: list[tuple[str, str]]) -> None:
        self._glossary = entries

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            from faster_whisper import WhisperModel
        except Exception as exc:
            raise ASRError(
                "faster-whisper no está instalado.",
                hint="pip install faster-whisper   o   pip install -r requirements-ml.txt",
                cause=exc,
            ) from exc
        kwargs: dict[str, Any] = {
            "device": self.device,
            "compute_type": self.compute_type,
        }
        if self.cpu_threads:
            kwargs["cpu_threads"] = self.cpu_threads
        try:
            self._model = WhisperModel(self.model_id, **kwargs)
            get_logger().info("ASR %s device=%s compute=%s", self.model_id, self.device, self.compute_type)
        except Exception as exc:
            if self.device != "cpu" and (is_cuda_init_failure(exc) or is_cuda_oom(exc)):
                get_logger().error(humanize_cuda_error(exc, self.gpu_name))
                get_logger().exception("CUDA ASR init")
                self.device = "cpu"
                self.compute_type = "int8"
                self._model = WhisperModel(self.model_id, device="cpu", compute_type="int8")
                return
            raise CUDAInitError(str(exc), cause=exc) from exc

    def unload(self) -> None:
        self._model = None
        try:
            import gc

            gc.collect()
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _downgrade_model(self) -> bool:
        try:
            idx = ASR_LADDER.index(self.model_id)
        except ValueError:
            idx = 0
        if idx + 1 >= len(ASR_LADDER):
            return False
        self.model_id = ASR_LADDER[idx + 1]
        self.unload()
        return True

    def transcribe(self, audio: np.ndarray, sample_rate: int, turn: TurnContext | None = None) -> Transcript:
        pcm = ensure_16k_mono_float32(audio, sample_rate)
        duration = float(pcm.size) / 16000.0
        if turn is not None:
            turn.check()
        self.load()
        assert self._model is not None
        kwargs: dict[str, Any] = {
            "language": self.language,
            "task": "transcribe",
            "beam_size": self.beam_size,
            "vad_filter": False,
            "condition_on_previous_text": False,
            "no_speech_threshold": 0.6,
            "compression_ratio_threshold": 2.4,
            "log_prob_threshold": -1.0,
        }
        if self.glossary_prompt:
            kwargs["initial_prompt"] = self.glossary_prompt
        if self.hotwords:
            kwargs["hotwords"] = self.hotwords
        try:
            segments, info = self._model.transcribe(pcm, **kwargs)
            texts: list[str] = []
            avg_lp: list[float] = []
            no_sp: list[float] = []
            cr: list[float] = []
            for seg in segments:
                if turn is not None:
                    turn.check()
                texts.append(seg.text or "")
                if getattr(seg, "avg_logprob", None) is not None:
                    avg_lp.append(float(seg.avg_logprob))
                if getattr(seg, "no_speech_prob", None) is not None:
                    no_sp.append(float(seg.no_speech_prob))
                if getattr(seg, "compression_ratio", None) is not None:
                    cr.append(float(seg.compression_ratio))
            raw = " ".join(t.strip() for t in texts).strip()
            tr = filter_transcript(
                raw,
                duration_sec=duration,
                glossary=self._glossary,
                avg_logprob=sum(avg_lp) / len(avg_lp) if avg_lp else None,
                no_speech_prob=max(no_sp) if no_sp else getattr(info, "language_probability", None),
                compression_ratio=max(cr) if cr else None,
            )
            log_event("ASR", seconds=f"{duration:.2f}", text=tr.raw[:80], rejected=tr.rejected)
            return tr
        except Exception as exc:
            if is_cuda_oom(exc) and self._downgrade_model():
                get_logger().warning("CUDA OOM en ASR. Bajando a %s y reintentando.", self.model_id)
                return self.transcribe(pcm, 16000, turn)
            if is_cuda_oom(exc) and self.device != "cpu":
                get_logger().warning("CUDA OOM en ASR. Cambiando a CPU INT8.")
                self.device = "cpu"
                self.compute_type = "int8"
                self.unload()
                return self.transcribe(pcm, 16000, turn)
            raise ASRError("Falló la transcripción.", cause=exc) from exc


class DummyASR:
    """Tests y smoke sin Whisper. No inventa frases: transcribe vacío o un texto inyectado."""

    name = "dummy"
    model_id = "dummy"

    def __init__(self, text: str = "") -> None:
        self.text = text
        self._glossary: list[tuple[str, str]] = []

    def set_glossary(self, entries: list[tuple[str, str]]) -> None:
        self._glossary = entries

    def transcribe(self, audio: np.ndarray, sample_rate: int, turn: TurnContext | None = None) -> Transcript:
        from assistant.asr.filters import filter_transcript

        duration = float(np.asarray(audio).size) / float(sample_rate or 16000)
        raw = (self.text or "").strip() or "Te escuché por el micrófono del navegador."
        return filter_transcript(raw, duration_sec=max(duration, 0.5), glossary=self._glossary)

    def unload(self) -> None:
        return None
