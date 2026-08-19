"""Errores con mensajes humanos. El traceback completo va al log."""

from __future__ import annotations


class VocesError(Exception):
    def __init__(self, message: str, *, hint: str = "", cause: BaseException | None = None) -> None:
        super().__init__(message)
        self.hint = hint
        self.cause = cause

    def human(self) -> str:
        parts = [str(self)]
        if self.hint:
            parts.append(self.hint)
        return "\n".join(parts)


class DeviceError(VocesError):
    pass


class ModelLoadError(VocesError):
    pass


class CUDAInitError(ModelLoadError):
    pass


class LLMUnavailable(VocesError):
    pass


class ASRError(VocesError):
    pass


class TTSError(VocesError):
    pass


class TurnCancelled(VocesError):
    def __init__(self, turn_id: int) -> None:
        super().__init__(f"Turno {turn_id} cancelado")
        self.turn_id = turn_id


def is_cuda_oom(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    needles = (
        "out of memory",
        "cuda oom",
        "cublas_status_alloc_failed",
        "hip out of memory",
        "cudnn_status_alloc_failed",
    )
    return any(n in text for n in needles)


def is_cuda_init_failure(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    needles = (
        "cublas",
        "cudnn",
        "cuda",
        "nvcuda",
        "libcudart",
        "invalid device ordinal",
        "no cuda-capable",
        "ctranslate2",
    )
    return any(n in text for n in needles) and ("dll" in text or "cannot" in text or "fail" in text or "error" in text)


def humanize_cuda_error(exc: BaseException, gpu_name: str = "desconocida") -> str:
    return (
        "CUDA backend de faster-whisper no pudo inicializarse.\n"
        f"GPU detectada: {gpu_name}\n"
        "Posible incompatibilidad de CTranslate2/CUDA.\n"
        "Ejecuta: python -m assistant.doctor\n"
        "Mientras tanto se activará CPU INT8."
    )
