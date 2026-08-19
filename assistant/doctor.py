"""python -m assistant.doctor  —  autodiagnóstico con mensajes humanos."""

from __future__ import annotations

import importlib
import shutil
import sys
from typing import Callable


def _ok(label: str, detail: str = "OK") -> None:
    print(f"{label:22} {detail}")


def _bad(label: str, detail: str) -> None:
    print(f"{label:22} FAIL  {detail}")


def _try(label: str, fn: Callable[[], str]) -> bool:
    try:
        _ok(label, fn())
        return True
    except Exception as exc:
        _bad(label, str(exc))
        return False


def main(argv: list[str] | None = None) -> int:
    from assistant.config import load_config
    from assistant.hardware.detect import detect_hardware
    from assistant.hardware.profiles import recommend_profile, resolve_profile, choose_vram_strategy

    cfg = load_config()
    hw = detect_hardware()
    rec = recommend_profile(hw)
    profile = resolve_profile(str(cfg.get("profile", "balanced")), hw)
    strategy = choose_vram_strategy(hw, profile, str(cfg.get("vram.strategy", "auto")))

    print("=== Voces doctor ===")
    _ok("Python", f"OK  {hw.python}")
    _ok("OS", hw.os)
    _ok("CPU", f"{hw.cpu}  cores={hw.cpu_count}")
    _ok("RAM", f"{hw.ram_available_gb:.1f} GB libres / {hw.ram_total_gb:.1f} GB")
    if hw.gpu_name:
        _ok("GPU", hw.gpu_name)
        _ok("VRAM", f"{hw.vram_free_gb or '?'} GB libres / {hw.vram_total_gb or '?'} GB")
        _ok("CUDA", "OK" if hw.cuda_available else "no disponible (se usará CPU INT8)")
        _ok("cuDNN", hw.cudnn_version or "desconocida")
        _ok("Driver", hw.driver_version or "desconocido")
    else:
        _ok("GPU", "no detectada — perfil CPU")
        _ok("CUDA", "N/A")

    def mic() -> str:
        if hw.audio_input_count <= 0:
            raise RuntimeError("ningún micrófono. python -m assistant.devices")
        return f"OK  {hw.audio_input_count} entradas"

    def spk() -> str:
        if hw.audio_output_count <= 0:
            raise RuntimeError("ningún parlante")
        return f"OK  {hw.audio_output_count} salidas"

    _try("Microphone", mic)
    _try("Speaker", spk)

    def check_mod(mod: str) -> str:
        importlib.import_module(mod)
        return "OK"

    _try("numpy", lambda: check_mod("numpy"))
    _try("sounddevice", lambda: check_mod("sounddevice"))
    silero_ok = _try("Silero VAD", lambda: check_mod("silero_vad"))
    if not silero_ok:
        _ok("Silero VAD", "fallback energía (instala silero-vad para producción)")
    _try("Speaker model", lambda: check_mod("speechbrain"))
    whisper_ok = _try("Whisper", lambda: check_mod("faster_whisper"))
    if not whisper_ok:
        print("  hint: pip install faster-whisper   Si CUDA falla: python -m assistant.doctor")
    piper_ok = _try("Piper", lambda: check_mod("piper"))

    def ollama() -> str:
        from assistant.llm.ollama import OllamaLLM

        llm = OllamaLLM(host=str(cfg.get("llm.host", "http://127.0.0.1:11434")))
        if not llm.available():
            raise RuntimeError("Ollama no responde en localhost:11434")
        models = llm.list_models()
        if not models:
            raise RuntimeError("Ollama está, pero no hay modelos. ollama pull qwen3.5:4b")
        return "OK  " + ", ".join(models[:6])

    _try("Ollama", ollama)
    _ok("FFmpeg", "OK" if shutil.which("ffmpeg") else "no requerido para el MVP")
    _ok("OFFLINE_MODE", str(cfg.is_offline()))
    print()
    print(f"Configured profile:   {cfg.get('profile')}")
    print(f"Recommended profile:  {rec.name.upper()}")
    print(f"Active profile:       {profile.name.upper()}  ({profile.description})")
    print(f"VRAM strategy:        {strategy}")
    print(f"ASR auto model:       {profile.asr_model}")
    print(f"LLM auto model:       {profile.llm_model}")
    print(f"TTS auto voice:       {profile.tts_voice}")
    print()
    print("Si CUDA falla con un traceback de cublas/DLL, no es un error incomprensible:")
    print("  CUDA backend de faster-whisper no pudo inicializarse.")
    print(f"  GPU detectada: {hw.gpu_name or 'ninguna'}")
    print("  Posible incompatibilidad de CTranslate2/CUDA.")
    print("  Mientras tanto se activará CPU INT8.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
