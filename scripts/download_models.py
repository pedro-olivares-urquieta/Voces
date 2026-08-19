#!/usr/bin/env python3
"""Descarga modelos gratuitos locales. No requiere API keys.

OFFLINE_MODE=true funciona DESPUÉS de esta descarga.
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIPER_DIR = ROOT / "models" / "piper"
HF = "https://huggingface.co/rhasspy/piper-voices/resolve/main"

VOICES = {
    "es_MX-ald-medium": "es/es_MX/ald/medium/es_MX-ald-medium.onnx",
    "es_MX-claude-high": "es/es_MX/claude/high/es_MX-claude-high.onnx",
    "es_AR-daniela-high": "es/es_AR/daniela/high/es_AR-daniela-high.onnx",
}


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"ya existe {dest}")
        return
    print(f"descargando {url}")
    urllib.request.urlretrieve(url, dest)


def download_piper(voices: list[str] | None = None) -> None:
    for name in voices or VOICES:
        rel = VOICES[name]
        onnx = PIPER_DIR / f"{name}.onnx"
        cfgp = PIPER_DIR / f"{name}.onnx.json"
        download(f"{HF}/{rel}", onnx)
        download(f"{HF}/{rel}.json", cfgp)
        card = rel.rsplit("/", 1)[0] + "/MODEL_CARD"
        try:
            download(f"{HF}/{card}", PIPER_DIR / f"{name}.MODEL_CARD")
        except Exception:
            print(f"  (sin MODEL_CARD remota para {name})")


def download_whisper(model: str = "small") -> None:
    try:
        from faster_whisper import WhisperModel
    except Exception as exc:
        print("faster-whisper no instalado:", exc)
        return
    print(f"precargando faster-whisper {model} ...")
    WhisperModel(model, device="cpu", compute_type="int8")
    print("OK")


def download_silero() -> None:
    try:
        from silero_vad import load_silero_vad

        load_silero_vad(onnx=True)
        print("Silero VAD OK")
    except Exception as exc:
        print("Silero VAD:", exc)


def download_ecapa() -> None:
    try:
        from speechbrain.inference.speaker import EncoderClassifier
    except Exception:
        try:
            from speechbrain.pretrained import EncoderClassifier  # type: ignore
        except Exception as exc:
            print("speechbrain no instalado:", exc)
            return
    savedir = ROOT / "models" / "ecapa"
    savedir.mkdir(parents=True, exist_ok=True)
    EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir=str(savedir))
    print("ECAPA OK")


def print_ollama() -> None:
    print(
        """
Ollama (LLM local, localhost, sin API key):
  1. Instala https://ollama.com
  2. ollama pull qwen3.5:4b
  3. Alternativas si no cabe: ollama pull qwen3.5:2b   o   qwen3.5:0.8b

Nunca uses OpenAI / Bedrock / Gemini / Azure como dependencia.
"""
    )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--tts", action="store_true")
    p.add_argument("--asr", action="store_true")
    p.add_argument("--asr-model", default="small")
    p.add_argument("--vad", action="store_true")
    p.add_argument("--speaker", action="store_true")
    p.add_argument("--all", action="store_true")
    args = p.parse_args()
    do_all = args.all or not any([args.tts, args.asr, args.vad, args.speaker])
    if do_all or args.vad:
        download_silero()
    if do_all or args.asr:
        download_whisper(args.asr_model)
    if do_all or args.tts:
        download_piper()
    if do_all or args.speaker:
        download_ecapa()
    print_ollama()
    print("Después de descargar:  OFFLINE_MODE=true python -m assistant.main")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
