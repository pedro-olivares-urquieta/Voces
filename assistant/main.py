"""python -m assistant.main  —  bucle conversacional local."""

from __future__ import annotations

import argparse
import sys
import threading
import time

from assistant.config import load_config
from assistant.logging_setup import setup_logging
from assistant.pipeline import VoicePipeline
from assistant.runtime import build_runtime


def _install_ptt_hotkey(pipeline: VoicePipeline, key_name: str) -> None:
    """F8 (u otra tecla) = mantener para hablar. Si no hay listener, Enter alterna."""

    def fallback() -> None:
        print(f"Push-to-talk: pulsa ENTER para hablar/soltar (hotkey {key_name} no disponible).", flush=True)
        down = False
        while pipeline.running.is_set():
            try:
                sys.stdin.readline()
            except Exception:
                break
            down = not down
            pipeline.set_push_to_talk(down)
            print("PTT", "ON" if down else "OFF", flush=True)

    threading.Thread(target=fallback, daemon=True).start()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Asistente de voz local (Voces / Nova)")
    parser.add_argument("--profile", choices=["fast", "balanced", "quality"], default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--ui", action="store_true", help="Abrir UI web local (FastAPI)")
    parser.add_argument("--dummy", action="store_true", help="Motores dummy (tests / sin modelos / sin mic)")
    parser.add_argument("--host", default=None, help="Host de la UI (en la nube: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--text", action="store_true", help="Chat por teclado (sin micrófono)")
    parser.add_argument("--push-to-talk", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--no-warmup", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.profile:
        cfg.set("profile", args.profile)
    if args.debug:
        cfg.set("app.debug", True)
        cfg.set("app.log_level", "DEBUG")
    if args.push_to_talk:
        cfg.set("app.push_to_talk", True)
    setup_logging(str(cfg.get("app.log_level", "INFO")))

    if args.ui:
        from assistant.api.server import serve

        return serve(cfg, dummy=args.dummy, host=args.host, port=args.port)

    print("Loading models...", flush=True)
    rt = build_runtime(cfg, force_dummy=args.dummy)
    if args.text:
        return _text_chat(rt)
    if cfg.get("app.warmup", True) and not args.no_warmup and not args.dummy:
        _warmup(rt)
    print(
        f"READY  profile={rt.profile.name}  asr={getattr(rt.asr,'model_id', '?')}  "
        f"llm={getattr(rt.llm,'model_id','?')}  tts={getattr(rt.tts,'voice_id','?')}  "
        f"vram={rt.vram_strategy}",
        flush=True,
    )
    pipeline = VoicePipeline(rt)
    if cfg.get("app.push_to_talk", False):
        _install_ptt_hotkey(pipeline, str(cfg.get("app.push_to_talk_key", "F8")))
    pipeline.start()
    print("🎤 LISTENING  — Ctrl+C para salir", flush=True)
    try:
        while True:
            time.sleep(0.25)
    except KeyboardInterrupt:
        print("\nDeteniendo...", flush=True)
        pipeline.stop()
        return 0


def _text_chat(rt) -> int:
    from assistant.pipeline import VoicePipeline

    pipe = VoicePipeline(rt)
    print("READY (chat de texto, sin micrófono). Escribe una frase. 'salir' termina.", flush=True)
    while True:
        try:
            line = input("tú> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line or line.lower() in {"salir", "exit", "quit"}:
            return 0
        answer = pipe.process_text(line)
        print(f"nova> {answer}", flush=True)


def _warmup(rt) -> None:
    import numpy as np

    silence = np.zeros(16000, dtype=np.float32)
    try:
        print("Warming VAD...", flush=True)
        rt.segmenter.vad.probability(silence[:512], 16000)
    except Exception:
        pass
    try:
        print("Warming ASR...", flush=True)
        if hasattr(rt.asr, "load"):
            rt.asr.load()
    except Exception as exc:
        print(f"ASR warmup omitido: {exc}", flush=True)
    try:
        print("Warming LLM...", flush=True)
        if rt.llm.available():
            for _ in rt.llm.chat(
                [
                    {"role": "system", "content": "Responde una sola palabra."},
                    {"role": "user", "content": "ok"},
                ]
            ):
                break
    except Exception as exc:
        print(f"LLM warmup omitido: {exc}", flush=True)
    print("Ready.", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
