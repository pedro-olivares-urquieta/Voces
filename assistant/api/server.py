"""UI local FastAPI + WebSocket. Solo 127.0.0.1. Sin telemetría."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from assistant.config import PROJECT_ROOT, AppConfig, load_config
from assistant.logging_setup import setup_logging
from assistant.pipeline import VoicePipeline
from assistant.runtime import build_runtime

WEB_DIR = PROJECT_ROOT / "web"


def create_app(cfg: AppConfig | None = None, pipeline: VoicePipeline | None = None) -> FastAPI:
    cfg = cfg or load_config()
    app = FastAPI(title="Voces", docs_url=None, redoc_url=None)
    app.state.cfg = cfg
    app.state.pipeline = pipeline
    app.state.clients: list[WebSocket] = []

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/api/status")
    async def status() -> dict[str, Any]:
        pipe: VoicePipeline | None = app.state.pipeline
        cfg_now: AppConfig = app.state.cfg
        hw = getattr(getattr(pipe, "rt", None), "hardware", None)
        return {
            "state": pipe.sm.state.value if pipe else "IDLE",
            "profile": cfg_now.get("profile"),
            "speaker_enabled": cfg_now.get("speaker.enabled"),
            "debug": cfg_now.get("app.debug"),
            "asr": getattr(getattr(pipe, "rt", None), "asr", None) and getattr(pipe.rt.asr, "model_id", None),
            "llm": getattr(getattr(pipe, "rt", None), "llm", None) and getattr(pipe.rt.llm, "model_id", None),
            "tts": getattr(getattr(pipe, "rt", None), "tts", None) and getattr(pipe.rt.tts, "voice_id", None),
            "vram_gb": None if hw is None else hw.vram_total_gb,
            "gpu": None if hw is None else hw.gpu_name,
            "offline": cfg_now.is_offline(),
            "dummy": bool(getattr(app.state, "dummy", False)),
        }

    @app.post("/api/simulate")
    async def simulate(payload: dict[str, Any]) -> dict[str, Any]:
        pipe: VoicePipeline | None = app.state.pipeline
        if pipe is None:
            return {"ok": False, "error": "pipeline no inicializado"}
        text = str(payload.get("text") or "").strip()
        if not text:
            return {"ok": False, "error": "texto vacío"}
        answer = await asyncio.to_thread(pipe.process_text, text)
        return {"ok": True, "text": text, "answer": answer}

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        app.state.clients.append(ws)
        loop = asyncio.get_running_loop()

        def forward(event: str, payload: dict[str, Any]) -> None:
            message = json.dumps({"type": event, **payload}, ensure_ascii=False, default=str)
            asyncio.run_coroutine_threadsafe(_broadcast(app, message), loop)

        pipe: VoicePipeline | None = app.state.pipeline
        if pipe is not None:
            pipe.on_event(forward)
        try:
            while True:
                raw = await ws.receive_text()
                await _handle_command(app, json.loads(raw))
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            if ws in app.state.clients:
                app.state.clients.remove(ws)

    return app


async def _broadcast(app: FastAPI, message: str) -> None:
    living = []
    for ws in list(app.state.clients):
        try:
            await ws.send_text(message)
            living.append(ws)
        except Exception:
            pass
    app.state.clients = living


async def _handle_command(app: FastAPI, msg: dict[str, Any]) -> None:
    action = msg.get("action")
    pipe: VoicePipeline | None = app.state.pipeline
    cfg: AppConfig = app.state.cfg
    if action == "start" and pipe is not None:
        pipe.start()
    elif action == "stop" and pipe is not None:
        pipe.stop()
    elif action == "mute" and pipe is not None:
        pipe.set_muted(bool(msg.get("value", True)))
    elif action == "clear" and pipe is not None:
        pipe.rt.conversation.clear()
    elif action == "speaker" and pipe is not None:
        enabled = bool(msg.get("value", False))
        cfg.set("speaker.enabled", enabled)
        pipe.rt.speaker.enabled = enabled
    elif action == "profile":
        cfg.set("profile", str(msg.get("value", "balanced")))
    elif action == "debug":
        cfg.set("app.debug", bool(msg.get("value", False)))
    elif action == "mic":
        cfg.set("audio.microphone", msg.get("value", "auto"))
    elif action == "simulate" and pipe is not None:
        text = str(msg.get("text") or "").strip()
        if text:
            await asyncio.to_thread(pipe.process_text, text)


def serve(
    cfg: AppConfig | None = None,
    *,
    dummy: bool = False,
    host: str | None = None,
    port: int | None = None,
) -> int:
    import uvicorn

    from assistant.audio.capture import NullAudioSource
    from assistant.audio.playback import NullSink

    cfg = cfg or load_config()
    setup_logging(str(cfg.get("app.log_level", "INFO")))
    kwargs = {}
    if dummy:
        kwargs["source"] = NullAudioSource()
        kwargs["sink"] = NullSink()
        kwargs["force_dummy"] = True
    rt = build_runtime(cfg, **kwargs)
    pipe = VoicePipeline(rt)
    app = create_app(cfg, pipe)
    app.state.dummy = dummy
    bind_host = host or str(cfg.get("ui.host", "127.0.0.1"))
    bind_port = port if port is not None else int(cfg.get("ui.port", 8765))
    print(f"UI: http://{bind_host}:{bind_port}  dummy={dummy}", flush=True)
    if dummy:
        print("Sin micrófono: escribe una frase en «Simular lo que dije» o POST /api/simulate", flush=True)
    uvicorn.run(app, host=bind_host, port=bind_port, log_level="warning")
    return 0


def main() -> int:
    return serve()


if __name__ == "__main__":
    raise SystemExit(main())
