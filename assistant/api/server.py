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
        }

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
    elif action == "speaker_device":
        cfg.set("audio.output", msg.get("value", "auto"))


def serve(cfg: AppConfig | None = None) -> int:
    import uvicorn

    cfg = cfg or load_config()
    setup_logging(str(cfg.get("app.log_level", "INFO")))
    rt = build_runtime(cfg)
    pipe = VoicePipeline(rt)
    app = create_app(cfg, pipe)
    host = str(cfg.get("ui.host", "127.0.0.1"))
    port = int(cfg.get("ui.port", 8765))
    print(f"UI local: http://{host}:{port}", flush=True)
    uvicorn.run(app, host=host, port=port, log_level="warning")
    return 0


def main() -> int:
    return serve()


if __name__ == "__main__":
    raise SystemExit(main())
