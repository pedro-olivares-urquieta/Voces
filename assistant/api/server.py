"""UI web: el micrófono y los parlantes son los de TU PC (navegador)."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from assistant.config import PROJECT_ROOT, AppConfig, load_config
from assistant.logging_setup import setup_logging
from assistant.pipeline import VoicePipeline
from assistant.runtime import build_runtime

WEB_DIR = PROJECT_ROOT / "web"


class _NoStoreUI(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        response = await call_next(request)
        path = request.url.path
        if path == "/" or path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store"
        return response


def _bind_pipeline_events(app: FastAPI) -> None:
    """Un solo listener. El WS no debe registrar otro (triplicaba las burbujas)."""
    if getattr(app.state, "events_bound", False):
        return
    pipe: VoicePipeline | None = app.state.pipeline
    if pipe is None:
        return
    loop = asyncio.get_running_loop()

    def forward(event: str, payload: dict[str, Any]) -> None:
        message = json.dumps({"type": event, **payload}, ensure_ascii=False, default=str)
        asyncio.run_coroutine_threadsafe(_broadcast(app, message), loop)

    pipe.on_event(forward)
    sink = getattr(getattr(pipe, "rt", None), "sink", None)
    bind = getattr(sink, "bind", None)
    if callable(bind):
        bind(pipe.emit)
    app.state.events_bound = True


def create_app(cfg: AppConfig | None = None, pipeline: VoicePipeline | None = None) -> FastAPI:
    cfg = cfg or load_config()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        _bind_pipeline_events(app)
        yield

    app = FastAPI(title="Voces", docs_url=None, redoc_url=None, lifespan=lifespan)
    app.add_middleware(_NoStoreUI)
    app.state.cfg = cfg
    app.state.pipeline = pipeline
    app.state.clients: list[WebSocket] = []
    app.state.dummy = False
    app.state.events_bound = False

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
            "audio": "browser",
        }

    @app.post("/api/simulate")
    async def simulate(payload: dict[str, Any]) -> dict[str, Any]:
        pipe: VoicePipeline | None = app.state.pipeline
        if pipe is None:
            return {"ok": False, "error": "pipeline no inicializado"}
        if not pipe.running.is_set():
            pipe.start()
        text = str(payload.get("text") or "").strip()
        if not text:
            return {"ok": False, "error": "texto vacío"}
        answer = await asyncio.to_thread(pipe.process_text, text)
        return {"ok": True, "text": text, "answer": answer}

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        app.state.clients.append(ws)
        try:
            while True:
                message = await ws.receive()
                if message.get("type") == "websocket.disconnect":
                    break
                data = message.get("bytes")
                if data:
                    await _handle_pcm(app, data)
                    continue
                text = message.get("text")
                if text:
                    await _handle_command(app, json.loads(text))
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            if ws in app.state.clients:
                app.state.clients.remove(ws)

    return app


async def _handle_pcm(app: FastAPI, data: bytes) -> None:
    # En demo sin Whisper el PCM no se transcribe: se ignora (el navegador manda el texto).
    if getattr(app.state, "dummy", False):
        return
    pipe: VoicePipeline | None = app.state.pipeline
    if pipe is None:
        return
    if not pipe.running.is_set():
        pipe.start()
    src = pipe.rt.source
    push = getattr(src, "push", None)
    if not callable(push):
        return
    pcm = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
    await asyncio.to_thread(push, pcm, 16000)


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
    elif action == "playback_done" and pipe is not None:
        done = getattr(getattr(pipe.rt, "sink", None), "notify_client_done", None)
        if callable(done):
            done()
    elif action == "simulate" and pipe is not None:
        if not pipe.running.is_set():
            pipe.start()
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

    from assistant.audio.capture import PushAudioSource
    from assistant.audio.playback import BrowserSink

    cfg = cfg or load_config()
    setup_logging(str(cfg.get("app.log_level", "INFO")))
    source = PushAudioSource()
    sink = BrowserSink(await_client=True)
    rt = build_runtime(cfg, source=source, sink=sink, force_dummy=dummy)
    pipe = VoicePipeline(rt)
    sink.bind(pipe.emit)
    pipe.start()
    app = create_app(cfg, pipe)
    app.state.dummy = dummy
    bind_host = host or "0.0.0.0"
    bind_port = port if port is not None else int(cfg.get("ui.port", 8765))
    print(f"UI web: http://127.0.0.1:{bind_port}  (mic/parlantes = tu navegador)", flush=True)
    print(f"bind {bind_host}:{bind_port}  dummy={dummy}", flush=True)
    uvicorn.run(
        app,
        host=bind_host,
        port=bind_port,
        log_level="warning",
        proxy_headers=True,
        forwarded_allow_ips="*",
    )
    return 0


def main() -> int:
    return serve()


if __name__ == "__main__":
    raise SystemExit(main())
