"""LLM local vía Ollama HTTP /api/chat en localhost. Sin API keys.

Documentación: https://docs.ollama.com/api/chat
POST {host}/api/chat  {model, messages, stream, think, options, keep_alive}
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import httpx

from assistant.errors import LLMUnavailable
from assistant.interfaces import ChatDelta
from assistant.logging_setup import get_logger, log_event
from assistant.turn import TurnContext


class OllamaLLM:
    name = "ollama"

    def __init__(
        self,
        host: str = "http://127.0.0.1:11434",
        model: str = "qwen3.5:4b",
        *,
        temperature: float = 0.6,
        keep_alive: str = "10m",
        think: bool = False,
        num_ctx: int = 4096,
        fallbacks: tuple[str, ...] = (),
    ) -> None:
        self.host = host.rstrip("/")
        self.model_id = model
        self.temperature = temperature
        self.keep_alive = keep_alive
        self.think = think
        self.num_ctx = num_ctx
        self.fallbacks = fallbacks
        self._client = httpx.Client(timeout=httpx.Timeout(5.0, read=180.0))

    def available(self) -> bool:
        try:
            r = self._client.get(f"{self.host}/api/tags")
            return r.status_code == 200
        except Exception:
            return False

    def list_models(self) -> list[str]:
        try:
            r = self._client.get(f"{self.host}/api/tags")
            r.raise_for_status()
            models = r.json().get("models") or []
            return [m.get("name", "") for m in models if m.get("name")]
        except Exception:
            return []

    def resolve_model(self) -> str:
        installed = self.list_models()
        if not installed:
            return self.model_id
        candidates = (self.model_id, *self.fallbacks)
        for cand in candidates:
            for inst in installed:
                if inst == cand or inst.startswith(cand.split(":")[0]) and cand in inst:
                    self.model_id = inst
                    return inst
            for inst in installed:
                if cand.split(":")[0] in inst:
                    self.model_id = inst
                    return inst
        # Hardware más limitado: tomar el primer modelo local.
        self.model_id = installed[0]
        return self.model_id

    def chat(self, messages: list[dict], turn: TurnContext | None = None) -> Iterator[ChatDelta]:
        if not self.available():
            raise LLMUnavailable(
                "El modelo de lenguaje local no está disponible.",
                hint="Instala Ollama, ejecuta `ollama serve` y `ollama pull qwen3.5:4b`. "
                "El asistente solo habla con localhost, nunca con APIs de pago.",
            )
        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
            "stream": True,
            "keep_alive": self.keep_alive,
            "think": self.think,
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
            },
        }
        log_event("LLM request", model=self.model_id)
        first = True
        try:
            with self._client.stream("POST", f"{self.host}/api/chat", json=payload) as resp:
                if resp.status_code >= 400:
                    body = resp.read().decode("utf-8", errors="replace")
                    raise LLMUnavailable(f"Ollama respondió {resp.status_code}: {body[:200]}")
                for line in resp.iter_lines():
                    if turn is not None:
                        turn.check()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if event.get("error"):
                        raise LLMUnavailable(str(event["error"]))
                    msg = event.get("message") or {}
                    piece = msg.get("content") or ""
                    if piece:
                        if first:
                            log_event("LLM first_token")
                        yield ChatDelta(text=piece, done=False, first_token=first)
                        first = False
                    if event.get("done"):
                        yield ChatDelta(text="", done=True, first_token=False)
                        return
        except LLMUnavailable:
            raise
        except Exception as exc:
            raise LLMUnavailable("El modelo de lenguaje local no está disponible.", cause=exc) from exc


class EchoLLM:
    """Tests: responde de forma determinista sin red."""

    name = "echo"
    model_id = "echo"

    def available(self) -> bool:
        return True

    def chat(self, messages: list[dict], turn: TurnContext | None = None) -> Iterator[ChatDelta]:
        user = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                user = msg.get("content") or ""
                break
        reply = f"Sí, te escuché. Dijiste: {user}" if user else "Sí, te escucho perfectamente."
        yield ChatDelta(text=reply, done=False, first_token=True)
        yield ChatDelta(text="", done=True)
