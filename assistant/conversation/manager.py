"""Memoria de corto plazo + resumen. No envía el historial infinito al LLM."""

from __future__ import annotations

from pathlib import Path

from assistant.config import AppConfig, load_text_file
from assistant.conversation.storage import ConversationStore, StoredTurn
from assistant.interfaces import LocalLLMProvider
from assistant.logging_setup import get_logger


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class ConversationManager:
    def __init__(self, cfg: AppConfig, store: ConversationStore | None = None) -> None:
        self.cfg = cfg
        self.store = store
        self.conversation_id: str | None = None
        prompt_path = cfg.path("paths.system_prompt")
        raw_prompt = load_text_file(prompt_path)
        name = str(cfg.get("app.name", "Nova"))
        self.system_prompt = raw_prompt.replace("{assistant_name}", name).strip()
        self.messages: list[dict[str, str]] = [{"role": "system", "content": self.system_prompt}]
        self.summary = ""
        self.token_budget = int(cfg.get("conversation.token_budget", 2800))
        self.keep_last = int(cfg.get("conversation.keep_last_turns", 8))
        if cfg.get("conversation.persist", True) and store is not None:
            existing = store.latest_conversation()
            if existing:
                self.conversation_id = existing
                restored = store.load_messages(existing)
                self.messages.extend(restored)
                self._maybe_summarize(llm=None)
            else:
                self.conversation_id = store.new_conversation()
        elif store is not None:
            self.conversation_id = store.new_conversation()

    def clear(self) -> None:
        self.messages = [{"role": "system", "content": self.system_prompt}]
        self.summary = ""
        if self.store is not None:
            self.conversation_id = self.store.new_conversation()

    def add_user(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})

    def add_assistant(self, text: str) -> None:
        self.messages.append({"role": "assistant", "content": text})

    def persist_turn(self, stored: StoredTurn) -> None:
        if self.store is None or self.conversation_id is None:
            return
        if not self.cfg.get("privacy.save_conversations", True):
            return
        if not self.cfg.get("privacy.save_transcripts", True):
            stored = StoredTurn(
                raw_transcript="",
                normalized_transcript="",
                assistant_text=stored.assistant_text if self.cfg.get("privacy.save_conversations") else "",
                speaker_score=stored.speaker_score,
                asr_ms=stored.asr_ms,
                llm_ms=stored.llm_ms,
                tts_ms=stored.tts_ms,
                total_ms=stored.total_ms,
                profile=stored.profile,
                asr_model=stored.asr_model,
                llm_model=stored.llm_model,
                tts_voice=stored.tts_voice,
            )
        self.store.append_turn(self.conversation_id, stored)

    def prompt_messages(self) -> list[dict[str, str]]:
        msgs = [self.messages[0]]
        if self.summary:
            msgs.append(
                {
                    "role": "system",
                    "content": f"Resumen de la conversación anterior: {self.summary}",
                }
            )
        msgs.extend(self.messages[1:])
        return msgs

    def _token_count(self) -> int:
        return sum(estimate_tokens(m.get("content") or "") for m in self.prompt_messages())

    def _maybe_summarize(self, llm: LocalLLMProvider | None) -> None:
        if self._token_count() <= self.token_budget:
            return
        # Conservar system + últimos keep_last*2 mensajes (user+assistant).
        tail_n = max(2, self.keep_last * 2)
        head = self.messages[1:-tail_n] if len(self.messages) > tail_n + 1 else []
        if not head:
            return
        blob = "\n".join(f"{m['role']}: {m['content']}" for m in head)
        summary = self.summary
        if llm is not None and llm.available():
            try:
                pieces: list[str] = []
                prompt = [
                    {
                        "role": "system",
                        "content": "Resume en español latinoamericano, 4 a 8 oraciones, hechos y preferencias. Sin markdown.",
                    },
                    {"role": "user", "content": f"{summary}\n{blob}" if summary else blob},
                ]
                for delta in llm.chat(prompt):
                    if delta.text:
                        pieces.append(delta.text)
                summary = "".join(pieces).strip() or summary
            except Exception:
                get_logger().warning("falló el resumen LLM; se usará recorte extractivo")
        if not summary:
            summary = blob[-1200:]
        self.summary = summary
        self.messages = [self.messages[0], *self.messages[-tail_n:]]

    def compact(self, llm: LocalLLMProvider | None = None) -> None:
        self._maybe_summarize(llm)
