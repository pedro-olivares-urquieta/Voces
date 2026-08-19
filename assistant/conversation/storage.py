"""Persistencia SQLite. No guarda audio por defecto."""

from __future__ import annotations

import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
  conversation_id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  title TEXT
);
CREATE TABLE IF NOT EXISTS turns (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  conversation_id TEXT NOT NULL,
  timestamp TEXT NOT NULL,
  raw_transcript TEXT,
  normalized_transcript TEXT,
  assistant_text TEXT,
  speaker_score REAL,
  asr_ms REAL,
  llm_ms REAL,
  tts_ms REAL,
  total_ms REAL,
  profile TEXT,
  asr_model TEXT,
  llm_model TEXT,
  tts_voice TEXT,
  FOREIGN KEY(conversation_id) REFERENCES conversations(conversation_id)
);
"""


@dataclass
class StoredTurn:
    raw_transcript: str
    normalized_transcript: str
    assistant_text: str
    speaker_score: float | None
    asr_ms: float
    llm_ms: float
    tts_ms: float
    total_ms: float
    profile: str
    asr_model: str
    llm_model: str
    tts_voice: str


class ConversationStore:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        with self._conn:
            self._conn.executescript(SCHEMA)

    def new_conversation(self) -> str:
        cid = str(uuid.uuid4())
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO conversations(conversation_id, created_at, title) VALUES (?,?,?)",
                (cid, datetime.now(timezone.utc).isoformat(), ""),
            )
        return cid

    def latest_conversation(self) -> str | None:
        cur = self._conn.execute(
            "SELECT conversation_id FROM conversations ORDER BY created_at DESC LIMIT 1"
        )
        row = cur.fetchone()
        return row[0] if row else None

    def append_turn(self, conversation_id: str, turn: StoredTurn) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """INSERT INTO turns(
                    conversation_id, timestamp, raw_transcript, normalized_transcript,
                    assistant_text, speaker_score, asr_ms, llm_ms, tts_ms, total_ms,
                    profile, asr_model, llm_model, tts_voice
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    conversation_id,
                    datetime.now(timezone.utc).isoformat(),
                    turn.raw_transcript,
                    turn.normalized_transcript,
                    turn.assistant_text,
                    turn.speaker_score,
                    turn.asr_ms,
                    turn.llm_ms,
                    turn.tts_ms,
                    turn.total_ms,
                    turn.profile,
                    turn.asr_model,
                    turn.llm_model,
                    turn.tts_voice,
                ),
            )

    def load_messages(self, conversation_id: str) -> list[dict[str, str]]:
        cur = self._conn.execute(
            "SELECT normalized_transcript, assistant_text FROM turns WHERE conversation_id=? ORDER BY id",
            (conversation_id,),
        )
        messages: list[dict[str, str]] = []
        for raw_user, assistant in cur.fetchall():
            if raw_user:
                messages.append({"role": "user", "content": raw_user})
            if assistant:
                messages.append({"role": "assistant", "content": assistant})
        return messages

    def close(self) -> None:
        self._conn.close()
