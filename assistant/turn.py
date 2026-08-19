"""Identidad y cancelación de cada turno conversacional."""

from __future__ import annotations

import itertools
import threading
import time
from dataclasses import dataclass, field

from assistant.errors import TurnCancelled

_ids = itertools.count(1)


@dataclass
class TurnContext:
    turn_id: int
    created_at: float = field(default_factory=time.monotonic)
    cancelled: threading.Event = field(default_factory=threading.Event)

    @classmethod
    def new(cls) -> "TurnContext":
        return cls(turn_id=next(_ids))

    def cancel(self) -> None:
        self.cancelled.set()

    @property
    def is_cancelled(self) -> bool:
        return self.cancelled.is_set()

    def check(self) -> None:
        if self.cancelled.is_set():
            raise TurnCancelled(self.turn_id)


class TurnRegistry:
    """Solo el turno vigente puede emitir TTS o escribir en el LLM."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._current: TurnContext | None = None

    def begin(self) -> TurnContext:
        turn = TurnContext.new()
        with self._lock:
            if self._current is not None:
                self._current.cancel()
            self._current = turn
        return turn

    def current(self) -> TurnContext | None:
        with self._lock:
            return self._current

    def is_active(self, turn: TurnContext) -> bool:
        with self._lock:
            return self._current is not None and self._current.turn_id == turn.turn_id and not turn.is_cancelled

    def cancel_current(self) -> int | None:
        with self._lock:
            if self._current is None:
                return None
            self._current.cancel()
            return self._current.turn_id
