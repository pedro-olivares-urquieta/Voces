"""Máquina de estados explícita. Nada de booleanos sueltos is_speaking/is_recording."""

from __future__ import annotations

import threading
from collections.abc import Callable
from enum import Enum

from assistant.logging_setup import log_event


class AssistantState(str, Enum):
    IDLE = "IDLE"
    LISTENING = "LISTENING"
    RECORDING = "RECORDING"
    ENDPOINTING = "ENDPOINTING"
    VERIFYING = "VERIFYING"
    TRANSCRIBING = "TRANSCRIBING"
    THINKING = "THINKING"
    SYNTHESIZING = "SYNTHESIZING"
    SPEAKING = "SPEAKING"
    INTERRUPTED = "INTERRUPTED"
    ERROR = "ERROR"


ALLOWED: dict[AssistantState, frozenset[AssistantState]] = {
    AssistantState.IDLE: frozenset({AssistantState.LISTENING, AssistantState.ERROR}),
    AssistantState.LISTENING: frozenset(
        {
            AssistantState.RECORDING,
            AssistantState.IDLE,
            AssistantState.ERROR,
        }
    ),
    AssistantState.RECORDING: frozenset(
        {
            AssistantState.ENDPOINTING,
            AssistantState.LISTENING,
            AssistantState.INTERRUPTED,
            AssistantState.ERROR,
            AssistantState.IDLE,
        }
    ),
    AssistantState.ENDPOINTING: frozenset(
        {
            AssistantState.VERIFYING,
            AssistantState.TRANSCRIBING,
            AssistantState.LISTENING,
            AssistantState.ERROR,
        }
    ),
    AssistantState.VERIFYING: frozenset(
        {
            AssistantState.TRANSCRIBING,
            AssistantState.LISTENING,
            AssistantState.ERROR,
        }
    ),
    AssistantState.TRANSCRIBING: frozenset(
        {
            AssistantState.THINKING,
            AssistantState.LISTENING,
            AssistantState.ERROR,
        }
    ),
    AssistantState.THINKING: frozenset(
        {
            AssistantState.SYNTHESIZING,
            AssistantState.SPEAKING,
            AssistantState.LISTENING,
            AssistantState.INTERRUPTED,
            AssistantState.ERROR,
        }
    ),
    AssistantState.SYNTHESIZING: frozenset(
        {
            AssistantState.SPEAKING,
            AssistantState.THINKING,
            AssistantState.INTERRUPTED,
            AssistantState.LISTENING,
            AssistantState.ERROR,
        }
    ),
    AssistantState.SPEAKING: frozenset(
        {
            AssistantState.LISTENING,
            AssistantState.INTERRUPTED,
            AssistantState.SYNTHESIZING,
            AssistantState.IDLE,
            AssistantState.ERROR,
        }
    ),
    AssistantState.INTERRUPTED: frozenset(
        {
            AssistantState.LISTENING,
            AssistantState.RECORDING,
            AssistantState.ERROR,
        }
    ),
    AssistantState.ERROR: frozenset({AssistantState.LISTENING, AssistantState.IDLE}),
}

Listener = Callable[[AssistantState, AssistantState], None]


class IllegalTransition(RuntimeError):
    pass


class StateMachine:
    def __init__(self, initial: AssistantState = AssistantState.IDLE) -> None:
        self._state = initial
        self._lock = threading.RLock()
        self._listeners: list[Listener] = []
        self.history: list[tuple[AssistantState, AssistantState]] = []

    @property
    def state(self) -> AssistantState:
        with self._lock:
            return self._state

    def on_change(self, listener: Listener) -> None:
        self._listeners.append(listener)

    def can(self, target: AssistantState) -> bool:
        with self._lock:
            return target in ALLOWED[self._state]

    def transition(self, target: AssistantState, *, force: bool = False) -> AssistantState:
        with self._lock:
            current = self._state
            if current == target:
                return current
            if not force and target not in ALLOWED[current]:
                raise IllegalTransition(f"{current.value} → {target.value} no está permitido")
            self._state = target
            self.history.append((current, target))
        log_event(f"{current.value} → {target.value}")
        for listener in list(self._listeners):
            listener(current, target)
        return target

    def in_half_duplex_block(self) -> bool:
        """Durante THINKING/TTS/SPEAKING el micrófono no genera turnos (half-duplex)."""
        return self.state in {
            AssistantState.VERIFYING,
            AssistantState.TRANSCRIBING,
            AssistantState.THINKING,
            AssistantState.SYNTHESIZING,
            AssistantState.SPEAKING,
        }

    def reset_to_listening(self) -> None:
        with self._lock:
            if self._state == AssistantState.LISTENING:
                return
        try:
            self.transition(AssistantState.LISTENING)
        except IllegalTransition:
            self.transition(AssistantState.IDLE, force=True)
            self.transition(AssistantState.LISTENING)
