"""Logging estructurado. Nunca volcar PCM crudo."""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from typing import Any


class HumanFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created).strftime("%H:%M:%S.") + f"{int(record.msecs):03d}"
        extra = ""
        payload = getattr(record, "payload", None)
        if isinstance(payload, dict) and payload:
            bits = []
            for key, value in payload.items():
                if key in {"audio", "samples", "pcm", "waveform"}:
                    continue
                bits.append(f"{key}={value}")
            if bits:
                extra = " " + " ".join(bits)
        msg = record.getMessage()
        return f"[{ts}] {msg}{extra}"


def setup_logging(level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger("voces")
    if logger.handlers:
        logger.setLevel(getattr(logging, level.upper(), logging.INFO))
        return logger
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(HumanFormatter())
    logger.addHandler(handler)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False
    return logger


def get_logger() -> logging.Logger:
    logger = logging.getLogger("voces")
    if not logger.handlers:
        return setup_logging("INFO")
    return logger


def log_event(event: str, **payload: Any) -> None:
    get_logger().info(event, extra={"payload": payload})
