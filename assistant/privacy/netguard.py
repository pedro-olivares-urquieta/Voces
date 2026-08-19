"""Comprueba que OFFLINE_MODE no abre hosts distintos de localhost."""

from __future__ import annotations

import os
from urllib.parse import urlparse

BLOCKED_SUBSTRINGS = (
    "openai.com",
    "api.anthropic.com",
    "generativelanguage.googleapis.com",
    "googleapis.com",
    "azure.com",
    "amazonaws.com",
    "elevenlabs.io",
    "deepgram.com",
    "groq.com",
    "api.openai.com",
)


def is_blocked_host(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    if host in {"127.0.0.1", "localhost", "::1"}:
        return False
    return True if os.environ.get("OFFLINE_MODE", "").lower() in {"1", "true", "yes", "on"} else False


def assert_no_cloud(url: str) -> None:
    host = (urlparse(url).hostname or "").lower()
    if any(b in host for b in BLOCKED_SUBSTRINGS):
        raise RuntimeError(f"Dependencia de nube prohibida: {url}")
    if os.environ.get("OFFLINE_MODE", "").lower() in {"1", "true", "yes", "on"}:
        if host not in {"127.0.0.1", "localhost", "::1"}:
            raise RuntimeError(f"OFFLINE_MODE bloquea {url}")
