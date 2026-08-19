"""Guardias de privacidad y modo offline (solo localhost)."""

from __future__ import annotations

import os
from urllib.parse import urlparse

ALLOWED_OFFLINE_HOSTS = {"127.0.0.1", "localhost", "::1"}


def assert_local_url(url: str) -> None:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_OFFLINE_HOSTS:
        raise PermissionError(
            f"OFFLINE_MODE impide contactar {url}. Solo se permite localhost/127.0.0.1."
        )


def offline_enabled() -> bool:
    return os.environ.get("OFFLINE_MODE", "").strip().lower() in {"1", "true", "yes", "on"}


def discard_audio_if_needed(save_audio: bool, *arrays: object) -> None:
    if save_audio:
        return
    # Los np.ndarray se liberan al perder referencias; no hay persistencia a disco.
    for arr in arrays:
        del arr
