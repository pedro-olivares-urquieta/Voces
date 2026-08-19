"""Carga y fusión de YAML + variables de entorno. Sin API keys."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Mapping

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "default.yaml"
USER_CONFIG_PATH = PROJECT_ROOT / "config" / "user.yaml"


def _deep_merge(base: dict, overlay: Mapping[str, Any]) -> dict:
    out = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _lookup(data: Mapping[str, Any], dotted: str, default: Any = None) -> Any:
    node: Any = data
    for part in dotted.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return default
        node = node[part]
    return node


class AppConfig:
    """Configuración central. `cfg.get('vad.min_silence_ms')`."""

    def __init__(self, data: dict[str, Any], source: Path | None = None) -> None:
        self._data = data
        self.source = source or DEFAULT_CONFIG_PATH

    @property
    def raw(self) -> dict[str, Any]:
        return self._data

    def get(self, dotted: str, default: Any = None) -> Any:
        return _lookup(self._data, dotted, default)

    def set(self, dotted: str, value: Any) -> None:
        parts = dotted.split(".")
        node = self._data
        for part in parts[:-1]:
            nxt = node.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
                node[part] = nxt
            node = nxt
        node[parts[-1]] = value

    def path(self, dotted: str) -> Path:
        value = Path(str(self.get(dotted, "")))
        if not value.is_absolute():
            value = PROJECT_ROOT / value
        return value

    def section(self, name: str) -> dict[str, Any]:
        value = self._data.get(name, {})
        return value if isinstance(value, dict) else {}

    def is_offline(self) -> bool:
        env = os.environ.get("OFFLINE_MODE", "").strip().lower()
        if env in {"1", "true", "yes", "on"}:
            return True
        if env in {"0", "false", "no", "off"}:
            return False
        return bool(self.get("app.offline_mode", False))

    def dump_yaml(self) -> str:
        return yaml.safe_dump(self._data, sort_keys=False, allow_unicode=True)


def _apply_env_overrides(cfg: AppConfig) -> None:
    if os.environ.get("VOCES_PROFILE"):
        cfg.set("profile", os.environ["VOCES_PROFILE"].strip().lower())
    if os.environ.get("VOCES_DEBUG", "").lower() in {"1", "true", "yes"}:
        cfg.set("app.debug", True)
        cfg.set("app.log_level", "DEBUG")
    if os.environ.get("OLLAMA_HOST"):
        cfg.set("llm.host", os.environ["OLLAMA_HOST"].rstrip("/"))
    if os.environ.get("OFFLINE_MODE", "").lower() in {"1", "true", "yes", "on"}:
        cfg.set("app.offline_mode", True)


def load_config(path: str | Path | None = None) -> AppConfig:
    default_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with default_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if USER_CONFIG_PATH.exists() and Path(default_path) == DEFAULT_CONFIG_PATH:
        with USER_CONFIG_PATH.open("r", encoding="utf-8") as fh:
            overlay = yaml.safe_load(fh) or {}
        if isinstance(overlay, dict):
            data = _deep_merge(data, overlay)
    cfg = AppConfig(data, source=default_path)
    _apply_env_overrides(cfg)
    return cfg


def load_text_file(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


def load_glossary(path: Path) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    if not path.exists():
        return entries
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "\t" in line:
            src, dst = line.split("\t", 1)
        elif "->" in line:
            src, dst = line.split("->", 1)
        else:
            src = dst = line
        src, dst = src.strip(), dst.strip()
        if src:
            entries.append((src, dst or src))
    # Longest match first so "forti gate" gana a "forti".
    entries.sort(key=lambda item: len(item[0]), reverse=True)
    return entries
