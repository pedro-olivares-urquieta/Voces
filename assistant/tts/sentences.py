"""Partición de oraciones para TTS streaming. No espera 300 palabras."""

from __future__ import annotations

import re

_END = re.compile(r"([.!?…]+[\"»”']?\s+)|(\n+)")
_ABBREV = re.compile(r"\b(sr|sra|dr|dra|vs|etc|p\.ej|ee\.uu)\.$", re.IGNORECASE)


def split_complete_sentences(buffer: str) -> tuple[list[str], str]:
    """Devuelve oraciones cerradas y el resto aún incompleto."""
    if not buffer:
        return [], ""
    sentences: list[str] = []
    start = 0
    for match in _END.finditer(buffer):
        end = match.end()
        piece = buffer[start:end].strip()
        if not piece:
            start = end
            continue
        # Evitar cortar abreviaturas comunes.
        head = buffer[max(0, start) : match.start() + 1]
        if _ABBREV.search(head.strip()):
            continue
        sentences.append(piece)
        start = end
    rest = buffer[start:]
    return sentences, rest


def flush_remainder(rest: str) -> str:
    return rest.strip()


def strip_thinking(text: str) -> str:
    """Quita bloques de razonamiento si un modelo 'think' los emite igual."""
    text = re.sub(r"<think>.*?</think>", " ", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<\|?thought\|?>.*?<\|?/?thought\|?>", " ", text, flags=re.DOTALL | re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()


def spoken_cleanup(text: str) -> str:
    """Quita markdown difícil de oír."""
    text = strip_thinking(text)
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"[*_`#]+", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"https?://\S+", "enlace", text)
    return re.sub(r"\s+", " ", text).strip()
