"""Normalización prudente y filtros anti-alucinación de Whisper."""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

from assistant.config import load_glossary
from assistant.interfaces import Transcript

_REPEAT_RE = re.compile(r"(.{8,}?)(\s+\1){3,}", re.IGNORECASE)
_MULTI_SPACE = re.compile(r"\s+")
_WHISPER_HALLUCINATIONS = {
    "subtitles by",
    "amara.org",
    "thanks for watching",
    "like and subscribe",
    "copyright",
    "www.",
    "subscribe",
    "transcribed by",
    "music",
    "applause",
}


def _fold(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower()


def apply_glossary(text: str, entries: list[tuple[str, str]]) -> str:
    """Reemplazos por límites de palabra. Nunca borra el original (eso vive en raw)."""
    if not text:
        return text
    out = text
    for src, dst in entries:
        if not src:
            continue
        pattern = re.compile(rf"(?<!\w){re.escape(src)}(?!\w)", re.IGNORECASE)
        out = pattern.sub(dst, out)
    return out


def normalize_transcript(raw: str, entries: list[tuple[str, str]]) -> str:
    text = _MULTI_SPACE.sub(" ", (raw or "").strip())
    text = apply_glossary(text, entries)
    # Espacio antes de signos invertidos típicos de ASR
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return text.strip()


def looks_hallucinated(
    text: str,
    *,
    duration_sec: float,
    avg_logprob: float | None,
    no_speech_prob: float | None,
    compression_ratio: float | None,
    min_avg_logprob: float = -1.2,
    no_speech_threshold: float = 0.6,
    compression_ratio_threshold: float = 2.4,
) -> str:
    cleaned = (text or "").strip()
    if not cleaned:
        return "empty"
    if duration_sec < 0.18:
        return "too_short"
    folded = cleaned.lower()
    if any(bad in folded for bad in _WHISPER_HALLUCINATIONS) and len(cleaned) < 80:
        return "boilerplate"
    if _REPEAT_RE.search(cleaned):
        return "repetition"
    words = cleaned.split()
    if len(words) >= 8:
        uniq = len(set(w.lower() for w in words))
        if uniq / len(words) < 0.35:
            return "low_lexical_diversity"
    # Demasiado texto para tan poco audio (p.ej. 20 s de texto en 0.4 s).
    chars_per_sec = len(cleaned) / max(duration_sec, 0.01)
    if chars_per_sec > 40 and duration_sec < 1.5:
        return "too_dense"
    if no_speech_prob is not None and no_speech_prob >= no_speech_threshold and len(words) > 3:
        return "no_speech"
    if avg_logprob is not None and avg_logprob < min_avg_logprob:
        return "low_confidence"
    if compression_ratio is not None and compression_ratio > compression_ratio_threshold:
        return "compression"
    return ""


def near_duplicate(a: str, b: str, threshold: float = 0.92) -> bool:
    if not a or not b:
        return False
    return SequenceMatcher(None, _fold(a), _fold(b)).ratio() >= threshold


def filter_transcript(
    raw: str,
    *,
    duration_sec: float,
    glossary: list[tuple[str, str]],
    avg_logprob: float | None = None,
    no_speech_prob: float | None = None,
    compression_ratio: float | None = None,
    last_raw: str = "",
    min_avg_logprob: float = -1.2,
    no_speech_threshold: float = 0.6,
    compression_ratio_threshold: float = 2.4,
) -> Transcript:
    reason = looks_hallucinated(
        raw,
        duration_sec=duration_sec,
        avg_logprob=avg_logprob,
        no_speech_prob=no_speech_prob,
        compression_ratio=compression_ratio,
        min_avg_logprob=min_avg_logprob,
        no_speech_threshold=no_speech_threshold,
        compression_ratio_threshold=compression_ratio_threshold,
    )
    if last_raw and near_duplicate(raw, last_raw):
        reason = reason or "duplicate"
    normalized = normalize_transcript(raw, glossary)
    rejected = bool(reason)
    return Transcript(
        raw=raw,
        normalized=normalized,
        language="es",
        avg_logprob=avg_logprob,
        no_speech_prob=no_speech_prob,
        compression_ratio=compression_ratio,
        duration_sec=duration_sec,
        rejected=rejected,
        reject_reason=reason,
        partial=False,
    )
