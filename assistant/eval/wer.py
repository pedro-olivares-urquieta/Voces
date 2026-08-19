"""WER y CER para el dataset personal de español chileno."""

from __future__ import annotations

import re
import unicodedata


def _tokens(text: str) -> list[str]:
    folded = unicodedata.normalize("NFKC", text or "").lower()
    folded = re.sub(r"[^\wáéíóúüñ¿¡]+", " ", folded, flags=re.UNICODE)
    return [t for t in folded.split() if t]


def _chars(text: str) -> list[str]:
    folded = unicodedata.normalize("NFKC", text or "").lower()
    return [c for c in folded if not c.isspace()]


def levenshtein(ref: list[str], hyp: list[str]) -> int:
    if not ref:
        return len(hyp)
    if not hyp:
        return len(ref)
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, start=1):
        cur = [i]
        for j, h in enumerate(hyp, start=1):
            ins = cur[j - 1] + 1
            delete = prev[j] + 1
            sub = prev[j - 1] + (r != h)
            cur.append(min(ins, delete, sub))
        prev = cur
    return prev[-1]


def wer(reference: str, hypothesis: str) -> float:
    ref = _tokens(reference)
    hyp = _tokens(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return levenshtein(ref, hyp) / len(ref)


def cer(reference: str, hypothesis: str) -> float:
    ref = _chars(reference)
    hyp = _chars(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return levenshtein(ref, hyp) / len(ref)
