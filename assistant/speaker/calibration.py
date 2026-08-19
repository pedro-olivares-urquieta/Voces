"""Calibración local del umbral. No copiar un umbral de internet.

Usa similitudes positivas (mis embeddings) vs negativas (ruido / otras voces).
Estima FAR, FRR y un EER aproximado, y elige un umbral.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from assistant.speaker.store import cosine, l2_normalize


@dataclass
class CalibrationReport:
    threshold: float
    eer: float
    far: float
    frr: float
    positive_mean: float
    positive_min: float
    negative_mean: float
    negative_max: float
    n_positive: int
    n_negative: int


def pairwise_positive_scores(embeddings: list[np.ndarray]) -> list[float]:
    scores: list[float] = []
    vecs = [l2_normalize(v) for v in embeddings]
    for i in range(len(vecs)):
        for j in range(i + 1, len(vecs)):
            scores.append(cosine(vecs[i], vecs[j]))
    return scores


def scores_against(embeddings: list[np.ndarray], others: list[np.ndarray]) -> list[float]:
    out: list[float] = []
    left = [l2_normalize(v) for v in embeddings]
    right = [l2_normalize(v) for v in others]
    for a in left:
        for b in right:
            out.append(cosine(a, b))
    return out


def approximate_eer(positives: list[float], negatives: list[float]) -> CalibrationReport:
    if not positives:
        raise ValueError("Se necesitan embeddings positivos (tu voz).")
    if not negatives:
        # Sin negativos reales, umbral conservador bajo el mínimo positivo.
        thr = max(0.15, float(min(positives)) - 0.08)
        return CalibrationReport(
            threshold=round(thr, 3),
            eer=1.0,
            far=1.0,
            frr=0.0,
            positive_mean=float(np.mean(positives)),
            positive_min=float(np.min(positives)),
            negative_mean=0.0,
            negative_max=0.0,
            n_positive=len(positives),
            n_negative=0,
        )

    candidates = sorted(set(np.round(np.linspace(min(negatives + positives), max(negatives + positives), 80), 3)))
    best_thr = 0.35
    best_diff = 1e9
    best_far = 1.0
    best_frr = 1.0
    n_pos, n_neg = len(positives), len(negatives)
    for thr in candidates:
        far = sum(1 for s in negatives if s >= thr) / n_neg
        frr = sum(1 for s in positives if s < thr) / n_pos
        diff = abs(far - frr)
        if diff < best_diff:
            best_diff = diff
            best_thr = float(thr)
            best_far = far
            best_frr = frr
    # Sesgo leve hacia menos falsos aceptados: subir un poco si FAR sigue alto.
    if best_far > best_frr:
        best_thr = min(0.95, best_thr + 0.02)
        best_far = sum(1 for s in negatives if s >= best_thr) / n_neg
        best_frr = sum(1 for s in positives if s < best_thr) / n_pos
    return CalibrationReport(
        threshold=round(best_thr, 3),
        eer=round((best_far + best_frr) / 2.0, 4),
        far=round(best_far, 4),
        frr=round(best_frr, 4),
        positive_mean=float(np.mean(positives)),
        positive_min=float(np.min(positives)),
        negative_mean=float(np.mean(negatives)),
        negative_max=float(np.max(negatives)),
        n_positive=n_pos,
        n_negative=n_neg,
    )


def random_noise_embeddings(n: int = 20, dim: int = 192, seed: int = 7) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [l2_normalize(rng.normal(size=dim).astype(np.float32)) for _ in range(n)]
