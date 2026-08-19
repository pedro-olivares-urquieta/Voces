"""Almacén de embeddings: centroide + muestras representativas. No un único vector."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass
class SpeakerProfile:
    name: str
    centroid: np.ndarray
    embeddings: list[np.ndarray]
    threshold: float
    phrases: list[str]
    calibration: dict

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "centroid.npy", self.centroid.astype(np.float32))
        stacked = np.stack(self.embeddings).astype(np.float32) if self.embeddings else np.zeros((0, self.centroid.size))
        np.save(directory / "embeddings.npy", stacked)
        meta = {
            "name": self.name,
            "threshold": self.threshold,
            "phrases": self.phrases,
            "calibration": self.calibration,
            "n_embeddings": len(self.embeddings),
            "dim": int(self.centroid.size),
        }
        (directory / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "SpeakerProfile | None":
        if not (directory / "centroid.npy").exists():
            return None
        centroid = np.load(directory / "centroid.npy")
        embeddings_path = directory / "embeddings.npy"
        embeddings = [e for e in np.load(embeddings_path)] if embeddings_path.exists() else [centroid]
        meta = {}
        meta_path = directory / "metadata.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return cls(
            name=meta.get("name", "user"),
            centroid=centroid.astype(np.float32),
            embeddings=[np.asarray(e, dtype=np.float32) for e in embeddings],
            threshold=float(meta.get("threshold", 0.35)),
            phrases=list(meta.get("phrases", [])),
            calibration=dict(meta.get("calibration", {})),
        )


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v) + 1e-9)
    return v / n


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(l2_normalize(a), l2_normalize(b)))


def centroid(vectors: list[np.ndarray]) -> np.ndarray:
    stacked = np.stack([l2_normalize(v) for v in vectors], axis=0)
    return l2_normalize(stacked.mean(axis=0))
