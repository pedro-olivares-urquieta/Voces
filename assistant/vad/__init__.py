from assistant.vad.energy import EnergyVAD
from assistant.vad.segmenter import SegmenterConfig, UtteranceSegmenter
from assistant.vad.silero import SileroVAD


def make_vad(engine: str = "silero", threshold: float = 0.5):
    if (engine or "silero").lower() == "energy":
        return EnergyVAD(threshold=max(0.01, threshold * 0.04))
    vad = SileroVAD(threshold=threshold)
    if getattr(vad, "_model", None) is None:
        return EnergyVAD(threshold=max(0.01, threshold * 0.04))
    return vad


__all__ = ["EnergyVAD", "SileroVAD", "UtteranceSegmenter", "SegmenterConfig", "make_vad"]
