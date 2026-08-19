"""Perfiles FAST / BALANCED / QUALITY y estrategias de VRAM A–D."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from assistant.hardware.detect import HardwareInfo


@dataclass(frozen=True)
class QualityProfile:
    name: str
    asr_model: str
    asr_beam: int
    asr_compute_cpu: str
    asr_compute_cuda: str
    llm_model: str
    llm_fallbacks: tuple[str, ...]
    tts_voice: str
    vram_strategy: str
    description: str


FAST = QualityProfile(
    name="fast",
    asr_model="small",
    asr_beam=1,
    asr_compute_cpu="int8",
    asr_compute_cuda="int8_float16",
    llm_model="qwen3.5:2b",
    llm_fallbacks=("qwen3.5:0.8b", "qwen2.5:1.5b", "llama3.2:1b", "phi3:mini"),
    tts_voice="es_MX-ald-medium",
    vram_strategy="C",
    description="Prioridad: latencia. ASR pequeño + LLM pequeño.",
)

BALANCED = QualityProfile(
    name="balanced",
    asr_model="small",
    asr_beam=3,
    asr_compute_cpu="int8",
    asr_compute_cuda="float16",
    llm_model="qwen3.5:4b",
    llm_fallbacks=("qwen3.5:2b", "qwen2.5:3b", "llama3.2:3b", "qwen3.5:0.8b"),
    tts_voice="es_MX-ald-medium",
    vram_strategy="A",
    description="Buena transcripción, buena respuesta, latencia razonable. Predeterminado.",
)

QUALITY = QualityProfile(
    name="quality",
    asr_model="large-v3",
    asr_beam=5,
    asr_compute_cpu="int8",
    asr_compute_cuda="float16",
    llm_model="qwen3.5:9b",
    llm_fallbacks=("qwen3.5:4b", "qwen2.5:7b", "llama3.1:8b", "qwen3.5:2b"),
    tts_voice="es_MX-claude-high",
    vram_strategy="B",
    description="Máxima calidad dentro del hardware. Puede tardar más.",
)

# Turbo es un candidato de ASR a medir, no un perfil de producto.
ASR_BENCHMARK_CANDIDATES = ("small", "medium", "turbo", "large-v3")

PROFILES = {"fast": FAST, "balanced": BALANCED, "quality": QUALITY}

LLM_LADDER = (
    "qwen3.5:9b",
    "qwen3.5:4b",
    "qwen3.5:2b",
    "qwen3.5:0.8b",
    "qwen2.5:3b",
    "llama3.2:3b",
    "llama3.2:1b",
    "phi3:mini",
)

ASR_LADDER = ("large-v3", "turbo", "medium", "small", "base", "tiny")


def recommend_profile(hw: HardwareInfo) -> QualityProfile:
    vram = hw.vram_total_gb or 0.0
    ram = hw.ram_total_gb or 0.0
    if hw.cuda_available and vram >= 10 and ram >= 24:
        return QUALITY
    if ram >= 8:
        return BALANCED
    return FAST


def resolve_profile(name: str, hw: HardwareInfo) -> QualityProfile:
    key = (name or "balanced").strip().lower()
    if key == "auto":
        return recommend_profile(hw)
    if key not in PROFILES:
        return BALANCED
    profile = PROFILES[key]
    # Si piden QUALITY en 6 GB, bajamos ASR a turbo y LLM a 4B; no hardcodeamos fracaso.
    vram = hw.vram_total_gb or 0.0
    if profile.name == "quality" and (not hw.cuda_available or vram < 8):
        return QualityProfile(
            name="quality",
            asr_model="turbo" if hw.cuda_available else "small",
            asr_beam=5,
            asr_compute_cpu="int8",
            asr_compute_cuda="int8_float16",
            llm_model="qwen3.5:4b",
            llm_fallbacks=QUALITY.llm_fallbacks,
            tts_voice=profile.tts_voice,
            vram_strategy="B" if hw.cuda_available else "C",
            description="QUALITY adaptado al VRAM disponible.",
        )
    if not hw.cuda_available and profile.name == "balanced":
        return QualityProfile(
            **{**asdict(profile), "asr_model": "small", "vram_strategy": "C"}
        )
    return profile


def choose_vram_strategy(hw: HardwareInfo, profile: QualityProfile, configured: str = "auto") -> str:
    """
    A) ASR GPU, LLM CPU/parcial GPU
    B) ASR GPU, descargar ASR, LLM GPU
    C) ASR CPU INT8, LLM GPU
    D) ASR GPU cuantizado + LLM pequeño cuantizado residentes
    """
    key = (configured or "auto").strip().upper()
    if key in {"A", "B", "C", "D"}:
        return key
    vram = hw.vram_free_gb if hw.vram_free_gb is not None else (hw.vram_total_gb or 0.0)
    if not hw.cuda_available:
        return "C"
    if vram >= 10 and profile.name == "quality":
        return "B"
    if vram >= 8 and profile.name == "fast":
        return "D"
    if vram >= 5:
        return "A"
    return "C"


def asr_device_compute(hw: HardwareInfo, profile: QualityProfile, strategy: str) -> tuple[str, str]:
    if strategy == "C" or not hw.cuda_available:
        return "cpu", profile.asr_compute_cpu
    if strategy in {"A", "B", "D"}:
        return "cuda", profile.asr_compute_cuda if strategy != "D" else "int8_float16"
    return "cpu", "int8"
