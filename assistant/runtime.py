"""Ensambla motores reales o fallbacks. Detecta hardware y elige perfil."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from assistant.asr.faster_whisper import DummyASR, FasterWhisperASR
from assistant.audio.capture import MicrophoneSource, NullAudioSource
from assistant.audio.playback import NullSink, SpeakerSink
from assistant.config import AppConfig, PROJECT_ROOT, load_glossary, load_text_file
from assistant.conversation.manager import ConversationManager
from assistant.conversation.storage import ConversationStore
from assistant.hardware.detect import HardwareInfo, detect_hardware
from assistant.hardware.profiles import QualityProfile, asr_device_compute, choose_vram_strategy, resolve_profile
from assistant.interfaces import SAMPLE_RATE, ASREngine, AudioSink, AudioSource, LocalLLMProvider, SpeakerVerifier, TTSProvider
from assistant.llm.ollama import EchoLLM, OllamaLLM
from assistant.logging_setup import get_logger
from assistant.privacy.offline import assert_local_url
from assistant.speaker.ecapa import DummySpeakerVerifier, EcapaSpeakerVerifier
from assistant.tts.piper import DummyTTS, PiperTTS
from assistant.vad import SegmenterConfig, UtteranceSegmenter, make_vad
from assistant.vad.energy import EnergyVAD


@dataclass
class Runtime:
    cfg: AppConfig
    hardware: HardwareInfo
    profile: QualityProfile
    vram_strategy: str
    source: AudioSource
    sink: AudioSink
    segmenter: UtteranceSegmenter
    speaker: SpeakerVerifier
    asr: ASREngine
    llm: LocalLLMProvider
    tts: TTSProvider
    conversation: ConversationManager
    glossary: list[tuple[str, str]]


def _glossary_prompt(entries: list[tuple[str, str]]) -> str:
    terms = []
    seen = set()
    for _, dst in entries:
        if dst and dst not in seen:
            seen.add(dst)
            terms.append(dst)
    if not terms:
        return ""
    return "Vocabulario: " + ", ".join(terms[:80]) + "."


def build_runtime(
    cfg: AppConfig,
    *,
    source: AudioSource | None = None,
    sink: AudioSink | None = None,
    force_dummy: bool = False,
) -> Runtime:
    hw = detect_hardware()
    profile = resolve_profile(str(cfg.get("profile", "balanced")), hw)
    strategy = choose_vram_strategy(hw, profile, str(cfg.get("vram.strategy", "auto")))
    glossary = load_glossary(cfg.path("paths.glossary"))

    if cfg.is_offline():
        assert_local_url(str(cfg.get("llm.host", "http://127.0.0.1:11434")))

    vad_engine = str(cfg.get("vad.engine", "silero"))
    if force_dummy:
        vad = EnergyVAD()
    else:
        vad = make_vad(vad_engine, float(cfg.get("vad.threshold", 0.5)))
    segmenter = UtteranceSegmenter(
        vad,
        SegmenterConfig(
            threshold=float(cfg.get("vad.threshold", 0.5)),
            neg_threshold=float(cfg.get("vad.neg_threshold", 0.35)),
            min_speech_ms=int(cfg.get("vad.min_speech_ms", 250)),
            min_silence_ms=int(cfg.get("vad.min_silence_ms", 700)),
            pre_roll_ms=int(cfg.get("vad.pre_roll_ms", 350)),
            post_roll_ms=int(cfg.get("vad.post_roll_ms", 150)),
            max_utterance_seconds=float(cfg.get("vad.max_utterance_seconds", 45)),
            min_utterance_ms=int(cfg.get("vad.min_utterance_ms", 280)),
        ),
        sample_rate=SAMPLE_RATE,
    )

    if source is None:
        if force_dummy:
            source = NullAudioSource()
        else:
            try:
                source = MicrophoneSource(
                    device=cfg.get("audio.microphone", "auto"),
                    target_sample_rate=int(cfg.get("audio.sample_rate", SAMPLE_RATE)),
                    block_ms=int(cfg.get("audio.capture_blocksize_ms", 32)),
                )
            except Exception as exc:
                get_logger().warning("Sin micrófono (%s). Modo simulación de texto.", exc)
                source = NullAudioSource()
    if sink is None:
        if force_dummy:
            sink = NullSink()
        else:
            try:
                sink = SpeakerSink(
                    device=cfg.get("audio.output", "auto"),
                    gain=float(cfg.get("audio.playback_gain", 1.0)),
                )
            except Exception:
                sink = NullSink()

    speaker: SpeakerVerifier
    enroll_dir = cfg.path("speaker.enrollment_dir")
    if force_dummy:
        speaker = DummySpeakerVerifier(enabled=bool(cfg.get("speaker.enabled", False)))
    else:
        try:
            speaker = EcapaSpeakerVerifier(
                enroll_dir,
                enabled=bool(cfg.get("speaker.enabled", False)),
                threshold=float(cfg.get("speaker.threshold", 0.35)),
                savedir=PROJECT_ROOT / "models" / "ecapa",
            )
        except Exception:
            speaker = DummySpeakerVerifier(enabled=False)

    asr_model = str(cfg.get("asr.model", "auto"))
    if asr_model == "auto":
        asr_model = profile.asr_model
    asr_device_cfg = str(cfg.get("asr.device", "auto"))
    asr_compute_cfg = str(cfg.get("asr.compute_type", "auto"))
    device, compute = asr_device_compute(hw, profile, strategy)
    if asr_device_cfg != "auto":
        device = asr_device_cfg
    if asr_compute_cfg != "auto":
        compute = asr_compute_cfg

    asr: ASREngine
    if force_dummy:
        asr = DummyASR("Hola, ¿me escuchas?")
    else:
        try:
            asr = FasterWhisperASR(
                asr_model,
                device=device,
                compute_type=compute,
                beam_size=int(cfg.get("asr.beam_size", profile.asr_beam)),
                language=str(cfg.get("asr.language", "es")),
                glossary_prompt=_glossary_prompt(glossary) if cfg.get("asr.initial_prompt_from_glossary", True) else "",
                hotwords=_glossary_prompt(glossary) if cfg.get("asr.hotwords_from_glossary", True) else "",
                gpu_name=hw.gpu_name or "",
            )
            if hasattr(asr, "set_glossary"):
                asr.set_glossary(glossary)
        except Exception as exc:
            get_logger().warning("ASR real no disponible (%s). DummyASR activo.", exc)
            asr = DummyASR("")

    llm_model = str(cfg.get("llm.model", "auto"))
    if llm_model == "auto":
        llm_model = profile.llm_model
    llm: LocalLLMProvider
    if force_dummy:
        llm = EchoLLM()
    else:
        llm = OllamaLLM(
            host=str(cfg.get("llm.host", "http://127.0.0.1:11434")),
            model=llm_model,
            temperature=float(cfg.get("llm.temperature", 0.6)),
            keep_alive=str(cfg.get("llm.keep_alive", "10m")),
            think=bool(cfg.get("llm.think", False)),
            num_ctx=int(cfg.get("llm.num_ctx", 4096)),
            fallbacks=profile.llm_fallbacks,
        )
        if llm.available():
            llm.resolve_model()

    tts_voice = str(cfg.get("tts.voice", "auto"))
    if tts_voice == "auto":
        tts_voice = profile.tts_voice
    tts: TTSProvider
    if force_dummy:
        tts = DummyTTS()
    else:
        try:
            tts = PiperTTS(
                voice=tts_voice,
                models_dir=PROJECT_ROOT / "models" / "piper",
                speed=float(cfg.get("tts.speed", 1.0)),
            )
        except Exception:
            tts = DummyTTS()

    store = None
    if cfg.get("privacy.save_conversations", True) or cfg.get("privacy.save_transcripts", True):
        store = ConversationStore(cfg.path("storage.sqlite_path"))
    conversation = ConversationManager(cfg, store)

    return Runtime(
        cfg=cfg,
        hardware=hw,
        profile=profile,
        vram_strategy=strategy,
        source=source,
        sink=sink,
        segmenter=segmenter,
        speaker=speaker,
        asr=asr,
        llm=llm,
        tts=tts,
        conversation=conversation,
        glossary=glossary,
    )
