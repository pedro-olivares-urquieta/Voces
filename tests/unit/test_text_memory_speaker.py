from pathlib import Path

from assistant.asr.filters import filter_transcript, normalize_transcript
from assistant.config import load_config, load_glossary, PROJECT_ROOT
from assistant.eval.wer import cer, wer
from assistant.speaker.calibration import approximate_eer
from assistant.speaker.ecapa import DummySpeakerVerifier
from assistant.speaker.store import SpeakerProfile, centroid, cosine, l2_normalize
from assistant.tts.sentences import split_complete_sentences, spoken_cleanup, strip_thinking
from assistant.turn import TurnCancelled, TurnContext, TurnRegistry
import numpy as np
import pytest


def test_config_default_loads():
    cfg = load_config()
    assert cfg.get("asr.language") == "es"
    assert cfg.get("asr.task") == "transcribe"
    assert cfg.get("profile") == "balanced"
    assert cfg.get("privacy.telemetry") is False
    assert cfg.get("privacy.save_audio") is False
    assert cfg.get("llm.host", "").startswith("http://127.0.0.1")


def test_glossary_normalizes_without_destroying_raw():
    entries = load_glossary(PROJECT_ROOT / "config" / "glossary.txt")
    raw = "oye weon revisa el forti gueit"
    norm = normalize_transcript(raw, entries)
    assert raw == "oye weon revisa el forti gueit"
    assert "weón" in norm
    assert "FortiGate" in norm


def test_hallucination_filters():
    bad = filter_transcript("thanks for watching", duration_sec=0.4, glossary=[])
    assert bad.rejected
    empty = filter_transcript("   ", duration_sec=1.0, glossary=[])
    assert empty.rejected
    repeat = filter_transcript(("hola hola " * 20), duration_sec=1.0, glossary=[])
    assert repeat.rejected
    good = filter_transcript("Hola, ¿me escuchas?", duration_sec=1.2, glossary=[])
    assert not good.rejected


def test_duplicate_transcripts():
    a = filter_transcript("hola que tal", duration_sec=1.0, glossary=[], last_raw="hola que tal")
    assert a.rejected
    assert a.reject_reason == "duplicate"


def test_turn_cancellation():
    reg = TurnRegistry()
    t1 = reg.begin()
    t2 = reg.begin()
    assert t1.is_cancelled
    with pytest.raises(TurnCancelled):
        t1.check()
    t2.check()
    assert reg.is_active(t2)
    assert not reg.is_active(t1)


def test_conversation_memory_budget(tmp_path):
    from assistant.conversation.manager import ConversationManager
    from assistant.conversation.storage import ConversationStore
    from assistant.config import load_config

    cfg = load_config()
    cfg.set("conversation.token_budget", 80)
    cfg.set("conversation.keep_last_turns", 2)
    cfg.set("conversation.persist", False)
    mgr = ConversationManager(cfg, ConversationStore(tmp_path / "c.db"))
    for i in range(20):
        mgr.add_user("esta es una frase de usuario relativamente larga número " + str(i))
        mgr.add_assistant("respuesta del asistente también un poco larga " + str(i))
        mgr.compact(llm=None)
    # system + últimos turnos, no 40 mensajes
    assert len(mgr.messages) < 20
    assert mgr.messages[0]["role"] == "system"


def test_conversation_survives_restart(tmp_path):
    from assistant.conversation.manager import ConversationManager
    from assistant.conversation.storage import ConversationStore, StoredTurn
    from assistant.config import load_config

    db = tmp_path / "conv.db"
    cfg = load_config()
    cfg.set("storage.sqlite_path", str(db))
    cfg.set("conversation.persist", True)
    store = ConversationStore(db)
    m1 = ConversationManager(cfg, store)
    m1.add_user("hola")
    m1.add_assistant("hola, te escucho")
    m1.persist_turn(
        StoredTurn("hola", "hola", "hola, te escucho", None, 1, 1, 1, 3, "balanced", "small", "echo", "dummy")
    )
    store.close()
    store2 = ConversationStore(db)
    m2 = ConversationManager(cfg, store2)
    roles = [m["role"] for m in m2.messages]
    assert "user" in roles and "assistant" in roles


def test_speaker_decision_optional():
    v = DummySpeakerVerifier(enabled=False, threshold=0.4, score=0.1)
    d = v.verify(np.zeros(16000, dtype=np.float32), 16000)
    assert d.accepted and d.reason == "disabled"
    v2 = DummySpeakerVerifier(enabled=True, threshold=0.4, score=0.2)
    d2 = v2.verify(np.zeros(16000, dtype=np.float32), 16000)
    assert not d2.accepted
    v3 = DummySpeakerVerifier(enabled=True, threshold=0.4, score=0.9)
    assert v3.verify(np.zeros(8), 16000).accepted


def test_calibration_chooses_threshold_from_data():
    rng = np.random.default_rng(0)
    pos = [0.86, 0.88, 0.9, 0.92, 0.87]
    neg = [0.05, 0.1, 0.2, 0.12, 0.3]
    report = approximate_eer(pos, neg)
    assert 0.3 < report.threshold < 0.86
    assert report.far <= 0.2
    assert report.n_positive == 5


def test_centroid_and_cosine():
    a = l2_normalize(np.array([1.0, 0.0, 0.0]))
    b = l2_normalize(np.array([0.9, 0.1, 0.0]))
    c = centroid([a, b])
    assert cosine(c, a) > 0.9


def test_sentence_split_streaming():
    sents, rest = split_complete_sentences("Sí, puedo hacerlo. Ahora")
    assert sents[0].startswith("Sí")
    assert rest.strip().startswith("Ahora")


def test_spoken_cleanup_strips_markdown_and_thinking():
    text = strip_thinking("<think>secreto</think> Hola **mundo**")
    assert "secreto" not in text
    cleaned = spoken_cleanup("Mira [docs](https://example.com/very/long/path) **ya**")
    assert "https://" not in cleaned
    assert "**" not in cleaned


def test_wer_cer():
    assert wer("hola mundo", "hola mundo") == 0
    assert wer("hola mundo", "hola") == 0.5
    assert cer("abc", "abc") == 0
    assert cer("abc", "adc") == pytest.approx(1 / 3)


def test_profile_fallback_cpu():
    from assistant.hardware.detect import HardwareInfo
    from assistant.hardware.profiles import choose_vram_strategy, resolve_profile

    hw = HardwareInfo(cpu="x", cpu_count=4, ram_total_gb=16, ram_available_gb=12, os="win", python="3.11")
    p = resolve_profile("balanced", hw)
    assert choose_vram_strategy(hw, p, "auto") == "C"
    hw2 = HardwareInfo(
        cpu="x",
        cpu_count=8,
        ram_total_gb=32,
        ram_available_gb=20,
        os="win",
        python="3.11",
        gpu_name="NVIDIA",
        vram_total_gb=6,
        vram_free_gb=5.5,
        cuda_available=True,
    )
    assert choose_vram_strategy(hw2, resolve_profile("balanced", hw2), "auto") == "A"


def test_offline_guard():
    from assistant.privacy.offline import assert_local_url
    from assistant.privacy.netguard import assert_no_cloud
    import os

    assert_local_url("http://127.0.0.1:11434/api/chat")
    os.environ["OFFLINE_MODE"] = "true"
    try:
        with pytest.raises(RuntimeError):
            assert_no_cloud("https://api.openai.com/v1/chat")
        with pytest.raises(PermissionError):
            assert_local_url("https://example.com")
    finally:
        os.environ.pop("OFFLINE_MODE", None)
