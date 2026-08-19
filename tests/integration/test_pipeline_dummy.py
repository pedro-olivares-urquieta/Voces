import numpy as np

from assistant.asr.faster_whisper import DummyASR
from assistant.audio.playback import NullSink
from assistant.config import load_config
from assistant.interfaces import Utterance
from assistant.llm.ollama import EchoLLM
from assistant.pipeline import VoicePipeline
from assistant.runtime import build_runtime
from assistant.speaker.ecapa import DummySpeakerVerifier
from assistant.tts.piper import DummyTTS


def _utt(text_audio_len=16000):
    audio = (0.2 * np.sin(2 * np.pi * 180 * np.linspace(0, 1, text_audio_len, endpoint=False))).astype(np.float32)
    return Utterance(
        audio=audio,
        sample_rate=16000,
        started_at=0,
        ended_at=1.0,
        speech_ms=1000,
        pre_roll_ms=350,
        post_roll_ms=150,
    )


def test_end_to_end_dummy_keeps_context(tmp_path):
    cfg = load_config()
    cfg.set("privacy.save_conversations", False)
    cfg.set("privacy.save_transcripts", False)
    cfg.set("conversation.persist", False)
    cfg.set("speaker.enabled", False)
    cfg.set("storage.sqlite_path", str(tmp_path / "t.db"))
    rt = build_runtime(cfg, sink=NullSink(), force_dummy=True)
    rt.asr = DummyASR("Hola, ¿me escuchas?")
    rt.llm = EchoLLM()
    rt.tts = DummyTTS()
    pipe = VoicePipeline(rt)
    ans = pipe.process_utterance_blocking(_utt())
    assert "escuch" in ans.lower() or "dijiste" in ans.lower()
    rt.asr = DummyASR("¿y recuerdas lo que dije?")
    ans2 = pipe.process_utterance_blocking(_utt())
    roles = [m["role"] for m in rt.conversation.messages]
    assert roles.count("user") >= 2
    assert roles.count("assistant") >= 2
    assert pipe.sm.state.value in {"LISTENING", "IDLE"}
    assert isinstance(rt.sink, NullSink)
    assert len(rt.sink.played) >= 1


def test_unknown_speaker_does_not_call_llm(tmp_path):
    cfg = load_config()
    cfg.set("speaker.enabled", True)
    cfg.set("speaker.unknown_policy", "reject")
    cfg.set("conversation.persist", False)
    cfg.set("storage.sqlite_path", str(tmp_path / "t.db"))
    rt = build_runtime(cfg, sink=NullSink(), force_dummy=True)
    rt.speaker = DummySpeakerVerifier(enabled=True, threshold=0.5, score=0.1)
    rt.asr = DummyASR("esto no debería llegar")
    calls = {"n": 0}

    class Guard(EchoLLM):
        def chat(self, messages, turn=None):
            calls["n"] += 1
            yield from super().chat(messages, turn)

    rt.llm = Guard()
    pipe = VoicePipeline(rt)
    pipe.process_utterance_blocking(_utt())
    assert calls["n"] == 0


def test_cancelled_turn_drops_late_tts():
    from assistant.turn import TurnContext

    sink = NullSink()
    ctx = TurnContext.new()
    ctx.cancel()
    sink.play(np.ones(10, dtype=np.float32), 16000, ctx)
    assert sink.played == []
