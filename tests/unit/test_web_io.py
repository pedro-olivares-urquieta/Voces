import numpy as np
from fastapi.testclient import TestClient

from assistant.api.server import create_app
from assistant.asr.faster_whisper import DummyASR
from assistant.audio.capture import PushAudioSource
from assistant.audio.playback import BrowserSink, NullSink
from assistant.config import load_config
from assistant.interfaces import AudioChunk
from assistant.pipeline import VoicePipeline
from assistant.runtime import build_runtime
from assistant.turn import TurnContext


def test_push_source_frames_16k():
    got = []
    src = PushAudioSource(block_ms=32)
    src.start(got.append)
    block = 512
    src.push(np.ones(block * 3, dtype=np.float32), 16000)
    assert len(got) == 3
    assert all(isinstance(c, AudioChunk) for c in got)
    assert got[0].samples.size == block
    src.stop()
    src.push(np.ones(block, dtype=np.float32), 16000)
    assert len(got) == 3


def test_browser_sink_emits_pcm(tmp_path):
    events = []
    sink = BrowserSink()
    sink.bind(lambda name, **p: events.append((name, p)))
    sink.play(np.ones(1600, dtype=np.float32) * 0.1, 16000, TurnContext.new())
    assert events and events[0][0] == "playback"
    assert "pcm_b64" in events[0][1]
    assert events[0][1]["sample_rate"] == 16000


def test_dummy_asr_does_not_invent_a_phrase():
    empty = DummyASR("").transcribe(np.zeros(16000, dtype=np.float32), 16000)
    assert empty.rejected
    assert empty.reject_reason == "empty"
    heard = DummyASR("Hola, ¿me escuchas?").transcribe(np.zeros(16000, dtype=np.float32), 16000)
    assert not heard.rejected
    assert "escuchas" in heard.normalized.lower()


def test_dummy_pipeline_ignores_audio_without_text(tmp_path):
    cfg = load_config()
    cfg.set("conversation.persist", False)
    cfg.set("privacy.save_conversations", False)
    cfg.set("privacy.save_transcripts", False)
    cfg.set("storage.sqlite_path", str(tmp_path / "t.db"))
    rt = build_runtime(cfg, sink=NullSink(), force_dummy=True)
    pipe = VoicePipeline(rt)
    audio = (0.2 * np.sin(2 * np.pi * 180 * np.linspace(0, 1, 16000, endpoint=False))).astype(np.float32)
    from assistant.interfaces import Utterance

    utt = Utterance(
        audio=audio,
        sample_rate=16000,
        started_at=0,
        ended_at=1.0,
        speech_ms=1000,
        pre_roll_ms=350,
        post_roll_ms=150,
    )
    assert pipe.process_utterance_blocking(utt) == ""
    assert not any(m.get("role") == "user" for m in rt.conversation.messages)


def test_ws_registers_single_listener(tmp_path):
    cfg = load_config()
    cfg.set("conversation.persist", False)
    cfg.set("privacy.save_conversations", False)
    cfg.set("privacy.save_transcripts", False)
    cfg.set("storage.sqlite_path", str(tmp_path / "t.db"))
    rt = build_runtime(cfg, sink=NullSink(), force_dummy=True)
    pipe = VoicePipeline(rt)
    app = create_app(cfg, pipe)
    app.state.dummy = True
    with TestClient(app) as client:
        assert len(pipe.listeners) == 1
        with client.websocket_connect("/ws"):
            with client.websocket_connect("/ws"):
                assert len(pipe.listeners) == 1
        assert len(pipe.listeners) == 1


def test_browser_sink_ack_unblocks():
    sink = BrowserSink(await_client=True)
    sink.set_expected_speech("hola")
    events = []
    sink.bind(lambda name, **p: events.append(name))

    def ack():
        sink.notify_client_done()

    import threading

    threading.Timer(0.05, ack).start()
    sink.play(np.zeros(160, dtype=np.float32), 16000, TurnContext.new())
    assert events == ["playback"]

