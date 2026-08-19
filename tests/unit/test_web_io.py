import numpy as np

from assistant.audio.capture import PushAudioSource
from assistant.audio.playback import BrowserSink
from assistant.interfaces import AudioChunk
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
