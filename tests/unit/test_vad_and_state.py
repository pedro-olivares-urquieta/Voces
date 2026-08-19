import numpy as np

from assistant.state_machine import ALLOWED, AssistantState, IllegalTransition, StateMachine
from assistant.vad.energy import EnergyVAD
from assistant.vad.segmenter import SegmenterConfig, UtteranceSegmenter
from assistant.interfaces import AudioChunk


def tone(sr, freq, dur, amp=0.25):
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def silence(sr, dur):
    return np.zeros(int(sr * dur), dtype=np.float32)


def feed(seg, pcm, sr=16000, block=512):
    found = []
    t = 0.0
    hop = block / sr
    for i in range(0, len(pcm), block):
        frame = pcm[i : i + block]
        if frame.size < block:
            frame = np.pad(frame, (0, block - frame.size))
        utt = seg.feed(AudioChunk(samples=frame, sample_rate=sr, timestamp_sec=t))
        t += hop
        if utt is not None:
            found.append(utt)
    return found


def test_internal_pause_does_not_split_utterance():
    sr = 16000
    pcm = np.concatenate(
        [
            silence(sr, 0.4),
            tone(sr, 200, 0.6),
            silence(sr, 0.35),  # pausa interna < 700 ms
            tone(sr, 200, 0.5),
            silence(sr, 1.1),
        ]
    )
    seg = UtteranceSegmenter(
        EnergyVAD(threshold=0.02),
        SegmenterConfig(min_silence_ms=700, pre_roll_ms=350, post_roll_ms=150, min_speech_ms=200),
    )
    utts = feed(seg, pcm, sr)
    assert len(utts) == 1
    assert utts[0].duration_sec > 1.0


def test_long_silence_ends_turn():
    sr = 16000
    pcm = np.concatenate(
        [
            silence(sr, 0.3),
            tone(sr, 200, 0.5),
            silence(sr, 1.0),
            tone(sr, 200, 0.5),
            silence(sr, 1.0),
        ]
    )
    seg = UtteranceSegmenter(
        EnergyVAD(threshold=0.02),
        SegmenterConfig(min_silence_ms=700, pre_roll_ms=200, min_speech_ms=150, min_utterance_ms=150),
    )
    utts = feed(seg, pcm, sr)
    assert len(utts) == 2


def test_pre_roll_present():
    sr = 16000
    pcm = np.concatenate([silence(sr, 0.5), tone(sr, 180, 0.4), silence(sr, 1.0)])
    seg = UtteranceSegmenter(
        EnergyVAD(threshold=0.02),
        SegmenterConfig(min_silence_ms=700, pre_roll_ms=350, min_speech_ms=100, min_utterance_ms=100),
    )
    utts = feed(seg, pcm, sr)
    assert len(utts) == 1
    # Debe incluir audio anterior al ataque de VAD.
    assert utts[0].pre_roll_ms == 350
    assert utts[0].audio.size > int(sr * 0.4)


def test_allowed_happy_path_transitions():
    sm = StateMachine()
    path = [
        AssistantState.LISTENING,
        AssistantState.RECORDING,
        AssistantState.ENDPOINTING,
        AssistantState.TRANSCRIBING,
        AssistantState.THINKING,
        AssistantState.SPEAKING,
        AssistantState.LISTENING,
    ]
    for st in path:
        sm.transition(st)
    assert sm.state == AssistantState.LISTENING
    labels = [(a.value, b.value) for a, b in sm.history]
    assert ("LISTENING", "RECORDING") in labels
    assert ("SPEAKING", "LISTENING") in labels


def test_illegal_transition():
    sm = StateMachine()
    try:
        sm.transition(AssistantState.SPEAKING)
        raised = False
    except IllegalTransition:
        raised = True
    assert raised


def test_half_duplex_block():
    sm = StateMachine()
    sm.transition(AssistantState.LISTENING)
    sm.transition(AssistantState.RECORDING)
    sm.transition(AssistantState.ENDPOINTING)
    sm.transition(AssistantState.TRANSCRIBING)
    sm.transition(AssistantState.THINKING)
    assert sm.in_half_duplex_block() is True


def test_every_state_has_exits():
    for state, targets in ALLOWED.items():
        assert len(targets) >= 1, state
