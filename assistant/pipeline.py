"""Orquestación half-duplex concurrente.

Audio thread → cola acotada → VAD worker → utterance queue
→ speaker+ASR en paralelo → LLM streaming → oraciones → TTS → playback.

Durante SPEAKING/THINKING no se generan turnos desde el micrófono (anti autoescucha).
Barge-in queda detrás de app.barge_in (desactivado en el MVP).
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from assistant.audio.ring_buffer import RingBuffer
from assistant.conversation.storage import StoredTurn
from assistant.errors import LLMUnavailable, TurnCancelled
from assistant.hardware.detect import peak_ram_mb, peak_vram_mb
from assistant.interfaces import SAMPLE_RATE, AudioChunk, Transcript, Utterance
from assistant.logging_setup import get_logger, log_event
from assistant.metrics.latency import Stopwatch, TurnMetrics
from assistant.privacy.offline import discard_audio_if_needed
from assistant.runtime import Runtime
from assistant.state_machine import AssistantState, StateMachine
from assistant.tts.sentences import split_complete_sentences, spoken_cleanup
from assistant.turn import TurnRegistry

Listener = Callable[[str, dict[str, Any]], None]


class VoicePipeline:
    def __init__(self, runtime: Runtime) -> None:
        self.rt = runtime
        self.sm = StateMachine()
        self.turns = TurnRegistry()
        self.listeners: list[Listener] = []
        self.running = threading.Event()
        self.muted = threading.Event()
        self.push_to_talk = threading.Event()
        self._audio_q: queue.Queue[AudioChunk] = queue.Queue(maxsize=256)
        self._utt_q: queue.Queue[Utterance] = queue.Queue(maxsize=4)
        self._last_transcript = ""
        self._workers: list[threading.Thread] = []
        self.ring = RingBuffer(int(SAMPLE_RATE * float(runtime.cfg.get("audio.ring_buffer_seconds", 60))))
        self.last_metrics: TurnMetrics | None = None
        self._ptt_mode = bool(runtime.cfg.get("app.push_to_talk", False))
        if self._ptt_mode:
            self.push_to_talk.clear()
        else:
            self.push_to_talk.set()  # VAD continuo: siempre "permitido"

    def on_event(self, fn: Listener) -> None:
        self.listeners.append(fn)

    def emit(self, event: str, **payload: Any) -> None:
        data = dict(payload)
        data.setdefault("state", self.sm.state.value)
        for fn in list(self.listeners):
            try:
                fn(event, data)
            except Exception:
                get_logger().exception("listener")

    def start(self) -> None:
        if self.running.is_set():
            return
        self.running.set()
        self.sm.transition(AssistantState.LISTENING)
        for target in (self._vad_loop, self._turn_loop):
            t = threading.Thread(target=target, name=target.__name__, daemon=True)
            t.start()
            self._workers.append(t)
        self.rt.source.start(self._on_audio)
        self.emit("ready", profile=self.rt.profile.name)
        get_logger().info("READY  profile=%s", self.rt.profile.name)

    def stop(self) -> None:
        self.running.clear()
        try:
            self.rt.source.stop()
        except Exception:
            pass
        try:
            self.rt.sink.stop()
        except Exception:
            pass
        self.turns.cancel_current()
        self.sm.transition(AssistantState.IDLE, force=True)
        self.emit("stopped")

    def set_muted(self, muted: bool) -> None:
        if muted:
            self.muted.set()
        else:
            self.muted.clear()

    def set_push_to_talk(self, down: bool) -> None:
        if down:
            self.push_to_talk.set()
        else:
            self.push_to_talk.clear()
            self.rt.segmenter.reset()

    def _on_audio(self, chunk: AudioChunk) -> None:
        # Nunca inferencia aquí.
        if not self.running.is_set() or self.muted.is_set():
            return
        if self._ptt_mode and not self.push_to_talk.is_set():
            return
        barge = bool(self.rt.cfg.get("app.barge_in", False))
        if self.sm.in_half_duplex_block() and not barge:
            # Half-duplex: descartar restos de la propia voz.
            return
        self.ring.write(chunk.samples)
        try:
            self._audio_q.put_nowait(chunk)
        except queue.Full:
            try:
                self._audio_q.get_nowait()
            except queue.Empty:
                pass
            try:
                self._audio_q.put_nowait(chunk)
            except queue.Full:
                pass

    def _vad_loop(self) -> None:
        while self.running.is_set():
            try:
                chunk = self._audio_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if self.sm.in_half_duplex_block() and not self.rt.cfg.get("app.barge_in", False):
                continue
            if self.sm.state == AssistantState.LISTENING:
                pass
            utt = self.rt.segmenter.feed(chunk)
            if utt is None:
                # speech_start se registra en el segmenter; reflejamos RECORDING
                if self.rt.segmenter._in_speech and self.sm.state == AssistantState.LISTENING:
                    self.sm.transition(AssistantState.RECORDING)
                    self.emit("speech")
                continue
            if self.sm.state in {AssistantState.LISTENING, AssistantState.RECORDING}:
                try:
                    self.sm.transition(AssistantState.ENDPOINTING)
                except Exception:
                    pass
            try:
                self._utt_q.put_nowait(utt)
            except queue.Full:
                get_logger().warning("utterance queue llena; se descarta turno")

    def _turn_loop(self) -> None:
        while self.running.is_set():
            try:
                utt = self._utt_q.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                self._handle_utterance(utt)
            except TurnCancelled:
                log_event("turn cancelled")
                self.sm.reset_to_listening()
                self.emit("listening")
            except Exception:
                get_logger().exception("turno falló")
                self.sm.transition(AssistantState.ERROR, force=True)
                self.sm.reset_to_listening()
                self.emit("error")

    def _enter(self, target: AssistantState, *, force: bool = False) -> None:
        try:
            self.sm.transition(target, force=force)
        except Exception:
            self.sm.transition(target, force=True)

    def _handle_utterance(self, utt: Utterance) -> None:
        if self.sm.state == AssistantState.IDLE:
            self._enter(AssistantState.LISTENING)
        if self.sm.state == AssistantState.LISTENING:
            self._enter(AssistantState.RECORDING)
            self._enter(AssistantState.ENDPOINTING)
        turn = self.turns.begin()
        watch = Stopwatch()
        metrics = TurnMetrics(
            turn_id=turn.turn_id,
            utterance_duration_sec=utt.duration_sec,
            profile=self.rt.profile.name,
            asr_model=getattr(self.rt.asr, "model_id", ""),
            llm_model=getattr(self.rt.llm, "model_id", ""),
            tts_voice=getattr(self.rt.tts, "voice_id", ""),
            vram_strategy=self.rt.vram_strategy,
        )
        audio = utt.audio
        if self.rt.cfg.get("speaker.enabled", False):
            self._enter(AssistantState.VERIFYING)
            self.emit("verifying")

        speaker_fut = asr_fut = None
        decision = None
        transcript: Transcript | None = None

        parallel = bool(self.rt.cfg.get("speaker.parallel_with_asr", True)) and bool(
            self.rt.cfg.get("speaker.enabled", False)
        )
        with ThreadPoolExecutor(max_workers=2) as pool:
            if self.rt.cfg.get("speaker.enabled", False):
                speaker_fut = pool.submit(self.rt.speaker.verify, audio, utt.sample_rate)
            asr_fut = pool.submit(self.rt.asr.transcribe, audio, utt.sample_rate, turn)
            if speaker_fut is not None:
                decision = speaker_fut.result()
                metrics.speaker_ms = watch.mark("speaker")
                metrics.speaker_score = decision.score
                self.emit("speaker", score=decision.score, accepted=decision.accepted, threshold=decision.threshold)
                if not decision.accepted:
                    policy = str(self.rt.cfg.get("speaker.unknown_policy", "reject"))
                    if asr_fut:
                        asr_fut.cancel()
                    log_event("UNKNOWN SPEAKER", score=f"{decision.score:.3f}")
                    if policy != "notify":
                        self._discard_audio(audio)
                        self.sm.reset_to_listening()
                        self.emit("unknown_speaker", score=decision.score)
                        return
                    self.emit("unknown_speaker", score=decision.score)
                    self._discard_audio(audio)
                    self.sm.reset_to_listening()
                    return
            if asr_fut is not None:
                transcript = asr_fut.result()
                metrics.asr_ms = watch.elapsed_ms() - (metrics.speaker_ms if not parallel else 0)
                if utt.duration_sec > 0:
                    metrics.asr_rtf = (metrics.asr_ms / 1000.0) / utt.duration_sec

        if transcript is None:
            self.sm.reset_to_listening()
            return

        self._enter(AssistantState.TRANSCRIBING)
        self.emit("transcribing")
        if transcript.rejected or not transcript.normalized:
            log_event("ASR descartado", reason=transcript.reject_reason or "empty")
            self._discard_audio(audio)
            self.sm.reset_to_listening()
            self.emit("listening")
            return
        if transcript.raw:
            self._last_transcript = transcript.raw
        self.emit(
            "transcript",
            raw=transcript.raw,
            normalized=transcript.normalized,
        )
        print(f"TRANSCRIPT:\n{transcript.normalized}\n", flush=True)

        # Estrategia B: descargar ASR antes del LLM si está configurado.
        if self.rt.vram_strategy == "B":
            try:
                self.rt.asr.unload()
            except Exception:
                pass

        self._enter(AssistantState.THINKING)
        self.emit("thinking")
        self.rt.conversation.add_user(transcript.normalized)
        self.rt.conversation.compact(self.rt.llm)

        spoken_parts: list[str] = []
        full_text: list[str] = []
        tts_started = False
        llm_t0 = time.perf_counter()
        first_token_ms = None
        try:
            buffer = ""
            for delta in self.rt.llm.chat(self.rt.conversation.prompt_messages(), turn):
                turn.check()
                if delta.first_token and first_token_ms is None:
                    first_token_ms = (time.perf_counter() - llm_t0) * 1000.0
                    metrics.llm_ttft_ms = first_token_ms
                if not delta.text:
                    continue
                full_text.append(delta.text)
                buffer += delta.text
                if self.rt.cfg.get("tts.sentence_streaming", True):
                    sentences, buffer = split_complete_sentences(buffer)
                    for sent in sentences:
                        spoken_parts.append(sent)
                        self._speak_sentence(sent, turn, metrics, first=not tts_started)
                        tts_started = True
            rest = spoken_cleanup(buffer)
            if rest:
                spoken_parts.append(rest)
                self._speak_sentence(rest, turn, metrics, first=not tts_started)
                tts_started = True
        except LLMUnavailable as exc:
            get_logger().error("%s", exc.human())
            fallback = "El modelo de lenguaje local no está disponible."
            print(f"ASSISTANT:\n{fallback}\n", flush=True)
            self.emit("assistant", text=fallback, error=True)
            self._speak_sentence(fallback, turn, metrics, first=True)
            spoken_parts = [fallback]
            full_text = [fallback]
        except TurnCancelled:
            raise

        metrics.llm_ms = (time.perf_counter() - llm_t0) * 1000.0
        answer = spoken_cleanup("".join(full_text)) or " ".join(spoken_parts)
        if answer:
            print(f"ASSISTANT:\n{answer}\n", flush=True)
            self.emit("assistant", text=answer)
            self.rt.conversation.add_assistant(answer)

        # Esperar a que termine el audio (half-duplex).
        while self.rt.sink.is_busy() and self.running.is_set():
            time.sleep(0.02)

        metrics.total_ms = watch.elapsed_ms()
        metrics.peak_ram_mb = peak_ram_mb()
        metrics.peak_vram_mb = peak_vram_mb()
        self.last_metrics = metrics
        self.emit("metrics", **metrics.as_dict())

        if self.rt.cfg.get("privacy.save_transcripts", True) or self.rt.cfg.get("privacy.save_conversations", True):
            self.rt.conversation.persist_turn(
                StoredTurn(
                    raw_transcript=transcript.raw,
                    normalized_transcript=transcript.normalized,
                    assistant_text=answer,
                    speaker_score=metrics.speaker_score,
                    asr_ms=metrics.asr_ms,
                    llm_ms=metrics.llm_ms,
                    tts_ms=metrics.tts_ms,
                    total_ms=metrics.total_ms,
                    profile=metrics.profile,
                    asr_model=metrics.asr_model,
                    llm_model=metrics.llm_model,
                    tts_voice=metrics.tts_voice,
                )
            )
        self._discard_audio(audio)
        self.rt.segmenter.reset()
        # Vaciar cola de audio para no procesar eco residual.
        while True:
            try:
                self._audio_q.get_nowait()
            except queue.Empty:
                break
        self.sm.reset_to_listening()
        self.emit("listening")
        get_logger().info("READY")

    def _speak_sentence(self, sentence: str, turn, metrics: TurnMetrics, *, first: bool) -> None:
        text = spoken_cleanup(sentence)
        if not text or not self.turns.is_active(turn):
            return
        try:
            self.sm.transition(AssistantState.SYNTHESIZING)
        except Exception:
            pass
        self.emit("synthesizing", text=text)
        self.emit("speak_text", text=text)
        expect = getattr(self.rt.sink, "set_expected_speech", None)
        if callable(expect):
            expect(text)
        t0 = time.perf_counter()
        try:
            audio = self.rt.tts.synthesize(text, turn)
        except Exception:
            get_logger().exception("TTS falló; se muestra solo texto")
            self.emit("tts_error", text=text)
            return
        tts_ms = (time.perf_counter() - t0) * 1000.0
        metrics.tts_ms += tts_ms
        if first:
            metrics.tts_first_audio_ms = tts_ms
        if audio.samples.size and audio.sample_rate and self.turns.is_active(turn):
            try:
                self.sm.transition(AssistantState.SPEAKING)
            except Exception:
                pass
            self.emit("speaking")
            dur = audio.samples.size / float(audio.sample_rate)
            if dur > 0:
                metrics.tts_rtf = (tts_ms / 1000.0) / dur
            self.rt.sink.play(audio.samples, audio.sample_rate, turn)
        elif self.turns.is_active(turn):
            try:
                self.sm.transition(AssistantState.SPEAKING)
            except Exception:
                pass
            self.emit("speaking")
            self.rt.sink.play(np.zeros(0, dtype=np.float32), 16000, turn)

    def _discard_audio(self, audio: np.ndarray) -> None:
        discard_audio_if_needed(bool(self.rt.cfg.get("privacy.save_audio", False)), audio)

    def process_utterance_blocking(self, utt: Utterance) -> str:
        """Utilidad para transcribe/ask_audio y tests de integración."""
        self.running.set()
        self._handle_utterance(utt)
        msgs = self.rt.conversation.messages
        for msg in reversed(msgs):
            if msg.get("role") == "assistant":
                return msg.get("content") or ""
        return ""

    def process_text(self, text: str) -> str:
        """Salta mic/VAD/ASR. Sirve para demo en la nube y depuración."""
        from assistant.asr.faster_whisper import DummyASR

        cleaned = (text or "").strip()
        if not cleaned:
            return ""
        prev = self.rt.asr
        dummy = DummyASR(cleaned)
        dummy.set_glossary(self.rt.glossary)
        self.rt.asr = dummy
        try:
            audio = np.zeros(int(SAMPLE_RATE * 1.2), dtype=np.float32)
            utt = Utterance(
                audio=audio,
                sample_rate=SAMPLE_RATE,
                started_at=0.0,
                ended_at=1.2,
                speech_ms=1200,
                pre_roll_ms=0,
                post_roll_ms=0,
            )
            return self.process_utterance_blocking(utt)
        finally:
            self.rt.asr = prev
