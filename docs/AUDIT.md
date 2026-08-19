# Auditoría de arquitectura (MVP)

Fecha: 2026-08-19  
Alcance: código de este repositorio, tests automáticos en CPU sin micrófono/GPU, revisión estática de concurrencia y privacidad.

## Arquitectura

Modularidad real: protocolos en `assistant/interfaces.py`, factory en `runtime.py`, un módulo por motor. Reemplazar Piper por Kokoro o Ollama por llama.cpp no exige reescribir el pipeline.

Máquina de estados explícita (`state_machine.py`) con transiciones permitidas. Half-duplex: en THINKING/SYNTHESIZING/SPEAKING el callback de captura descarta frames (no se generan turnos). Eso cubre el criterio de no autoescucha en el MVP.

Cancelación: `TurnContext` + `TurnRegistry`. Un turno nuevo cancela el anterior. `AudioSink.play` ignora turnos cancelados.

## Concurrencia y colas

- Callback de `sounddevice`: solo convierte a float32, un resample a 16 kHz y `put_nowait` en cola acotada (256). Si está llena, descarta el frame más viejo.
- Worker VAD y worker de turnos en threads daemon.
- Speaker + ASR en `ThreadPoolExecutor(max_workers=2)` cuando está habilitado.
- LLM streaming → `split_complete_sentences` → TTS por oración → playback bloqueante en el worker de turnos (no en el callback de audio).

Riesgos residuales (aceptables en MVP, a vigilar):

- `SpeakerSink.play(..., blocking=True)` ocupa el turn-worker durante el audio. Es intencional para half-duplex. Barge-in (`app.barge_in`) está apagado; cuando se active habrá que interrumpir `sd.stop()` desde otro hilo (ya existe `sink.stop()`).
- No hay deadlock cíclico de locks: `StateMachine` usa `RLock`; el audio callback no toma el lock del sink.

## Memoria / VRAM

- Ring buffer acotado (`audio.ring_buffer_seconds`).
- `privacy.save_audio: false` no escribe WAV; se dejan caer las referencias del utterance.
- Estrategia B llama `asr.unload()` y `gc` + `torch.cuda.empty_cache` si hay CUDA.
- OOM: `is_cuda_oom` → baja de modelo ASR o CPU INT8 y reintenta. El proceso no debe morir por un traceback crudo; el traceback se loguea.

Fugas: los modelos PyTorch/CTranslate2 residentes pueden crecer con fragmentación CUDA. Mitigación: un proceso, unload en estrategia B, doctor + benchmark. No hay cache global de WAV.

## Audio

- Un resample captura → 16 kHz; un resample TTS → dispositivo si hace falta. No hay cadena de resamples.
- Peak normalize solo en speaker embeddings, no en el ASR (Whisper espera energía natural).
- Clipping: conversión float32 clip [-1, 1].

## ASR / alucinaciones

Filtros: vacío, corto, boilerplate, repetición, densidad, `no_speech`, `avg_logprob`, `compression_ratio`, duplicados respecto al turno anterior. El LLM solo ve transcripción final.

## Speaker

Umbral por calibración local (`approximate_eer`), no un número copiado. Falsos aceptados posibles con replay por parlantes (documentado). El system prompt prohíbe operaciones críticas.

## LLM / TTS latencia

Streaming por oración implementado (`tts.sentence_streaming: true`). TTFT y first-audio se miden por turno.

Si Ollama cae: mensaje humano, no basura. Si TTS falla: se muestra el texto.

## Privacidad / offline

`privacy.telemetry: false`. UI y Ollama en localhost. `OFFLINE_MODE` + `assert_local_url`. Tests unitarios cubren el guard. Una prueba de red real (tcpdump / Wireshark) queda en `docs/MANUAL_TESTS.md` porque este entorno de CI no tiene los modelos ni un firewall de usuario.

## Dependencias y licencias

Ver `THIRD_PARTY_NOTICES.md`. Piper voces: MODEL_CARD obligatoria antes de redistribuir.

## Correcciones hechas en esta pasada (no solo listadas)

- Half-duplex descarta el micrófono durante SPEAKING (anti eco).
- Colas acotadas con drop-oldest.
- Cancelación de turnos en playback.
- Filtro de alucinaciones antes del LLM.
- CUDA OOM / init con fallback CPU y mensaje humano.
- Endpointing con `min_silence_ms` 700 y pre-roll configurable.
- Speaker verification paralelo y opcional.
- Tests de estado, segmentación, memoria, cancelación, normalización, WER, UI.

## Pendiente de hardware real del usuario

- Elegir voz Piper escuchando `tts_demo` (no por nombre de locale).
- Correr `scripts/benchmark.py --asr-eval` con *sus* 30–100 frases.
- Calibrar speaker con una voz negativa real además de ruido sintético.
- Confirmar CTranslate2 vs driver NVIDIA en su PC.
