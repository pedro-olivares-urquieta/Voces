# Pruebas manuales (hardware del usuario)

## 1. Aceptación MVP

```powershell
python -m assistant.main
```

Debe imprimir `READY`. Decir: «Hola, ¿me escuchas?»

Esperado: transcripción cercana, respuesta hablada del estilo «Sí, te escucho…», luego `READY` otra vez. Segunda frase con contexto.

## 2. No autoescucha (20 turnos)

Con parlantes (no solo auriculares), 20 respuestas seguidas. El asistente **no** debe transcribirse a sí mismo ni contestarse. Half-duplex debe estar en SPEAKING sin abrir un turno nuevo.

Si falla: bajar ganancia de micrófono, usar auriculares, subir `vad.min_silence_ms`, confirmar que `app.barge_in` es `false`.

## 3. Speaker

Tras enroll + calibrate:

- Tu voz → ACCEPTED, `speaker_score` ≥ threshold  
- Otra persona → REJECTED / UNKNOWN SPEAKER  
- Tu voz con ruido / lejos / rápida: anotar FAR/FRR reales  
- Replay por parlantes: **puede aceptar** — limitación documentada, no es un vault bancario

## 4. Offline

Descargar modelos. Desconectar red.

```powershell
$env:OFFLINE_MODE='true'
python -m assistant.main
```

VAD, ASR, speaker, LLM (Ollama local), TTS deben seguir. El test automático `test_offline_guard` bloquea hosts no locales. Opcional: Resource Monitor / Wireshark — solo `127.0.0.1:11434`.

## 5. Push-to-talk

`python -m assistant.main --push-to-talk` — ENTER (o F8 cuando haya un hook nativo) para hablar en ambientes ruidosos.

## 6. Dispositivos

`python -m assistant.devices --test` — si el pico es ~0, el índice del micrófono está mal. No uses `0` por costumbre.
