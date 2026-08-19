# Voces — asistente de voz local (español chileno)

Asistente hablado **100 % local**, **sin costo por uso** y **sin APIs comerciales**. Escucha el micrófono, detecta el fin de tu turno, transcribe en español, razona con un LLM en `localhost` y responde en voz.

No es Amazon Nova Sonic. Reproduce la experiencia funcional:

```
YO HABLO → micrófono → VAD → ¿terminé? → speaker (opcional)
       → Whisper → LLM local → TTS → la IA responde hablando → LISTENING
```

## Qué hace

- Conversación continua half-duplex (no se escucha a sí misma).
- Endpointing real (no graba 10 s fijos). Las pausas cortas internas no cortan la frase.
- ASR en español (`language=es`, `task=transcribe`), glosario chileno y nombres técnicos.
- LLM vía Ollama en `127.0.0.1`.
- TTS Piper con voces latinoamericanas candidatas.
- Verificación de hablante opcional (ECAPA-TDNN). Es un **filtro**, no biometría bancaria.
- Perfiles **FAST / BALANCED / QUALITY** según CPU, RAM, GPU y VRAM reales.
- UI local FastAPI + WebSocket. CLI primero.
- `OFFLINE_MODE=true` después de descargar modelos: cero internet.

## Arquitectura modular

Cada bloque tiene interfaz propia y se puede reemplazar:

```
AudioSource → AudioPreprocessor → VAD → UtteranceSegmenter
  → SpeakerVerifier → ASR → ConversationManager → LocalLLM
  → TTS → AudioOutput
```

Estado explícito: `IDLE → LISTENING → RECORDING → ENDPOINTING → VERIFYING → TRANSCRIBING → THINKING → SYNTHESIZING → SPEAKING → LISTENING`.

El callback del micrófono **nunca** hace inferencia. Colas acotadas + workers.

## Requisitos

- Windows 10/11 (prioridad) o Linux.
- Python 3.11 o 3.12.
- ~16 GB RAM como piso razonable.
- GPU NVIDIA ~6 GB VRAM: perfil de referencia, **no hardcodeado**.
- [Ollama](https://ollama.com) para el LLM (gratis, local).
- Micrófono y parlantes/audífonos.

No se requieren API keys.

## Instalación (Windows)

```powershell
# PowerShell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\setup_windows.ps1
.\.venv\Scripts\Activate.ps1
python -m assistant.doctor
```

El script crea un venv, instala dependencias y no llena Python global.

### Descarga de modelos (gratis, una vez)

```powershell
python scripts/download_models.py
ollama pull qwen3.5:4b
# Si no cabe: ollama pull qwen3.5:2b
```

Voces Piper LATAM candidatas (escuchar con `python -m assistant.tts_demo`, no elegir solo por el locale):

- `es_MX-ald-medium` (dataset Unlicense; modelo Piper MIT)
- `es_MX-claude-high`
- `es_AR-daniela-high`

Lee `THIRD_PARTY_NOTICES.md` y la MODEL_CARD de cada voz.

## Cómo probarlo

### En tu Windows (voz real)

```powershell
python -m assistant.doctor
python -m assistant.devices --test
python -m assistant.main
```

### En esta nube / en tu PC (web)

El micrófono y los parlantes son los **del navegador de tu computador**. El servidor solo procesa:

```bash
python -m assistant.main --ui --dummy --host 0.0.0.0 --port 8765
```

Abre `http://127.0.0.1:8765` (en tu Windows, el mismo comando). Pulsa **Hablar**, permite el mic, habla, espera el silencio. En `--dummy` el **navegador** transcribe (Web Speech, español) y habla la respuesta; no se inventa una frase fija. Con modelos, Whisper + Piper en el servidor.

Para un enlace HTTPS público (túnel clickeable, celular o cualquier PC):

```bash
python -m assistant.main --ui --dummy --host 0.0.0.0 --port 8765
./scripts/public_tunnel.sh
```

Copia el `https://….trycloudflare.com` que imprime cloudflared. El navegador usa `wss://` cuando la página es HTTPS.

También puedes escribir el turno si el micrófono no está permitido.

| Acción | Comando |
| --- | --- |
| Instalar | `.\scripts\setup_windows.ps1` |
| Diagnosticar | `python -m assistant.doctor` |
| Listar / probar mic y parlantes | `python -m assistant.devices` / `python -m assistant.devices --test --mic 1 --speaker 2` |
| Enrollar mi voz | `python -m assistant.enroll` |
| Calibrar umbral | `python -m assistant.calibrate_speaker` |
| Probar TTS | `python -m assistant.tts_demo --play` |
| Transcribir un WAV | `python -m assistant.transcribe archivo.wav` |
| Audio → LLM | `python -m assistant.ask_audio archivo.wav` |
| Benchmark | `python scripts/benchmark.py --dummy` |
| ASR WER (tus audios) | `python -m assistant.eval_record` luego `python scripts/benchmark.py --asr-eval` |
| Iniciar CLI | `python -m assistant.main` |
| UI local | `python -m assistant.main --ui` |
| Push-to-talk | `python -m assistant.main --push-to-talk` |
| Offline | `$env:OFFLINE_MODE='true'; python -m assistant.main` |

No asumas que el dispositivo `0` es el micrófono correcto.

## Perfiles

`profile: balanced` en `config/default.yaml` o `config/user.yaml`.

Copia `config/user.yaml.example` → `config/user.yaml`.

```yaml
profile: balanced
asr:
  model: auto
llm:
  model: auto
tts:
  model: auto   # voz: tts.voice
```

- **FAST** — latencia: Whisper `small`, LLM ~2B.
- **BALANCED** — predeterminado: buena transcripción + respuesta + latencia.
- **QUALITY** — máximo dentro del hardware (p. ej. `large-v3` / `qwen3.5:9b` si hay VRAM).

La estrategia de VRAM (A/B/C/D) se elige midiendo el equipo, no solo en teoría:

- A: ASR GPU, LLM CPU/parcial GPU  
- B: ASR GPU → descargar ASR → LLM GPU  
- C: ASR CPU INT8, LLM GPU  
- D: ambos cuantizados residentes si caben  

Si aparece CUDA OOM: se captura, se libera memoria, se baja de `large-v3 → turbo → medium → small` o de LLM 9B → 4B → 2B, y se reintenta. Mensaje humano + traceback en el log.

## Español chileno

- Whisper forzado a `es` / `transcribe` (nunca traduce a inglés).
- `config/glossary.txt`: weón, cachai, al tiro, FortiGate, Markbass, etc.
- Se conservan `raw_transcript` y `normalized_transcript`.
- El system prompt está en `config/system_prompt.txt`.

## Speaker verification

Opcional (`speaker.enabled: false` por defecto).

1. `python -m assistant.enroll` — 10–20 frases (normal, rápida, lenta, volúmenes distintos).
2. `python -m assistant.calibrate_speaker` — umbral con positivos, ruido y WAV de otras personas si los tienes.
3. En debug: `speaker_score=0.xxx`.

Si otra persona habla: no responde, o muestra `UNKNOWN SPEAKER`.  
**Nunca** autorices transferencias ni contraseñas solo con este score.

## CUDA

Si CTranslate2 no arranca:

```
CUDA backend de faster-whisper no pudo inicializarse.
GPU detectada: NVIDIA ...
Posible incompatibilidad de CTranslate2/CUDA.
Ejecuta: python -m assistant.doctor
Mientras tanto se activará CPU INT8.
```

## Privacidad

Por defecto: no se sube audio, no hay telemetría, no hay analytics.  
SQLite local con transcripciones y latencias. Audio en RAM; se descarta si `privacy.save_audio: false`.

Modo offline: HTTP solo a `127.0.0.1` / `localhost` (Ollama).

## Barge-in y wake word

Half-duplex estable primero. `app.barge_in: false`.  
Wake word (`Oye Nova`) está preparado conceptualmente y **no** está en el MVP. Si se entrena, hay que evaluar la frase en español; no asumir openWakeWord en inglés.

## Tests

```powershell
pip install -e ".[dev]"
pytest
```

## Licencias

Ver `THIRD_PARTY_NOTICES.md`. Un motor open source **no** implica que cada voz tenga la misma licencia.

## Auditoría y benchmarks

- `docs/AUDIT.md`
- `docs/BENCHMARK.md`
- `docs/MANUAL_TESTS.md` (autoescucha, speaker, offline)
