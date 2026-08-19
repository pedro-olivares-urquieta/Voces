# Third-party notices

This project only bundles **local, no-metered-use** software. Models are downloaded by the user.
A free engine does **not** mean every voice checkpoint uses the same license. Read each MODEL_CARD.

| Component | Typical version | Upstream | License (verify upstream) | Role |
| --- | --- | --- | --- | --- |
| Python | 3.11+ | python.org | PSF | runtime |
| NumPy | 2.x | numpy.org | BSD-3 | PCM |
| SciPy | 1.x | scipy.org | BSD-3 | resample_poly |
| PyYAML | 6.x | pyyaml.org | MIT | config |
| psutil | 5–7 | giampaolo/psutil | BSD-3 | RAM |
| sounddevice / PortAudio | 0.5 | spatialaudio/python-sounddevice | MIT | mic/speakers, WASAPI on Windows via PortAudio host API |
| FastAPI / Uvicorn / Starlette | 0.115+ / 0.30+ | encode / kludex | MIT | UI local 127.0.0.1 |
| httpx | 0.27+ | encode | BSD-3 | Ollama localhost HTTP |
| Silero VAD | 5.x | snakers4/silero-vad | MIT (confirm repo) | VAD |
| onnxruntime | 1.17+ | Microsoft | MIT | Silero ONNX |
| faster-whisper | 1.1+ | SYSTRAN/faster-whisper | MIT | ASR |
| CTranslate2 | (transitive) | OpenNMT/CTranslate2 | MIT | Whisper inference |
| OpenAI Whisper weights (multilingual) | large-v3 / turbo / … | openai/whisper | MIT | acoustic model via CTranslate2 mirrors (Systran on Hugging Face) |
| SpeechBrain + ECAPA-TDNN `spkrec-ecapa-voxceleb` | 1.0+ | speechbrain + Hugging Face | Apache-2.0 | speaker embeddings |
| PyTorch / torchaudio | 2.2+ | pytorch.org | BSD-style | speaker / optional VAD |
| Piper (`piper-tts` / piper1-gpl) | 1.3+ | OHF-Voice/piper1-gpl | MIT | TTS engine |
| Piper voices `rhasspy/piper-voices` | — | Hugging Face | **repo MIT**; **per-voice dataset licenses differ** | TTS voices |
| es_MX-ald-medium | — | rhasspy/piper-voices `es/es_MX/ald/medium/MODEL_CARD` | Voice model under Piper collection; dataset listed as Unlicense | candidate LATAM voice |
| es_MX-claude-high | — | `es/es_MX/claude/high/MODEL_CARD` | **read the card before distributing** | candidate LATAM voice |
| es_AR-daniela-high | — | `es/es_AR/daniela/high/MODEL_CARD` | **read the card before distributing** | candidate LATAM voice |
| Ollama | local daemon | ollama.com / github.com/ollama/ollama | MIT | LLM runner, `http://127.0.0.1:11434/api/chat` |
| Qwen3.5 4B (`qwen3.5:4b`) | Ollama library | Qwen / ollama.com/library/qwen3.5 | Apache-2.0 (confirm model card) | default LLM candidate |
| SQLite | stdlib | sqlite.org | public domain | conversations |

## Explicitly not used (and not allowed as required deps)

Amazon Nova / Transcribe / Bedrock, OpenAI API, Google Speech / Gemini, Azure Speech, ElevenLabs, Deepgram, Groq Cloud, Anthropic API, paid STT/TTS.

## Hashes

After a successful local install, save `pip freeze` to `benchmarks/results/pip-freeze.txt` and keep model filenames + sizes next to `benchmarks/results/benchmark.json`. This repository pins the **core** stack in `requirements-lock.txt`; ML wheels must match the machine's CUDA vs CPU choice.
