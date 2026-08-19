# Benchmarks

Los números de GPU/WER **del usuario** deben medirse en su Windows + CUDA. Este archivo documenta el protocolo y los resultados reproducibles en CPU/dummy del entorno de desarrollo.

## Cómo medir

```bash
python -m assistant.doctor
python scripts/benchmark.py --dummy
# Con modelos:
python scripts/benchmark.py
python -m assistant.eval_record
python scripts/benchmark.py --asr-eval
```

CSV/JSON: `benchmarks/results/`.

## Métricas por turno

utterance duration, VAD endpoint, speaker ms, ASR ms, ASR RTF, LLM TTFT, LLM tok/s, TTS first-audio, TTS RTF, total, peak RAM, peak VRAM.

## Estrategias VRAM (A–D)

El selector automático:

| Condición | Estrategia |
| --- | --- |
| Sin CUDA | C (ASR INT8 CPU) |
| ~6 GB libres | A |
| QUALITY y ≥10 GB | B (unload ASR) |
| FAST y ≥8 GB | D |

No se elige el modelo ASR más grande por reputación. Candidatos: `small`, `medium`, `turbo`, `large-v3`.

## Resultado dummy (entorno de desarrollo, CPU Xeon 4 núcleos, 16 GB RAM, sin GPU ni micrófono)

`python scripts/benchmark.py --dummy` el 2026-08-19:

| Campo | Valor |
| --- | --- |
| profile | balanced |
| vram strategy | C (sin CUDA) |
| ASR / LLM / TTS | dummy / echo / dummy |
| TRANSCRIPT | Hola, ¿me escuchas? |
| ASSISTANT | Sí, te escuché. Dijiste: Hola, ¿me escuchas? |
| wall_ms | ~2.8 (no representa Whisper/Ollama) |
| peak RAM | ~48 MB |
| pytest | 35 passed |

Interpretación: valida estados, colas, TTS por oración (dos oraciones → dos SYNTHESIZING) y el texto de aceptación del MVP. **No** es WER ni latencia real de modelos. Eso se mide en el PC Windows del usuario con `scripts/benchmark.py` y `--asr-eval`.

## Optimizaciones (una variable a la vez)

Orden sugerido después del MVP estable:

1. Warm-up ASR/LLM (`app.warmup`)
2. `beam_size` 1 vs 3 vs 5
3. `int8` vs `int8_float16` vs `float16`
4. `keep_alive` de Ollama
5. `min_silence_ms` 500 vs 700 vs 900
6. Sentence-level TTS (ya activo)
7. Parallel speaker+ASR (ya activo)
8. Estrategia VRAM A vs B vs C

Registrar cada cambio en `benchmarks/results/`.
