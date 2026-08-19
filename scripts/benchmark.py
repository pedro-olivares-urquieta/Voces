#!/usr/bin/env python3
"""Benchmark local: latencias, RTF, RAM/VRAM, WER si hay dataset grabado.

No usa APIs comerciales. Mide el hardware REAL, no teoría.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "benchmarks" / "results"


def synthetic_utterance(sr: int = 16000) -> np.ndarray:
    t = np.linspace(0, 1.2, int(sr * 1.2), endpoint=False)
    tone = 0.2 * np.sin(2 * np.pi * 180 * t)
    silence = np.zeros(int(sr * 0.4))
    return np.concatenate([silence, tone, np.zeros(int(sr * 0.9))]).astype(np.float32)


def run_pipeline_bench(dummy: bool) -> dict:
    import sys

    sys.path.insert(0, str(ROOT))
    from assistant.audio.playback import NullSink
    from assistant.config import load_config
    from assistant.interfaces import Utterance
    from assistant.pipeline import VoicePipeline
    from assistant.runtime import build_runtime

    cfg = load_config()
    rt = build_runtime(cfg, sink=NullSink(), force_dummy=dummy)
    pipe = VoicePipeline(rt)
    pcm = synthetic_utterance()
    utt = Utterance(
        audio=pcm,
        sample_rate=16000,
        started_at=0,
        ended_at=len(pcm) / 16000,
        speech_ms=1200,
        pre_roll_ms=350,
        post_roll_ms=150,
    )
    t0 = time.perf_counter()
    pipe.process_utterance_blocking(utt)
    total = (time.perf_counter() - t0) * 1000
    m = pipe.last_metrics.as_dict() if pipe.last_metrics else {}
    m["wall_ms"] = total
    m["dummy"] = dummy
    return m


def asr_eval() -> list[dict]:
    import sys

    sys.path.insert(0, str(ROOT))
    from assistant.asr.faster_whisper import FasterWhisperASR
    from assistant.eval.wer import cer, wer
    from assistant.transcribe import read_wav
    from assistant.audio.preprocessing import ensure_16k_mono_float32
    from assistant.hardware.detect import detect_hardware, peak_ram_mb, peak_vram_mb
    from assistant.hardware.profiles import ASR_BENCHMARK_CANDIDATES, asr_device_compute, resolve_profile
    from assistant.config import load_config

    rec_dir = ROOT / "data" / "eval" / "recordings"
    wavs = sorted(rec_dir.glob("*.wav"))
    if not wavs:
        print("No hay grabaciones en data/eval/recordings. python -m assistant.eval_record")
        return []
    cfg = load_config()
    hw = detect_hardware()
    profile = resolve_profile("balanced", hw)
    device, compute = asr_device_compute(hw, profile, "C" if not hw.cuda_available else "A")
    rows = []
    for model in ASR_BENCHMARK_CANDIDATES:
        try:
            asr = FasterWhisperASR(model, device=device, compute_type=compute, language="es")
            asr.load()
        except Exception as exc:
            rows.append({"model": model, "error": str(exc)})
            continue
        wers, cers, lat = [], [], []
        for wav in wavs:
            ref = (wav.with_suffix(".txt")).read_text(encoding="utf-8") if wav.with_suffix(".txt").exists() else ""
            pcm, sr = read_wav(wav)
            pcm = ensure_16k_mono_float32(pcm, sr)
            t0 = time.perf_counter()
            tr = asr.transcribe(pcm, 16000)
            dt = time.perf_counter() - t0
            dur = max(len(pcm) / 16000.0, 1e-6)
            lat.append(dt)
            if ref:
                wers.append(wer(ref, tr.normalized or tr.raw))
                cers.append(cer(ref, tr.normalized or tr.raw))
        asr.unload()
        rows.append(
            {
                "model": model,
                "device": device,
                "compute": compute,
                "wer": round(float(np.mean(wers)), 4) if wers else None,
                "cer": round(float(np.mean(cers)), 4) if cers else None,
                "latency_s": round(float(np.mean(lat)), 3) if lat else None,
                "rtf": round(float(np.mean(lat) / max(1e-6, np.mean([1.0]))), 3) if lat else None,
                "n": len(wavs),
                "ram_mb": peak_ram_mb(),
                "vram_mb": peak_vram_mb(),
            }
        )
        print(rows[-1])
    return rows


def vram_strategies(dummy: bool) -> list[dict]:
    """Mide A/B/C/D a nivel de configuración (carga real si hay modelos)."""
    import sys

    sys.path.insert(0, str(ROOT))
    from assistant.config import load_config
    from assistant.hardware.detect import detect_hardware, peak_ram_mb
    from assistant.runtime import build_runtime
    from assistant.audio.playback import NullSink

    rows = []
    for strategy in ("A", "B", "C", "D"):
        cfg = load_config()
        cfg.set("vram.strategy", strategy)
        t0 = time.perf_counter()
        rt = build_runtime(cfg, sink=NullSink(), force_dummy=dummy)
        load_ms = (time.perf_counter() - t0) * 1000
        rows.append(
            {
                "strategy": strategy,
                "load_ms": round(load_ms, 1),
                "asr_model": getattr(rt.asr, "model_id", ""),
                "llm_model": getattr(rt.llm, "model_id", ""),
                "ram_mb": peak_ram_mb(),
                "dummy": dummy,
                "note": {
                    "A": "ASR GPU, LLM CPU/parcial",
                    "B": "ASR GPU luego unload, LLM GPU",
                    "C": "ASR CPU INT8, LLM GPU",
                    "D": "ambos cuantizados residentes",
                }[strategy],
            }
        )
    return rows


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dummy", action="store_true")
    p.add_argument("--asr-eval", action="store_true")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    report = {
        "pipeline": run_pipeline_bench(dummy=True if args.dummy else False),
        "vram_strategies": vram_strategies(dummy=args.dummy),
        "asr_eval": asr_eval() if args.asr_eval else [],
    }
    json_path = OUT / "benchmark.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    csv_path = OUT / "pipeline.csv"
    pipe = report["pipeline"]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pipe.keys()))
        w.writeheader()
        w.writerow(pipe)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nguardado {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
