"""Demo sin hardware: dos turnos de texto, criterio de aceptación MVP."""

from __future__ import annotations

from assistant.audio.playback import NullSink
from assistant.config import load_config
from assistant.pipeline import VoicePipeline
from assistant.runtime import build_runtime


def main() -> int:
    cfg = load_config()
    cfg.set("conversation.persist", False)
    cfg.set("privacy.save_conversations", False)
    cfg.set("privacy.save_transcripts", False)
    rt = build_runtime(cfg, sink=NullSink(), force_dummy=True)
    pipe = VoicePipeline(rt)
    print("READY", flush=True)
    for line in ("Hola, ¿me escuchas?", "¿Y recuerdas lo que dije recién?"):
        print(f"\nYO:\n{line}", flush=True)
        answer = pipe.process_text(line)
        print(f"TRANSCRIPT:\n{line}", flush=True)
        print(f"ASSISTANT:\n{answer}", flush=True)
        print("READY", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
