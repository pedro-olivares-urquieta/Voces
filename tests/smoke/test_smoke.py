from fastapi.testclient import TestClient

from assistant.api.server import create_app
from assistant.audio.playback import NullSink
from assistant.config import load_config
from assistant.pipeline import VoicePipeline
from assistant.runtime import build_runtime


def test_ui_status_and_index():
    app = create_app(load_config(), pipeline=None)
    client = TestClient(app)
    r = client.get("/api/status")
    assert r.status_code == 200
    data = r.json()
    assert data["profile"] in {"fast", "balanced", "quality"}
    assert data["offline"] in {True, False}
    page = client.get("/")
    assert page.status_code == 200
    assert "Voces" in page.text
    assert "Hablar" in page.text
    assert "Simular lo que dije" in page.text


def test_simulate_turn_via_http(tmp_path):
    cfg = load_config()
    cfg.set("conversation.persist", False)
    cfg.set("privacy.save_conversations", False)
    cfg.set("privacy.save_transcripts", False)
    cfg.set("storage.sqlite_path", str(tmp_path / "t.db"))
    rt = build_runtime(cfg, sink=NullSink(), force_dummy=True)
    pipe = VoicePipeline(rt)
    app = create_app(cfg, pipe)
    client = TestClient(app)
    r = client.post("/api/simulate", json={"text": "Hola, ¿me escuchas?"})
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert "escuch" in body["answer"].lower()
