from fastapi.testclient import TestClient

from assistant.api.server import create_app
from assistant.config import load_config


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
    assert "LISTENING" in page.text or "Voces" in page.text
