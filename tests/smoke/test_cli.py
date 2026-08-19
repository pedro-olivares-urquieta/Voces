"""El doctor y los CLIs no deben crashear sin GPU/micrófono."""

import subprocess
import sys


def test_doctor_exits_zero():
    r = subprocess.run([sys.executable, "-m", "assistant.doctor"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Recommended profile" in r.stdout


def test_help_main():
    r = subprocess.run([sys.executable, "-m", "assistant.main", "--help"], capture_output=True, text=True)
    assert r.returncode == 0
    assert "asistente" in r.stdout.lower() or "usage" in r.stdout.lower()


def test_demo_mvp_loop():
    r = subprocess.run([sys.executable, "-m", "assistant.demo"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Hola, ¿me escuchas?" in r.stdout
    assert "ASSISTANT:" in r.stdout
    assert "READY" in r.stdout
