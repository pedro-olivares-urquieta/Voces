"""Enumeración de dispositivos PortAudio/WASAPI vía sounddevice."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from assistant.errors import DeviceError


@dataclass
class AudioDevice:
    index: int
    name: str
    hostapi: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: float
    is_default_input: bool = False
    is_default_output: bool = False

    @property
    def is_input(self) -> bool:
        return self.max_input_channels > 0

    @property
    def is_output(self) -> bool:
        return self.max_output_channels > 0


def _sd():
    try:
        import sounddevice as sd

        return sd
    except Exception as exc:  # pragma: no cover - entorno sin PortAudio
        raise DeviceError(
            "No se pudo importar sounddevice/PortAudio.",
            hint="En Windows instala el venv del proyecto e instala sounddevice. "
            "Ejecuta python -m assistant.doctor",
            cause=exc,
        ) from exc


def list_hostapis() -> list[str]:
    sd = _sd()
    return [str(api.get("name", "")) for api in sd.query_hostapis()]


def list_devices() -> list[AudioDevice]:
    sd = _sd()
    raw = sd.query_devices()
    defaults = sd.default.device
    default_in = defaults[0] if isinstance(defaults, (list, tuple)) else None
    default_out = defaults[1] if isinstance(defaults, (list, tuple)) else None
    hostapis = sd.query_hostapis()
    devices: list[AudioDevice] = []
    for idx, info in enumerate(raw):
        host = ""
        try:
            host = str(hostapis[info["hostapi"]]["name"])
        except Exception:
            host = str(info.get("hostapi", ""))
        devices.append(
            AudioDevice(
                index=idx,
                name=str(info.get("name", f"device-{idx}")),
                hostapi=host,
                max_input_channels=int(info.get("max_input_channels", 0)),
                max_output_channels=int(info.get("max_output_channels", 0)),
                default_samplerate=float(info.get("default_samplerate", 16000)),
                is_default_input=idx == default_in,
                is_default_output=idx == default_out,
            )
        )
    return devices


def resolve_device(spec: str | int | None, *, want_input: bool) -> AudioDevice | None:
    devices = [d for d in list_devices() if (d.is_input if want_input else d.is_output)]
    if not devices:
        return None
    if spec in (None, "", "auto"):
        marked = [d for d in devices if (d.is_default_input if want_input else d.is_default_output)]
        return marked[0] if marked else devices[0]
    if isinstance(spec, int) or (isinstance(spec, str) and spec.isdigit()):
        index = int(spec)
        for d in list_devices():
            if d.index == index:
                if want_input and not d.is_input:
                    raise DeviceError(f"El dispositivo [{index}] no es un micrófono.")
                if not want_input and not d.is_output:
                    raise DeviceError(f"El dispositivo [{index}] no es un parlante.")
                return d
        raise DeviceError(f"No existe el dispositivo [{index}]. Ejecuta python -m assistant.devices")
    needle = str(spec).lower()
    for d in devices:
        if needle in d.name.lower():
            return d
    raise DeviceError(
        f"No encontré un dispositivo que coincida con '{spec}'.",
        hint="Ejecuta python -m assistant.devices y usa el índice o parte del nombre.",
    )


def format_device_table() -> str:
    try:
        devices = list_devices()
    except DeviceError as exc:
        return exc.human()
    if not devices:
        return "No se detectaron dispositivos de audio."
    lines = ["# Dispositivos de audio (PortAudio)", ""]
    for d in devices:
        flags = []
        if d.is_input:
            flags.append("IN")
        if d.is_output:
            flags.append("OUT")
        if d.is_default_input:
            flags.append("default-mic")
        if d.is_default_output:
            flags.append("default-spk")
        lines.append(
            f"[{d.index}] {d.name}  ({d.hostapi})  "
            f"in={d.max_input_channels} out={d.max_output_channels}  "
            f"{d.default_samplerate:.0f} Hz  [{', '.join(flags)}]"
        )
    lines.append("")
    lines.append("No asumas que el índice 0 es el micrófono correcto.")
    lines.append("Ejemplo:  python -m assistant.devices --test --mic 1 --speaker 2")
    return "\n".join(lines)


def query_supported_samplerates(device: int, *, kind: str = "input") -> list[int]:
    sd = _sd()
    candidates = [8000, 16000, 22050, 24000, 32000, 44100, 48000, 96000]
    ok: list[int] = []
    for rate in candidates:
        try:
            if kind == "input":
                sd.check_input_settings(device=device, samplerate=rate, channels=1)
            else:
                sd.check_output_settings(device=device, samplerate=rate, channels=1)
            ok.append(rate)
        except Exception:
            continue
    return ok
