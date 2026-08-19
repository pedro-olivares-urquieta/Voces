"""Detección de CPU, RAM, GPU, CUDA, cuDNN, driver y audio."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from typing import Any

from assistant.logging_setup import get_logger


@dataclass
class HardwareInfo:
    cpu: str
    cpu_count: int
    ram_total_gb: float
    ram_available_gb: float
    os: str
    python: str
    gpu_name: str | None = None
    vram_total_gb: float | None = None
    vram_free_gb: float | None = None
    cuda_available: bool = False
    cuda_version: str | None = None
    cudnn_version: str | None = None
    driver_version: str | None = None
    audio_input_count: int = 0
    audio_output_count: int = 0
    audio_devices: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _cpu_name() -> str:
    if platform.system() == "Windows":
        try:
            out = subprocess.check_output(
                ["wmic", "cpu", "get", "Name"],
                text=True,
                timeout=5,
                stderr=subprocess.DEVNULL,
            )
            lines = [ln.strip() for ln in out.splitlines() if ln.strip() and ln.strip().lower() != "name"]
            if lines:
                return lines[0]
        except Exception:
            pass
    try:
        return os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor() or platform.machine()
    except Exception:
        return platform.machine()


def _ram() -> tuple[float, float]:
    try:
        import psutil

        vm = psutil.virtual_memory()
        return vm.total / (1024**3), vm.available / (1024**3)
    except Exception:
        return 0.0, 0.0


def _nvidia_smi() -> dict[str, Any]:
    if not shutil.which("nvidia-smi"):
        return {}
    query = (
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.free,driver_version",
        "--format=csv,noheader,nounits",
    )
    try:
        out = subprocess.check_output(query, text=True, timeout=8, stderr=subprocess.DEVNULL)
    except Exception:
        return {}
    line = out.strip().splitlines()[0] if out.strip() else ""
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 4:
        return {}
    try:
        total = float(parts[1]) / 1024.0 if float(parts[1]) > 64 else float(parts[1])
        # nvidia-smi memory.total is MiB
        total = float(parts[1]) / 1024.0
        free = float(parts[2]) / 1024.0
    except Exception:
        total = free = None
    return {
        "gpu_name": parts[0],
        "vram_total_gb": total,
        "vram_free_gb": free,
        "driver_version": parts[3],
    }


def _torch_cuda() -> dict[str, Any]:
    info: dict[str, Any] = {"cuda_available": False}
    try:
        import torch

        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info["vram_total_gb"] = getattr(props, "total_memory", 0) / (1024**3)
            try:
                free, total = torch.cuda.mem_get_info()
                info["vram_free_gb"] = free / (1024**3)
                info["vram_total_gb"] = total / (1024**3)
            except Exception:
                pass
            info["cuda_version"] = str(getattr(torch.version, "cuda", None))
            try:
                info["cudnn_version"] = str(torch.backends.cudnn.version())
            except Exception:
                info["cudnn_version"] = None
    except Exception as exc:
        info["notes"] = [f"torch no disponible: {exc}"]
    return info


def _audio_snapshot() -> tuple[int, int, list[dict]]:
    try:
        from assistant.audio.devices import list_devices

        devices = list_devices()
        inputs = [d for d in devices if d.is_input]
        outputs = [d for d in devices if d.is_output]
        return (
            len(inputs),
            len(outputs),
            [
                {
                    "index": d.index,
                    "name": d.name,
                    "hostapi": d.hostapi,
                    "in": d.max_input_channels,
                    "out": d.max_output_channels,
                    "sr": d.default_samplerate,
                }
                for d in devices
            ],
        )
    except Exception as exc:
        get_logger().debug("audio snapshot failed: %s", exc)
        return 0, 0, []


def detect_hardware() -> HardwareInfo:
    ram_total, ram_avail = _ram()
    nv = _nvidia_smi()
    th = _torch_cuda()
    n_in, n_out, devices = _audio_snapshot()
    notes: list[str] = []
    notes.extend(th.get("notes") or [])
    gpu = th.get("gpu_name") or nv.get("gpu_name")
    info = HardwareInfo(
        cpu=_cpu_name() or platform.processor() or "CPU",
        cpu_count=os.cpu_count() or 1,
        ram_total_gb=round(ram_total, 2),
        ram_available_gb=round(ram_avail, 2),
        os=f"{platform.system()} {platform.release()}",
        python=platform.python_version(),
        gpu_name=gpu,
        vram_total_gb=_first_num(th.get("vram_total_gb"), nv.get("vram_total_gb")),
        vram_free_gb=_first_num(th.get("vram_free_gb"), nv.get("vram_free_gb")),
        cuda_available=bool(th.get("cuda_available")),
        cuda_version=th.get("cuda_version"),
        cudnn_version=th.get("cudnn_version"),
        driver_version=nv.get("driver_version"),
        audio_input_count=n_in,
        audio_output_count=n_out,
        audio_devices=devices,
        notes=notes,
    )
    return info


def _first_num(*values: Any) -> float | None:
    for value in values:
        if isinstance(value, (int, float)):
            return round(float(value), 2)
    return None


def peak_ram_mb() -> float:
    try:
        import psutil

        return psutil.Process().memory_info().rss / (1024 * 1024)
    except Exception:
        return 0.0


def peak_vram_mb() -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / (1024 * 1024)
    except Exception:
        return None
    return None
