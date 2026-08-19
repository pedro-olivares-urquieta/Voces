# Requiere: Windows 10/11, Python 3.11+, PowerShell.
# No instala paquetes Python de forma global.

param(
    [switch]$CpuOnly
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

function Ok($msg) { Write-Host "[OK] $msg" -ForegroundColor Green }
function Warn($msg) { Write-Host "[!] $msg" -ForegroundColor Yellow }
function Die($msg) { Write-Host "[FAIL] $msg" -ForegroundColor Red; exit 1 }

Write-Host "=== Voces setup Windows ==="

$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py) { Die "Python no está en PATH. Instala Python 3.11 (https://www.python.org) y marca 'Add python.exe to PATH'." }
$ver = python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
Ok "Python $ver"
if ([version]$ver -lt [version]"3.11") {
    Warn "Se recomienda Python 3.11. Encontré $ver."
}

if (-not (Test-Path .venv)) {
    python -m venv .venv
}
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\pip.exe install -r requirements.txt
& .\.venv\Scripts\pip.exe install -e .

$nvidia = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($nvidia -and -not $CpuOnly) {
    Ok "nvidia-smi encontrado"
    nvidia-smi
    Warn "Instala torch/ctranslate2 CUDA acorde a tu driver. Si falla: se usará CPU INT8."
    & .\.venv\Scripts\pip.exe install -r requirements-ml.txt
} else {
    Warn "Sin GPU NVIDIA o -CpuOnly: instalando stack ML en CPU."
    & .\.venv\Scripts\pip.exe install -r requirements-ml.txt
}

$ollama = Get-Command ollama -ErrorAction SilentlyContinue
if ($ollama) {
    Ok "Ollama"
    Warn "Descarga el LLM: ollama pull qwen3.5:4b"
} else {
    Warn "Ollama no está. Instálalo desde https://ollama.com (gratis, local). No uses APIs de pago."
}

$ffmpeg = Get-Command ffmpeg -ErrorAction SilentlyContinue
if ($ffmpeg) { Ok "FFmpeg (opcional)" } else { Warn "FFmpeg no es obligatorio para el MVP (sounddevice + numpy)." }

& .\.venv\Scripts\python.exe scripts/download_models.py --vad --tts

Write-Host ""
Ok "Entorno listo. Activa:  .\.venv\Scripts\Activate.ps1"
Write-Host "Diagnóstico:  python -m assistant.doctor"
Write-Host "Micrófonos:   python -m assistant.devices"
Write-Host "Asistente:    python -m assistant.main"
Write-Host "UI local:     python -m assistant.main --ui"
Write-Host "Offline:      `$env:OFFLINE_MODE='true'; python -m assistant.main"
