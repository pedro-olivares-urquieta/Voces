#!/usr/bin/env bash
# Enlace HTTPS público (trycloudflare) hacia la UI local.
# Uso: con la UI ya corriendo en :8765
#   python -m assistant.main --ui --dummy --host 0.0.0.0 --port 8765
#   ./scripts/public_tunnel.sh
set -euo pipefail
PORT="${1:-8765}"
BIN="${CLOUDFLARED:-}"
if [[ -z "${BIN}" ]]; then
  if command -v cloudflared >/dev/null 2>&1; then
    BIN="$(command -v cloudflared)"
  elif [[ -x /tmp/cloudflared ]]; then
    BIN=/tmp/cloudflared
  else
    echo "Descargando cloudflared (una vez)…"
    curl -fsSL "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64" -o /tmp/cloudflared
    chmod +x /tmp/cloudflared
    BIN=/tmp/cloudflared
  fi
fi
echo "Túnel público → http://127.0.0.1:${PORT}"
echo "Copia el https://*.trycloudflare.com que imprime cloudflared."
exec "${BIN}" tunnel --url "http://127.0.0.1:${PORT}" --no-autoupdate
