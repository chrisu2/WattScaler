#!/usr/bin/env bash
# WattScaler Zero-Config Linux Installer (systemd)
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "=== WattScaler Zero-Config Linux Installer ==="

# 1. Verify Python 3 and nvidia-smi
command -v python3 >/dev/null 2>&1 || { echo "Error: python3 not found"; exit 1; }
command -v nvidia-smi >/dev/null 2>&1 || { echo "Error: nvidia-smi not found"; exit 1; }
python3 --version
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

# 1.5 Configure Ollama Flash Attention + Q8_0 KV Cache if systemd ollama service exists
if [ -d /etc/systemd/system ]; then
  sudo mkdir -p /etc/systemd/system/ollama.service.d
  sudo tee /etc/systemd/system/ollama.service.d/wattscaler-kv.conf >/dev/null <<'KVEOF'
[Service]
Environment="OLLAMA_FLASH_ATTENTION=1"
Environment="OLLAMA_KV_CACHE_TYPE=q8_0"
KVEOF
  echo "Configured OLLAMA_FLASH_ATTENTION=1 and OLLAMA_KV_CACHE_TYPE=q8_0 for Ollama."
fi

# 2. Auto-calibrate GPU efficiency knees
echo "Running auto-calibration (--sweep-prefill)..."
python3 "$DIR/wattscaler_proxy.py" --sweep-prefill --model llama3.1:8b || \
  echo "Warning: calibration skipped (ensure Ollama is running); using safe defaults."

# 3. Install persistent systemd unit with Restart=always
UNIT="/etc/systemd/system/wattscaler.service"
sudo tee "$UNIT" >/dev/null <<EOF
[Unit]
Description=WattScaler 3-State Dual-Knee NVML Streaming Proxy
After=network.target

[Service]
Type=simple
User=root
WorkingDirectory=$DIR
ExecStart=$(command -v python3) $DIR/wattscaler_proxy.py --max-temp 78
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now wattscaler

echo ""
echo "WattScaler systemd service is active and running 24/7!"
echo "Point Open WebUI or any OpenAI-compatible client to:"
echo "  http://127.0.0.1:11435/v1"
echo "Health check: http://127.0.0.1:11435/healthz  |  Prometheus: http://127.0.0.1:11435/metrics"
